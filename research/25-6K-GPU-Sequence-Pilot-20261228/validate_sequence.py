from sequence import *
import math
B2=math.log(2.)
def T(x,dev,dtype=None):return torch.as_tensor(x,device=dev,dtype=dtype)
def fmean(xs):
 a=[x for x in xs if x is not None];return float(np.mean(a)) if a else None
def ratio(x,y):return float(x/y) if y else None
def bernset(p,r,condition):
 # Exact draw independent Bernoulli flags, conditioned on not all true if necessary.
 p=[float(min(1-1e-8,max(1e-8,x))) for x in p]
 flags=[r.random()<x for x in p]
 if not condition or not all(flags):return flags,0
 q=[];alltrue=True
 for i,x in enumerate(p):
  rest=math.prod(p[i+1:]);prob=x*(1-rest)/(1-x*rest) if alltrue else x
  y=r.random()<max(0.,min(1.,prob));q.append(y);alltrue=alltrue and y
 assert not all(q)
 return q,1
def draw(p,r):
 cumul=np.cumsum(p);return min(len(cumul)-1,int(np.searchsorted(cumul,r.random()*cumul[-1],side='right')))
def summary(c):
 return {'lane_bits':ratio(c['lane_bits'],c['rows']),'legal_top1':ratio(c['ok'],c['rows']),'hold_bits':ratio(c['hbits'],c['heads']),
         'duration_bits':ratio(c['dbits'],c['ln']),'conditional_tail_mae_ms':ratio(c['dae'],c['ln']),
         'hold_expected_rate_teacher_forced':ratio(c['exp'],c['heads']),'author_ln_head_rate':ratio(c['ln'],c['heads']),
         'hold_f1_at_05':ratio(2*c['tp'],2*c['tp']+c['fp']+c['fn']) if c['ln'] else None,
         **{'bits_'+typ:ratio(c['bits_'+typ],c['n_'+typ]) for typ in ['single','double','triple','fourplus']}}
@torch.no_grad()
def teacher(net,data,dev,reps):
 gs=defaultdict(Counter);bins=[Counter() for _ in range(10)]
 for num,(g,key,rows,a) in enumerate(data):
  k=gs[g];k['charts']+=1;hid=None
  for s in range(0,len(rows),384):
   sl=slice(s,s+384);ids=T(a['id'][sl],dev,torch.long)[None];ft=T(a['f'][sl],dev)[None];occ=T(a['occ'][sl],dev,torch.long)[None]
   m=T(a['m'][sl],dev,torch.long)[None];d=T(a['dur'][sl],dev,torch.long)[None];b=T(a['bin'][sl],dev,torch.long)[None];lm=T(LMASK[a['m'][sl]],dev)[None];y=(d>0)
   o,hid=net.enc(ids,ft,hid);logits=net.masklogits(o,occ);lp=F.log_softmax(logits,-1)
   nll=(-lp.gather(-1,(m-1).unsqueeze(-1)).squeeze(-1)/B2)
   assert torch.isfinite(nll).all()
   k['rows']+=m.numel();k['lane_bits']+=nll.sum().item();k['ok']+=(lp.argmax(-1)==m-1).sum().item()
   w=lm.sum(-1)
   for i,typ in enumerate(['single','double','triple','fourplus'],1):
    z=w==i if i<4 else w>=i
    k['n_'+typ]+=z.sum().item();k['bits_'+typ]+=nll[z].sum().item()
   ht,dl=net.hold(o,m);hprob=ht.sigmoid();ypred=hprob>=.5
   k['heads']+=lm.sum().item();k['ln']+=y.sum().item();k['hbits']+=F.binary_cross_entropy_with_logits(ht[lm],y[lm].float(),reduction='sum').item()/B2
   k['exp']+=hprob[lm].sum().item();k['tp']+=(ypred&y&lm).sum().item();k['fp']+=(ypred&~y&lm).sum().item();k['fn']+=(~ypred&y&lm).sum().item()
   if y.any():
    k['dbits']+=F.cross_entropy(dl[y],b[y],reduction='sum').item()/B2
    med=(dl[y].softmax(-1).cumsum(-1)<.5).sum(-1).clamp(max=5);k['dae']+=(T(reps,dev)[med]-d[y]).abs().sum().item()
   probs=hprob[lm].cpu().numpy();ys=y[lm].cpu().numpy()
   bid=np.minimum((probs*10).astype(int),9)
   for j in range(10):
    mk=bid==j;bins[j]['num']+=int(mk.sum());bins[j]['positive']+=int(ys[mk].sum());bins[j]['p_sum']+=float(probs[mk].sum())
  if (num+1)%20==0:log('teacher_validation',charts=num+1)
 return gs,[{'bin':j,'heads':c['num'],'avg_predicted':ratio(c['p_sum'],c['num']),'observed_share':ratio(c['positive'],c['num'])} for j,c in enumerate(bins)]
def pairdiff(d):
 vals=list(d.values());rr=np.random.default_rng(3313);boot=np.mean(rr.choice(vals,size=(3000,len(vals)),replace=True),axis=1)
 return {'n_song_groups':len(vals),'winning_groups':sum(x<0 for x in vals),'mean_delta_bits':float(np.mean(vals)),
 'paired_song_bootstrap_95pct_descriptive':np.quantile(boot,[.025,.975]).tolist()}
@torch.no_grad()
def rollout(net,data,dev,reps,guard):
 # ONLY causal time/phase goes here, never teacher lane or duration.
 groups=[v[0] for v in data];grid=[[(t,bp) for t,bp,_ in v[2]] for v in data]
 n=len(data);states=[State() for _ in range(n)];pro=[Profile() for _ in range(n)]
 for pr in pro:pr.reset()
 rng=[random.Random(int(v[1][:16],16)^671926) for v in data]
 hid=torch.zeros((1,n,H),device=dev);ct=Counter();gg=defaultdict(Counter)
 maxlen=max(map(len,grid))
 for k in range(maxlen):
  active=[j for j in range(n) if k<len(grid[j])];aa=T(active,dev,torch.long)
  fs=[feat(states[j],*grid[j][k]) for j in active];ids,ft,oc0=map(list,zip(*fs));oc=T(oc0,dev,torch.long)
  outs,hn=net.enc(T(ids,dev,torch.long)[:,None],T(ft,dev,torch.float32)[:,None],hid.index_select(1,aa))
  real=(oc!=63)[None,:,None];hid.index_copy_(1,aa,torch.where(real,hn,hid.index_select(1,aa)))
  out=outs[:,0];p=net.masklogits(out,oc).softmax(-1).cpu().numpy()
  chosen=[draw(p[i],rng[j])+1 if oc0[i]!=63 else 0 for i,j in enumerate(active)]
  hp,dp=net.hold(out,T(chosen,dev,torch.long));hp=hp.sigmoid().cpu().numpy();dp=dp.softmax(-1).cpu().numpy()
  for i,j in enumerate(active):
   st=states[j];t=grid[j][k][0];m=chosen[i];o=oc0[i];ctr=gg[groups[j]]
   assert not(m&o);ct['scheduled_rows']+=1
   if not m:
    ct['blocked']+=1;ctr['blocked']+=1;notes=[]
   else:
    cols=COL[m];flags,changed=bernset(hp[i,list(cols)],rng[j],guard and (m|o)==63)
    ct['interventions']+=changed;ctr['interventions']+=changed
    notes=[(c,reps[draw(dp[i,c],rng[j])] if h else 0) for c,h in zip(cols,flags)]
    assert len(notes)==BITS[m]
   pro[j].update(t,notes,st);st.advance(t,notes)
   if guard:assert st.occupied(t)!=63
  if k and k%2500==0:log('autoregressive',guard=guard,completed_grid_index=k,total_max=maxlen)
 agg={g:Profile() for g in set(groups)}
 for g,p in zip(groups,pro):
  a=agg[g];a.c.update(p.c)
  for h,kc in zip(a.hh,p.hh):h.update(kc)
 refs={g:p.report() for g,p in agg.items()}
 macro={j:fmean(r[j] for r in refs.values()) for j in next(iter(refs.values()))}
 allp=Profile()
 for p in pro:
  allp.c.update(p.c)
  for h,kc in zip(allp.hh,p.hh):h.update(kc)
 if guard:assert ct['blocked']==0 and allp.c['violations']==0
 return {'scheduled_rows':ct['scheduled_rows'],'emitted_rows':allp.c['rows'],'heads':allp.c['heads'],'ln_heads':allp.c['ln'],'structural_overlap_count':allp.c['violations'],
         'all_lanes_blocked_rows':ct['blocked'],'rejected_all_held_draws':ct['interventions'],'macro':macro,'micro':allp.report(),'per_group':refs}
def tests(net,dev):
 # Mathematical invariants, not a sealed music test.
 tests=[];gen=np.random.default_rng(12)
 ids=T(gen.integers(0,64,(2,18,3)),dev,torch.long);x=T(gen.normal(size=(2,18,NF)),dev,torch.float32)
 with torch.no_grad():
  a,_=net.enc(ids,x);b,_=net.enc(ids[:,:9],x[:,:9]);torch.testing.assert_close(a[:,:9],b,rtol=3e-4,atol=3e-5);tests.append('future sequence truncation preserves prefix')
  mm=ids.clone();mm[:,9:]=0;ff=x.clone();ff[:,9:]*=-50;v,_=net.enc(mm,ff);torch.testing.assert_close(v[:,:9],a[:,:9],rtol=3e-4,atol=3e-5);tests.append('arbitrary future labels/features preserve prefix')
  oc=T(np.arange(63),dev);o=a[0,0].expand(63,-1);lp=net.masklogits(o,oc).softmax(-1).cpu().numpy()
  for z in range(63):
   assert np.isclose(lp[z].sum(),1,rtol=1e-5);assert sum(p for i,p in enumerate(lp[z],1) if i&z)==0
  tests.append('all 63 nondead occupancy masks: zero illegal probability')
  l=net.lane(a).clone();net.hold(a,ids[:,:,0]);torch.testing.assert_close(net.lane(a),l);tests.append('conditional note head cannot leak selected mask to lane logits')
 r=random.Random(33)
 for i in range(1,7):
  for j in range(100):assert not all(bernset([1-1e-7]*i,r,True)[0])
 tests.append('conditional hold sampler always leaves lane available incl. one free')
 s=State();s.advance(0,[(3,100)]);assert s.occupied(99)==8 and s.occupied(100)==0;tests.append('exact release timestamp permits reattack')
 return tests
def main():
 setup();dev=torch.device('cuda');ck=torch.load(P/'candidate.pt',map_location='cpu',weights_only=True);net=Net().to(dev);net.load_state_dict(ck['state']);net.eval()
 test=tests(net,dev);log('synthetic_tests',passed=len(test))
 data=[prep(rec) for rec in charts(manifests()['validation'])];cnt=coverage(data);log('validation_labels',**cnt)
 report=json.loads((CPU/'validation.json').read_text(encoding='utf-8-sig'));bl={x['group_id']:x for x in report['per_group']}
 gs,bins=teacher(net,data,dev,ck['duration_representatives_ms']);assert set(gs)==set(bl)
 p={g:summary(c) for g,c in gs.items()};macro={j:fmean(r[j] for r in p.values()) for j in next(iter(p.values()))}
 for g,k in gs.items():
  old=bl[g];assert (k['rows'],k['heads'],k['ln'],k['charts'])==(old['rows'],old['heads'],old['ln_heads'],old['charts'])
 comps={s:pairdiff({g:q['lane_bits']-bl[g]['scores'][s] for g,q in p.items()}) for s in ('lane_model','lane_old','lane_freq')}
 prim={'model_sha256':sha(P/'candidate.pt'),'synthetic_tests':test,'validation':cnt,'macro':macro,'cpu_macro_bits':report['macro']['primary_bits'],
       'cpu_macro_scores':report['macro']['secondary'],'paired_lane_comparisons':comps,'ln_reliability_rows10':bins,'per_group_teacher':p,
       'author_reference_macro':report['macro']['profiles']['reference'],'cpu_pilot_rollout':report['macro']['profiles']['sampled_given_real_timing'],
       'cpu_pilot_blocked':report['counts']['rollout_rows_skipped'],'CPU_report_sha256':sha(CPU/'validation.json'),'test':'No holdout chart opened; code-only synthetic invariants and natural validation only.'}
 writej('teacher-validation.json',prim)
 log('teacher_done',groups=len(gs),macro=macro,lane_vs_cpu=comps['lane_model'])
 for name,guard in [('unguarded',False),('reserved_lane',True)]:
  res=rollout(net,data,dev,ck['duration_representatives_ms'],guard);writej('rollout-'+name+'.json',res)
  log('rollout_done',policy=name,rows=res['scheduled_rows'],blocked=res['all_lanes_blocked_rows'],interventions=res['rejected_all_held_draws'],macro_ln=res['macro']['ln_per_head'])
 log('done',model_unchanged=sha(P/'candidate.pt')==prim['model_sha256'])
if __name__=='__main__':main()
