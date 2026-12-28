"""Three fixed grouped folds inside the 81-fit mother-song subset. No earlier 27 diagnostic or external validation/holdout accessed."""
from pathlib import Path
import sys,os,ctypes,math,time,random,json,hashlib,subprocess
from collections import Counter,defaultdict
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'32-6K-GPU-Joint-Decoder-Pilot-20261228'
sys.path.insert(0,str(OLD))
import run_pilot as old
from run_pilot import NET,DEV,seq
import validate_sequence as ev
SEED=371812
BUDGET=900
def log(s,**v):seq.log(s,**v)
def write(name,obj):
 p=HERE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(p)
def health():
 b=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu','--format=csv,noheader,nounits'],text=True,creationflags=0x08000000).strip().splitlines()[0]
 mem,temp=map(float,b.split(','));log('gpu_health',free_MiB=mem,temp_C=temp)
 if mem<1100 or temp>=85:raise KeyboardInterrupt('resource reserve/temperature')
 if time.monotonic()-T0>BUDGET:raise KeyboardInterrupt('total time budget')
 return mem,temp
def stop():
 global LAST
 if time.monotonic()-LAST>8:
  health();LAST=time.monotonic()
 return (HERE/'STOP').exists()
def prep_cv():
 # The 27-group previous diagnostic metadata is not parsed into charts and not scored.
 # original split() validates identity on all train metadata, returns fit/not-used subsets.
 rr,excluded=old.split()
 gs=sorted({r['song_group'] for r in rr},key=lambda g:hashlib.sha256(('feedback-cv37-v1:'+g).encode()).hexdigest())
 assert len(gs)==81
 Fset=[set(gs[k::3]) for k in range(3)];assert all(len(v)==27 for v in Fset)
 assert not set(gs)&{r['song_group'] for r in excluded}
 data=[seq.prep(x) for x in old.charts(rr)]
 banks=[]
 for k,test in enumerate(Fset):
  r1=[r for r in rr if r['song_group'] not in test];r2=[r for r in rr if r['song_group'] in test]
  for h in ('pack_sha256','event_sha256','audio_sha256','chart_sha256'):
   assert not {r[h] for r in r1 if r[h]}&{r[h] for r in r2 if r[h]},h
  fit=[x for x in data if x[0] not in test];val=[x for x in data if x[0] in test]
  banks.append((fit,val))
 write('folds.json',[{'fold':k+1,'fit_groups':sorted({x[0] for x in f}),'fold_diag_groups':sorted({x[0] for x in v}),
                       'fit':seq.coverage(f),'diag':seq.coverage(v)} for k,(f,v) in enumerate(banks)])
 return banks
def loss(net,bt,mode,gen):
 # Real histories and actual labels anchor both methods.
 o,_=net.enc(bt['id'],bt['f']);m=bt['m'];c=bt['core'];hlog,dlog=net.hold(o,m)
 lm=(m.unsqueeze(-1)&(1<<torch.arange(6,device=DEV)))!=0;cm=lm&c.unsqueeze(-1);y=bt['dur']>0;dm=cm&y
 lane=F.cross_entropy(net.masklogits(o,bt['occ'])[c],m[c]-1)
 h=F.binary_cross_entropy_with_logits(hlog[cm],y[cm].float())
 d=F.cross_entropy(dlog[dm],bt['bin'][dm]) if dm.any() else dlog.sum()*0.
 if mode:
  # Single coherent additive observation disturbance to past-12-row LN fraction, not alternate physical history.
  # No hard labels scored on perturbed observation. Soft target from original conditional LN head detached.
  x=bt['f'].clone()
  bias=(torch.rand((x.shape[0],1),device=DEV,generator=gen)-.5)*.5
  x[:,:,6]=(x[:,:,6]+bias).clamp(0,1)
  u,_=net.enc(bt['id'],x);lh,_=net.hold(u,m)
  true=hlog[cm].detach();q=true.sigmoid();p=lh[cm]
  # Stable KL Bernoulli in nats. No True note labels enter this term.
  reg=(F.binary_cross_entropy_with_logits(p,q,reduction='none')-F.binary_cross_entropy_with_logits(true,q,reduction='none')).mean()
 else:reg=h*0.
 return lane+.48*h+.25*d+.25*reg,(lane,h,d,reg)
def save(net,path,meta):
 f=HERE/path;t=f.with_suffix('.tmp');torch.save({'schema':'6k-grouped-history-feedback-cv','state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},**meta},t);t.replace(f)
def train(fold,fit,k,mode,reps,initial):
 torch.manual_seed(SEED+fold);torch.cuda.manual_seed_all(SEED+fold)
 net=NET().to(DEV);net.load_state_dict(initial)
 opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.004)
 idx=seq.chunks(fit);rng=random.Random(SEED+fold);gen=torch.Generator(device=DEV).manual_seed(SEED+fold+1111)
 hist=[];start=time.monotonic();steps=0;name=f'f{fold}-{k}'
 for e in range(1,13):
  net.train();rng.shuffle(idx);vals=np.zeros(4);nb=0
  for g in opt.param_groups:g['lr']=.00035+.00135*.5*(1+math.cos(math.pi*(e-1)/11))
  for i in range(0,len(idx),seq.BS):
   bt=seq.batch(fit,idx[i:i+seq.BS],DEV);L,met=loss(net,bt,mode,gen);opt.zero_grad(set_to_none=True);L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
   vals+=np.array([float(x.detach()) for x in met]);nb+=1;steps+=1
  assert np.isfinite(vals).all()
  fname=name+'.pt';save(net,fname,{'fold':fold,'branch':k,'epoch':e,'steps':steps,'reps':reps,'fit_groups':len({x[0] for x in fit})})
  rec={'epoch':e,'steps':steps,'seconds':round(time.monotonic()-start,2),'nats_lane_ln_duration_KL':(vals/nb).tolist()};hist.append(rec)
  write(name+'-train.json',hist)
  if e in (1,4,8,12):log('epoch_saved',fold=fold,branch=k,**rec);health()
  if stop():raise KeyboardInterrupt('STOP')
 return net.eval()
@torch.no_grad()
def slope(net,data):
 """Counterfactual sensitivity, identical true prefix hidden state and current real mask.
 Alter only CURRENT ratio scalar for each bucket; never change physical hold graph, current mask or true lane.
 No loss on contradictory labels. Mean per head and per true tap/LN.
 """
 gs=defaultdict(Counter)
 levels=[0.,.25,.50,.75]
 for n,(g,key,rows,a) in enumerate(data):
  ids=ev.T(a['id'],DEV,torch.long)[None];f=ev.T(a['f'],DEV)[None];m=ev.T(a['m'],DEV,torch.long)[None]
  d=ev.T(a['dur'],DEV,torch.long)[None];selected=ev.T(seq.LMASK[a['m']],DEV)[None];y=d>0
  zz=net.inp(torch.cat((net.emb(ids).flatten(-2),f),-1));r,_=net.gru(zz);hprev=torch.cat((torch.zeros_like(r[:,:1]),r[:,:-1]),1)[0]
  # Each row run as one-step GRU with its true history's prior hidden state.
  outs=[]
  for level in levels:
   x=f.clone();x[:,:,6]=level
   z=net.inp(torch.cat((net.emb(ids).flatten(-2),x),-1))[0]
   v,_=net.gru(z[:,None],hprev[None]);o=net.out(torch.cat((v[:,0],z),-1));h,_=net.hold(o,m[0])
   outs.append(h.sigmoid())
  p=torch.stack(outs,0);y=y[0];selected=selected[0]
  k=gs[g]
  for label,mk in [('all',selected),('tap',selected&~y),('ln',selected&y)]:
   cnt=mk.sum().item();k[label+'_n']+=cnt
   if cnt:
    ps=p[:,mk]
    for j in range(4):k[label+f'_p{j}']+=ps[j].sum().item()
    k[label+'_abs_span']+=(ps[3]-ps[0]).abs().sum().item()
    k[label+'_signed_span']+=(ps[3]-ps[0]).sum().item()
    k[label+'_abs_step']+=(ps[1:]-ps[:-1]).abs().sum().item()/3
  if n%12==0 and stop():raise KeyboardInterrupt('STOP')
 scores={}
 for g,k in gs.items():
  v={}
  for lbl in ('all','tap','ln'):
   z=k[lbl+'_n']
   v[lbl+'_heads']=z
   for suffix in ('p0','p1','p2','p3','abs_span','signed_span','abs_step'):
    v[lbl+'_'+suffix]=k[lbl+'_'+suffix]/z if z else None
  scores[g]=v
 return scores
def mmean(d):
 return {k:ev.fmean(v[k] for v in d.values()) for k in next(iter(d.values()))}
def abs_err(dst,truth,key):
 return {k:abs(v[key]-truth[k][key]) for k,v in dst.items()}
def combine(results):
 truth={};out={k:{'t':{},'slope':{},'roll':{},'count':Counter(),'full':Counter()} for k in ('teacher','robust')}
 for one in results:
  truth.update(one['reference']['per_group'])
  for k in out:
   v=one['branches'][k];d=out[k]
   d['t'].update(v['teacher']['per_group']);d['slope'].update(v['slope']);d['roll'].update(v['rollout']['per_group'])
   d['count'].update(v['rollout']['counts']);d['full'].update(v['rollout']['full_hold_counts'])
 assert len(truth)==81
 ret={}
 for k,d in out.items():
  ret[k]={'groups':len(d['t']),'teacher':mmean(d['t']),'slope':mmean(d['slope']),'rollout':mmean(d['roll']),
          'counts':dict(d['count']),'full_hold_counts':dict(d['full'])}
 ma={}
 for m in ('ln_per_head','ln500_per_head','triple_per_emitted_row','fourplus_per_emitted_row','heads_per_grid','p95_peak_hand_in_preceding_1s'):
  a=abs_err(out['teacher']['roll'],truth,m);b=abs_err(out['robust']['roll'],truth,m)
  ma[m]={'teacher_mae':ev.fmean(a.values()),'robust_mae':ev.fmean(b.values()),'winning_groups':sum(b[g]<a[g] for g in a)}
 t,r=ret['teacher'],ret['robust']
 gate={'no_missing_or_collision':r['counts']['rows']==r['counts']['grid']==175793 and r['counts']['violations']==0,
       'lane_delta_le_002':r['teacher']['lane_bits']-t['teacher']['lane_bits']<=.02,
       'LN_delta_le_002':r['teacher']['hold_bits']-t['teacher']['hold_bits']<=.02,
       'tap_span_reduced_ge_20pct':r['slope']['tap_abs_span']<=.8*t['slope']['tap_abs_span'],
       'autoregressive_LN_group_error_reduced_ge_2pp':ma['ln_per_head']['teacher_mae']-ma['ln_per_head']['robust_mae']>=.02,
       'threepress_group_error_no_worse_by_more_than_1pp':ma['triple_per_emitted_row']['robust_mae']-ma['triple_per_emitted_row']['teacher_mae']<=.01}
 return {'scope':'3-fold grouped CV entirely within previously used 81 mother-song training groups; not independent project test','reference':mmean(truth),
         'reference_counts':{'rows':sum(x['reference']['counts']['rows'] for x in results),'heads':sum(x['reference']['counts']['heads'] for x in results)},
         'combined':ret,'rollout_abs_error':ma,'gate':gate,'warrants_independent_test':all(gate.values()),'deployment':False}
def main():
 global T0,LAST
 T0=time.monotonic();LAST=0.
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 seq.setup();torch.cuda.set_per_process_memory_fraction(.12);health();old.stop=stop
 banks=prep_cv();results=[]
 for j,(fit,diag) in enumerate(banks,1):
  assert len({x[0] for x in fit})==54 and len({x[0] for x in diag})==27
  log('fold_start',fold=j,fit=seq.coverage(fit),internal_diag=seq.coverage(diag))
  reps=seq.pack_reps(fit);torch.manual_seed(SEED+j);start=NET();initial={k:v.detach().clone() for k,v in start.state_dict().items()};del start
  fold={'fold':j,'fit':seq.coverage(fit),'diag':seq.coverage(diag),'reference':old.pf_report(old.collect_profiles(diag)),'branches':{}}
  # Two fixed trained weight sets before either score; no cross-fold checkpoint sharing.
  models={}
  for k,mode in [('teacher',False),('robust',True)]:models[k]=train(j,fit,k,mode,reps,initial)
  for k,net in models.items():
   tests=old.checks(net,reps);m=old.tmetrics(net,diag,reps);s=slope(net,diag);r,_=old.roll(net,diag,reps,True,label=f'fold{j}-{k}-joint');fold['branches'][k]={'checkpoint_sha256':seq.sha(HERE/f'f{j}-{k}.pt'),'teacher':m,'slope':s,'rollout':r,'tests':tests}
   log('fold_branch_done',fold=j,branch=k,teacher_lane=m['macro']['lane_bits'],teacher_ln=m['macro']['hold_bits'],tap_ratio_span=mmean(s)['tap_abs_span'],
       ln=r['macro']['ln_per_head'],triple=r['macro']['triple_per_emitted_row'],long=r['macro']['ln500_per_head'],heads=r['counts']['heads'],blocked=r['scheduler'].get('blocked',0),six=r['full_hold_counts']['six_after'])
  write(f'fold{j}-result.json',fold);results.append(fold);models.clear();del net;torch.cuda.empty_cache()
 final=combine(results);write('cv-result.json',final);log('cv_done',gate=final['gate'],elapsed_s=round(time.monotonic()-T0,2),peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1));health()
if __name__=='__main__':main()
