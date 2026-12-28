"""Train-only experiment; no validation.csv, holdout, music or deployment."""
from pathlib import Path
import sys,os,ctypes,hashlib,csv,io,json,math,time,random,copy
from collections import Counter,defaultdict
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PREV=ROOT/'25-6K-GPU-Sequence-Pilot-20261228'
sys.path.insert(0,str(PREV))
import sequence as seq
from corpus import charts,digest,HASHES
from model import State,COL,BITS
from evaluate import Profile
import validate_sequence as evalu
NET=seq.Net;# identical to previous pilot; no old checkpoint loaded
SEED=282617;BS=seq.BS;CORE=seq.CORE;BURN=seq.BURN
DEV=torch.device('cuda')
def split():
 raw=(ROOT/'23-Evening-Split-20261228'/'train.csv').read_bytes()
 assert digest(raw)==HASHES['train']
 rows=[r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))) if (r['status'],r['mode'],r['keys'],r['specialstyle'])==('ordinary_candidate','3','6','0')]
 assert all(not r['problem'] and not r['special_hint'] and r['split']=='train' for r in rows)
 gs={r['song_group'] for r in rows};assert (len(rows),len(gs))==(263,108)
 c=set(sorted(gs,key=lambda g:hashlib.sha256(('ln-rollout-20261228-v1:'+g).encode()).hexdigest())[:27])
 fit=[r for r in rows if r['song_group'] not in c];diag=[r for r in rows if r['song_group'] in c]
 assert (len(fit),len(diag))==(191,72)
 for k in ('pack_sha256','chart_sha256','audio_sha256','event_sha256'):
  assert not {r[k] for r in fit if r[k]}&{r[k] for r in diag if r[k]}, k
 return fit,diag
def jwrite(name,v):
 f=HERE/name;t=f.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(f)
def log(stage,**v):seq.log(stage,**v)
def stop():return (HERE/'STOP').exists()
def safe_draw(w,rng):
 w=np.asarray(w,dtype=np.float64);c=w.cumsum();assert c[-1]>0
 return min(len(w)-1,int(np.searchsorted(c,rng.random()*c[-1],side='right')))
def joint(st,t,nxt,cols,weights,reps,rng,guard):
 """Exactly condition independent categorical head types (tap + duration bins) on a guaranteed available lane at next candidate onset, only if required."""
 ds=(0,*reps);cols=list(cols);assert all(st.ends[c]<=t for c in cols)
 assert nxt is None or t<nxt
 if not guard or nxt is None or any(c not in cols and st.ends[c]<=nxt for c in range(6)):
  return [(c,ds[safe_draw(w,rng)]) for c,w in zip(cols,weights)],False
 safe=np.asarray([d<=nxt-t for d in ds]);assert safe[0]
 prior=1.;first=[]
 for w in weights:
  p=float(np.sum(w[safe])/np.sum(w));p=max(0.,min(1.,p));first.append(prior*p);prior*=1.-p
 ji=safe_draw(first,rng)
 ans=[]
 for i,(c,w) in enumerate(zip(cols,weights)):
  w=w.copy()
  if i<ji:w[safe]=0.
  elif i==ji:w[~safe]=0.
  ans.append((c,ds[safe_draw(w,rng)]))
 return ans,True
class Extra(Profile):
 def __init__(self):
  super().__init__();self.ex=Counter()
 def update(self,t,notes,st,nxt=None):
  super().update(t,notes,st);occ=st.occupied(t)
  post=occ|sum(1<<c for c,n in notes if n>0)
  self.ex['six_after']+=int(post==63)
  self.ex['six_after_valid']+=int(post==63 and nxt is not None and (any(st.ends[c]==nxt or t<st.ends[c]<nxt for c in range(6)) or any(0<n<=nxt-t for c,n in notes)))
  self.ex['whole_six_ln_current']+=int(len(notes)==6 and all(n>0 for c,n in notes))
  self.ex['deadlocked_before']+=int(occ==63)
  self.ex['ln_rows']+=int(any(n>0 for c,n in notes))
 def report(self):
  d=super().report();d.update({k:self.ex[k] for k in ('six_after','six_after_valid','whole_six_ln_current','deadlocked_before','ln_rows')});d['heads_per_grid']=self.c['heads']/max(1,self.c['grid']);return d
def collect_profiles(data):
 gs={}
 for g,key,rows,a in data:
  p=gs.setdefault(g,Extra());p.reset();s=State()
  for i,(t,bp,ns) in enumerate(rows):
   nxt=rows[i+1][0] if i+1<len(rows) else None
   p.update(t,ns,s,nxt);s.advance(t,ns)
 return gs
def aggregate(pro,groups):
 gg={}
 for p,g in zip(pro,groups):
  a=gg.setdefault(g,Extra());a.c.update(p.c);a.ex.update(p.ex)
  for h,kc in zip(a.hh,p.hh):h.update(kc)
 return gg
def pf_report(gg):
 per={g:p.report() for g,p in gg.items()};macro={k:evalu.fmean(v[k] for v in per.values()) for k in next(iter(per.values()))}
 tot=Counter();ee=Counter()
 for p in gg.values():tot.update(p.c);ee.update(p.ex)
 return {'macro':macro,'counts':dict(tot),'full_hold_counts':dict(ee),'per_group':per}
@torch.no_grad()
def roll(net,data,reps,guard,collect=False,label=''):
 """Known reference onset grid. Simulated rows are the only history; target labels are not read for rollout."""
 net.eval();grids=[[(t,bp) for t,bp,ns in x[2]] for x in data];n=len(data);ss=[State() for _ in data];pr=[Extra() for _ in ss]
 for p in pr:p.reset()
 rng=[random.Random(int(x[1][:16],16)^671926) for x in data]
 hid=torch.zeros((1,n,seq.H),device=DEV);ct=Counter()
 # Use independently simulated causal inputs or copy true target arrays after entire generation.
 simarr=[{k:np.zeros_like(x[3][k]) for k in ('id','f','occ')} for x in data] if collect else None
 maxlen=max(map(len,grids))
 for i in range(maxlen):
  act=[j for j in range(n) if i<len(grids[j])];aa=torch.as_tensor(act,device=DEV,dtype=torch.long)
  fs=[seq.feat(ss[j],*grids[j][i]) for j in act];ids,fts,oc=map(list,zip(*fs))
  o,hn=net.enc(torch.as_tensor(ids,device=DEV,dtype=torch.long)[:,None],torch.as_tensor(fts,device=DEV,dtype=torch.float32)[:,None],hid.index_select(1,aa))
  occ=torch.as_tensor(oc,dtype=torch.long,device=DEV);hid.index_copy_(1,aa,torch.where((occ!=63)[None,:,None],hn,hid.index_select(1,aa)))
  o=o[:,0];p=net.masklogits(o,occ).softmax(-1).cpu().numpy();m=[safe_draw(p[k],rng[j])+1 if oc[k]!=63 else 0 for k,j in enumerate(act)]
  hp,dp=net.hold(o,torch.as_tensor(m,device=DEV,dtype=torch.long))
  hp=hp.sigmoid().cpu().numpy().astype(np.float64);dp=dp.softmax(-1).cpu().numpy().astype(np.float64)
  for k,j in enumerate(act):
   st=ss[j];t=grids[j][i][0];nxt=grids[j][i+1][0] if i+1<len(grids[j]) else None
   if collect:
    a=simarr[j];a['id'][i],a['f'][i],a['occ'][i]=fs[k]
   ct['scheduled']+=1
   if m[k]:
    assert not m[k]&oc[k]
    cs=COL[m[k]];weights=np.array([[1-hp[k,c],*(hp[k,c]*dp[k,c])] for c in cs],dtype=np.float64)
    ns,con=joint(st,t,nxt,cs,weights,reps,rng[j],guard);ct['conditioned_rows']+=con
    assert sum(1<<c for c,_ in ns)==m[k]
   else:
    if guard:raise ValueError('joint decode deadlock')
    ns=[];ct['blocked']+=1
   if guard and nxt is not None and all(st.ends[c]>nxt or any(k==c and t+d>nxt for k,d in ns) for c in range(6)):
    raise ValueError('blocked known next event')
   pr[j].update(t,ns,st,nxt);st.advance(t,ns)
  if i and i%1500==0:log('roll',variant=label,row_index=i,total_max=maxlen)
  if i%250==0 and stop():raise KeyboardInterrupt('STOP')
 meta=pf_report(aggregate(pr,[x[0] for x in data]));meta['scheduler']=dict(ct)
 if collect:
  pseudo=[]
  for da,x in zip(simarr,data):
   # The model never saw these labels during generation; now supervise only compatible target masks.
   true=x[3];ok=(da['occ'] & true['m'])==0;da.update({k:true[k] for k in ('m','dur','bin')},eligible=ok)
   pseudo.append((x[0],x[1],x[2],da))
  return meta,pseudo
 return meta,None
def minibatch(data,pseudo,inds,rng,blend):
 n=len(inds);L=BURN+CORE;shapes={'id':(3,),'f':(seq.NF,),'occ':(),'m':(),'dur':(6,),'bin':(6,)}
 arr={k:np.zeros((n,L)+sh,np.float32 if k=='f' else np.int64) for k,sh in shapes.items()}
 arr['m'][:]=1;core=np.zeros((n,L),np.bool_);ct=Counter()
 for j,(idx,s) in enumerate(inds):
  use=pseudo is not None and rng.random()<blend;x=pseudo[idx] if use else data[idx]
  raw=x[3];a=max(0,s-BURN);b=min(len(raw['m']),s+CORE);l=b-a
  for k in arr:arr[k][j,:l]=raw[k][a:b]
  elig=raw['eligible'][s:b] if use else np.ones((b-s,),np.bool_)
  core[j,s-a:l]=elig
  if use:ct['pseudo_requested']+=b-s;ct['pseudo_admissible']+=int(elig.sum())
  else:ct['real']+=b-s
 out={k:torch.from_numpy(v).to(DEV) for k,v in arr.items()};out['core']=torch.from_numpy(core).to(DEV)
 return out,ct
def save(net,tag,e,steps,reps):
 f=HERE/(tag+'.pt');tmp=HERE/(tag+'.writing');torch.save({'schema':'6k-joint-train-only-v1','epoch':e,'steps':steps,'state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},'reps':reps,'seed':SEED},tmp);tmp.replace(f)
def restore(tag):
 d=torch.load(HERE/(tag+'.pt'),map_location='cpu',weights_only=True);m=NET().to(DEV);m.load_state_dict(d['state']);return m
def train(net,data,reps,tag,E,lr,pseudo=None,base=0):
 opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.004);idx=seq.chunks(data);rng=random.Random(SEED+base);mix=random.Random(SEED+base+999)
 history=[];started=time.monotonic();steps=0
 for e in range(1,E+1):
  net.train();rng.shuffle(idx);s=np.zeros(4);tot=0;ct=Counter()
  for p in opt.param_groups:p['lr']=lr*(.30+.70*.5*(1+math.cos(math.pi*(e-1)/max(1,E-1))))
  for a in range(0,len(idx),BS):
   bt,meta=minibatch(data,pseudo,idx[a:a+BS],mix,.5);ct.update(meta);v=seq.losses(net,bt);opt.zero_grad(set_to_none=True);v[0].backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
   steps+=1;tot+=1;s+=np.array([float(z.detach()) for z in v]);assert np.isfinite(s).all()
  save(net,tag,e+base,steps,reps)
  r={'epoch':e+base,'stage_steps':steps,'stage_elapsed_s':round(time.monotonic()-started,2),'mean_batch_loss_nats':(s/tot).tolist(),**dict(ct)}
  history.append(r);log('epoch_saved',variant=tag,**r)
  jwrite(tag+'-train.json',history)
  if stop():raise KeyboardInterrupt('STOP')
  if time.monotonic()-T0>900:raise KeyboardInterrupt('budget exhausted after checkpoint')
 return history
def checks(net,reps):
 tests=evalu.tests(net,DEV)
 # for a long gap, a deterministic alternating mix permits six LN and no forced tap.
 s=State();rng=random.Random(33);w=np.zeros((6,7),dtype=np.float64);w[:,1]=1.;ns,g=joint(s,0,reps[0]+1,tuple(range(6)),w,reps,rng,True)
 assert g and len(ns)==6 and all(d>0 for _,d in ns);tests.append('six simultaneous legal LN permitted if timely release')
 # At a narrow next onset, at least a timely tap/release required; tests never delete or clip heads.
 w=np.zeros((6,7),dtype=np.float64);w[:,0]=1e-4;w[:,1]=1-1e-4
 for i in range(120):
  ns,g=joint(s,0,max(1,reps[0]-1),tuple(range(6)),w,reps,rng,True);assert g and len(ns)==6 and any(d==0 for c,d in ns)
 tests.append('joint release protects imminent next onset and preserves all selected heads')
 # Prior selected holds ending by next row make constraint unnecessary.
 p=State();p.advance(0,[(0,100)]);w=np.zeros((5,7),np.float64);w[:,6]=1.
 ns,g=joint(p,50,100,tuple(range(1,6)),w,reps,rng,True);assert not g and len(ns)==5 and all(d==reps[-1] for c,d in ns)
 tests.append('previous hold releasing exactly at next onset permits all selected long notes')
 # Analytical 2-lane product conditioned on at least one timely release: binary B first probability .25/(.25+.75*.5)=.4.
 st=State();st.advance(-1,[(i,10000) for i in range(4)])
 w=np.zeros((2,7));w[0,0]=.25;w[0,6]=.75;w[1,0]=.5;w[1,6]=.5
 n=0
 for i in range(4000):
  ns,g=joint(st,0,1,(4,5),w,reps,rng,True);assert g and any(d==0 for c,d in ns);n+=ns[0][1]==0
 assert .36 < n/4000 < .44;tests.append('conditioned product frequencies match analytic probability to tolerance')
 return tests
def tmetrics(net,data,reps):
 gs,bins=evalu.teacher(net,data,DEV,reps);scores={g:evalu.summary(c) for g,c in gs.items()}
 return {'groups':len(gs),'macro':{k:evalu.fmean(v[k] for v in scores.values()) for k in next(iter(scores.values()))},'per_group':scores,'ln_reliability_rows10':bins}
def main():
 global T0;T0=time.monotonic()
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 seq.setup();torch.cuda.set_per_process_memory_fraction(.30)
 assert torch.cuda.is_available()
 log('hardware',gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda)
 fit,diag=split();log('split',fit_charts=len(fit),fit_groups=81,diag_charts=len(diag),diag_groups=27)
 data=[seq.prep(r) for r in charts(fit)];reps=seq.pack_reps(data);log('fit_rows',**seq.coverage(data),reps=reps)
 net=NET().to(DEV);log('preflight',params=sum(p.numel() for p in net.parameters()))
 hist=checks(net.eval(),reps);log('checks',passed=len(hist))
 # 12 epochs from scratch on 81 groups. Neither target nor decoder sees calibration 27.
 train(net,data,reps,'base12',12,.0017)
 replay,pseudo=roll(net,data,reps,True,collect=True,label='fit-base-joint')
 elig=sum(int(x[3]['eligible'].sum()) for x in pseudo);alln=sum(len(x[2]) for x in pseudo)
 jwrite('fit-self-history.json',{'stats':replay,'compatible_rows':elig,'total_rows':alln,'compatibility_rate':elig/alln})
 log('self_history',compatible=elig,total=alln,compatibility=elig/alln,fit_ln_macro=replay['macro']['ln_per_head'])
 # Compare both branches at exactly same model initialization, seeded chunk order, steps and LR.
 for name,p in [('teacher18',None),('feedback18',pseudo)]:
  net=restore('base12');train(net,data,reps,name,6,.00048,pseudo=p,base=12)
 # No validation-day or sealed manifest read. Diagnostic labels opened only after both variants checkpoints.
 dat=[seq.prep(r) for r in charts(diag)];ref=pf_report(collect_profiles(dat));log('diag_rows',**seq.coverage(dat))
 out={'basis':'strict train-only 191/81 fit; 72/27 previously examined diagnostic groups','diagnostic_is_final_holdout':False,
 'fit':seq.coverage(data),'internal_diagnostic':seq.coverage(dat),'representative_durations_ms':reps,'tests':hist,'reference':ref,'variants':{}}
 for v in ('base12','teacher18','feedback18'):
  net=restore(v);net.eval();a=tmetrics(net,dat,reps);log('teacher_score',variant=v,macro=a['macro'])
  res={}
  # Equal reference grid for all. Raw and joint illustrate decoding changes separately.
  for tag,g in [('raw',False),('joint',True)]:
   r,_=roll(net,dat,reps,g,label=v+'-'+tag);res[tag]=r
   log('roll_done',variant=v,decoder=tag,scheduled=r['scheduler']['scheduled'],blocked=r['scheduler'].get('blocked',0),ln=r['macro']['ln_per_head'],three=r['macro']['triple_per_emitted_row'],six=r['full_hold_counts'].get('six_after',0))
  out['variants'][v]={'checkpoint_sha256':seq.sha(HERE/(v+'.pt')),'teacher':a,'rollout':res};jwrite('diagnostic-results.json',out)
 log('done',elapsed_s=round(time.monotonic()-T0,2),allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1),deployment=False)
if __name__=='__main__':main()
