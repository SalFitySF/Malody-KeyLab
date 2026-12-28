"""G training-only 3-fold timing micro-model with frozen F proposals. No GPU/audio decoding/outer data."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json,sys,math,hashlib,collections as C,time
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;FP=ROOT/'30-Onset-F-Pilot-20261228';DP=ROOT/'27-Onset-GPU-Prep-20261228';EP=ROOT/'29-Onset-E-Pilot-20261228'
sys.path[:0]=[str(FP),str(DP),str(EP)]
import runtime_f,pilot_f as f,gpu_onset as b
torch.set_num_threads(1)
ACTIONS=np.arange(-30,31,10,dtype='f');TOL=45.;NB=9
REG_HASH=_private_digest('44_pilot_g_receipt_1')
def sha(p):
 with p.open('rb') as x:return hashlib.file_digest(x,'sha256').hexdigest()
def obj(p,x):(HERE/p).write_text(json.dumps(x,allow_nan=False,indent=2,ensure_ascii=True),'utf-8')
def ck(x,msg):
 if not x:raise ValueError(msg)
def note(stage,**kw):
 s=json.dumps(dict(stage=stage,**kw));print(s,flush=True)
 with (HERE/'progress.jsonl').open('a',encoding='utf-8') as d:d.write(s+'\n')
def inp():
 p=FP/'F-training-input-frozen.json';ck(sha(p)==REG_HASH,'wrong frozen registry');r=json.loads(p.read_text())
 # Filter first. Never resolve/read the outer calibration entries' paths or labels.
 train=[x for x in r['training_only_feature_cache'] if x['partition']=='fit']
 ck(len({x['group'] for x in train})==110 and len(train)==111,'wrong fit corpus')
 known={str(z['path']):z['sha256'] for z in r['frozen_dependencies']}
 for p0 in (FP/'pilot_f.py',FP/'runtime_f.py',FP/'policy-frozen.json',FP/'seed-122830.pt',FP/'seed-122831.pt',FP/'seed-122832.pt',DP/'old_inference_only'/'model_C.json'):
  ck(sha(p0)==known[p0.relative_to(ROOT).as_posix()],'F frozen dependency changed')
 groups=sorted({x['group'] for x in train});folds={g:i%3 for i,g in enumerate(groups)}
 # Only the fit-side identities and existing cache hashes are restated.
 obj('fit-only-folds.json',dict(fold_by_group=folds,fit_audio_count=len(train),fit_groups=len(groups),fit_feature_sha256={x['audio']:x['cache']['sha256'] for x in train},prior_registry_sha256=REG_HASH,outer_calibration_opened=False,development_opened=False,sealed_opened=False))
 return train,folds
def read(rec):
 m=(ROOT/rec['cache']['path']).resolve(strict=True)
 ck(m.is_relative_to((DP/'private-cache'/'train').resolve()) and sha(m)==rec['cache']['sha256'],'fit cache mismatch')
 with np.load(m,allow_pickle=False) as a:
  mel=a['mel'];times=a['head_ms'];idx=a['chart_offsets'];keys=a['keys'];ns=int(a['n_samples'])
 refs={}
 for k in sorted(set(keys)):
  aa=[times[idx[j]:idx[j+1]].astype('int32') for j in np.flatnonzero(keys==k)];refs[int(k)]=list({q.tobytes():q for q in aa}.values())
 ck(all(len(r)>0 and r[0]>=0 and r[-1]<ns/24 for rr in refs.values() for r in rr),'fit reference boundaries')
 return mel,ns,refs
def local_data(m,t,sc,duration):
 x=np.clip(m.astype('f'),-25.,18.);n=len(m);broad=logsumexp(x.reshape(n,4,20),axis=2);fl=np.maximum(0,np.diff(x,axis=0,prepend=x[:1])).reshape(n,4,20).mean(axis=2)
 q=(np.asarray(t)//10).astype(int);off=np.arange(-4,5);jj=np.clip(q[:,None]+off[None,:],0,n-1)
 lev=broad[jj];flx=fl[jj];c0=np.median(lev,axis=1);pk=np.argmax(flx,axis=1)
 values=np.take_along_axis(flx,pk[:,None,:],axis=1)[:,0,:];prom=values>1.3*np.median(flx,axis=1)+.08
 prev=np.r_[1000.,np.diff(t)];nxt=np.r_[np.diff(t),1000.]
 isolated=(prev>=100)&(nxt>=100)&(t>=40)&(t+40<duration)
 combined=np.column_stack([((lev-c0[:,None,:])/4).reshape(len(t),-1),(flx/2).reshape(len(t),-1),sc,np.clip(prev/300,0,3),np.clip(nxt/300,0,3),np.clip(broad[q]/20,-3,3)])
 return np.clip(combined,-6,6).astype('f'),isolated,(pk-4)*10,prom
def tr_labels(t,refs,flux,isolated):
 rr=[];ww=[]
 for r in refs:
  q=np.searchsorted(r,t-TOL);q2=np.searchsorted(r,t+TOL,'right');z=np.clip(q,0,len(r)-1)
  refN=np.searchsorted(t,r+TOL,'right')-np.searchsorted(t,r-TOL)
  ok=(q2-q==1)&(refN[z]==1)
  ds=np.full(len(t),np.nan,'f');ds[ok]=r[z[ok]]-t[ok]
  re=np.clip((r.astype('int64')+5)//10,0,len(flux)-1);en=np.max(np.stack([flux[np.clip(re+k,0,len(flux)-1)] for k in (-1,0,1)]),axis=0);isweak=en<np.median(en)
  w=np.zeros(len(t),'f');w[ok]=isweak[z[ok]];rr.append(ds);ww.append(w)
 dv=np.asarray(rr);w=np.asarray(ww);n=np.isfinite(dv).sum(0);s=np.flatnonzero(isolated&(n>=math.ceil(len(refs)/2))&(n>0))
 if len(s):
  a=dv[:,s];mi=np.nanmin(a,axis=0);ma=np.nanmax(a,axis=0);valid=(ma-mi<=15);s=s[valid];md=np.nanmedian(dv[:,s],axis=0);cls=np.clip(np.rint(md/10),-3,3).astype(int)+3;weak=w[:,s].sum(0)/n[s]
 else:cls=np.array([],int);weak=np.array([]);md=np.array([])
 return s,cls.astype('int64'),(1.+.7*weak).astype('f'),md
def prepare(entries,loaded):
 models,pol=loaded;data=[];audit=[]
 for i,r in enumerate(entries):
  m,n,refs=read(r);tt,ll,xx,flux=f.features(m);keep=tt<n/24;tt,ll,xx=tt[keep],ll[keep],xx[keep]
  for k,rr in refs.items():
   delta,g=f.modelout(models,xx,k);sc=f.policy_score(ll,delta,g,pol['rs'],pol['noise_cut']);sel=sc>=.45;t,s=tt[sel],sc[sel];ck(len(t)>0,'F no proposals on fit audio/keys')
   x,iso,peaks,prom=local_data(m,t,s,n/24);ix,y,w,med=tr_labels(t,rr,flux,iso)
   a=dict(group=r['group'],aid=r['audio'],keys=k,t=t,s=s,refs=rr,flux=flux,x=x,iso=iso,peaks=peaks,prom=prom,duration=n/24,ix=ix,y=y,w=w,md=med);data.append(a)
   audit.append(dict(group=r['group'],audio=r['audio'],keys=k,unique_refs=len(rr),candidate_count=len(t),isolated=int(iso.sum()),eligible_labels=len(ix),class_hist=np.bincount(y,minlength=7).tolist()))
  if (i+1)%24==0:note('feature_progress',audio_done=i+1)
 obj('candidate-audit.json',dict(branches=audit,fit_groups=110,outer_calibration_opened=False))
 return data
class Net(nn.Module):
 def __init__(self,n):super().__init__();self.a=nn.Linear(n,48);self.norm=nn.LayerNorm(48);self.b=nn.Linear(48,7)
 def forward(self,x):return self.b(F.silu(self.norm(self.a(x))))
def train(sub,fold):
 groups=C.defaultdict(list)
 for a in sub:
  if len(a['ix']):groups[a['group']].append(a)
 names=sorted(groups);ck(len(names)>0,'no eligible labels');dat={}
 for g,al in groups.items():
  dat[g]=(np.concatenate([a['x'][a['ix']] for a in al]),np.concatenate([a['y'] for a in al]),np.concatenate([a['w'] for a in al]))
 rng=np.random.default_rng(281228+fold);torch.manual_seed(281228+fold);net=Net(next(iter(dat.values()))[0].shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
 ck(all(x.shape[1]==next(iter(dat.values()))[0].shape[1] for x,y,w in dat.values()),'feature dimension mismatch')
 begin=time.perf_counter()
 for epoch in range(1,7):
  agg=[]
  for _ in range(64):
   aa=[];bb=[];cc=[]
   for j in range(32):
    x,y,w=dat[names[rng.integers(len(names))]];ix=rng.integers(len(y),size=32);aa.append(x[ix]);bb.append(y[ix]);cc.append(w[ix])
   X,Y,W=torch.as_tensor(np.concatenate(aa)),torch.as_tensor(np.concatenate(bb)),torch.as_tensor(np.concatenate(cc));pr=net(X);loss=(F.cross_entropy(pr,Y,reduction='none',label_smoothing=.05)*W).sum()/W.sum();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();agg.append(float(loss.detach()))
  note('epoch',fold=fold,epoch=epoch,mean_loss=float(np.mean(agg)))
 torch.save(dict(state=net.state_dict(),epoch=6,input_width=next(iter(dat.values()))[0].shape[1],fit_groups=names,seed=281228+fold,source_registry=REG_HASH),HERE/f'fold-{fold}.pt')
 note('fold_fit_done',fold=fold,fit_groups=len(names),training_labels=sum(len(q[1]) for q in dat.values()),seconds=round(time.perf_counter()-begin,2));return net.eval()
@torch.no_grad()
def apply(a,net):
 prob=torch.softmax(net(torch.as_tensor(a['x'])),dim=-1).numpy()
 cost=prob@np.abs(ACTIONS[:,None]-ACTIONS[None,:]);choice=np.argmin(cost+1e-6*np.abs(ACTIONS)[None,:],axis=1);ds=ACTIONS[choice]
 g=cost[:,3]-cost[np.arange(len(choice)),choice];sign=np.where(ds>0,prob[:,4:].sum(1),prob[:,:3].sum(1))
 lo=np.maximum(0,choice-1);hi=np.minimum(6,choice+1);bandprob=np.sum(prob*((np.arange(7)[None,:]>=lo[:,None])&(np.arange(7)[None,:]<=hi[:,None])),axis=1)
 cue=(a['prom']&(a['peaks']*np.sign(ds[:,None])>=0)&(abs(a['peaks']-ds[:,None])<=20)).sum(1)>=2
 gate=(ds!=0)&(g>=3)&(sign>=.70)&(bandprob>=.5)&a['iso']&cue
 d=np.where(gate,ds,0);t=a['t']+d
 ck(len(t)==len(a['t']) and np.all(np.diff(t)>=30) and t[0]>=0 and t[-1]<a['duration'],'G timing/order invariant violated')
 counts=dict(total=len(t),isolated=int(a['iso'].sum()),decision_gain=int(((ds!=0)&(g>=3)&(sign>=.70)&(bandprob>=.5)&a['iso']).sum()),moved=int(gate.sum()),action_hist=[int((d==k).sum()) for k in ACTIONS],dense_candidate_moves=int((gate&~a['iso']).sum()))
 return t,d,counts
def pool(data):
 return [(a['group'],a['aid'],a['keys'],a['refs'],{'F':(a['t'],a['s']),'G':(a['G'],a['s'])},a['flux']) for a in data]
def evaluate(data):
 p=pool(data);report=dict(metrics={m:{str(tol):{str(k or 'all'):b.basic(p,m,.45,tol,k) for k in (None,4,6) if k is None or any(x[2]==k for x in p)} for tol in (20,30)} for m in ('F','G')},weak_diag={m:b.diag(p,m,.45) for m in ('F','G')})
 by=C.defaultdict(lambda:C.defaultdict(list));moved=C.Counter()
 for a in data:
  t0,t1=a['t'],a['G'];changed=a['d']!=0
  for r in a['refs']:
   prev=np.r_[1000,np.diff(r)];nxt=np.r_[np.diff(r),1000];dense=(np.minimum(prev,nxt)<=60)
   p0,r0=b.matching(t0,r,20);p1,r1=b.matching(t1,r,20);a0=dict(zip(p0,r0));a1=dict(zip(p1,r1))
   dd0=float(dense[r0].sum()/dense.sum()) if dense.any() else None;dd1=float(dense[r1].sum()/dense.sum()) if dense.any() else None
   by[a['group']][a['aid']].append((dd0,dd1))
   if changed.any():
    touched=np.flatnonzero(changed);moved['moved_candidates_x_chart_refs']+=len(touched)
    for j in touched:
     u=a0.get(j);v=a1.get(j)
     if u is not None and v is None:moved['lost_match20']+=1
     elif u is None and v is not None:moved['new_match20']+=1
     elif u is not None and v is not None:
      if u!=v:moved['different_reference_assignment20']+=1
      else:
       d0=abs(t0[j]-r[u]);d1=abs(t1[j]-r[v]);moved['same_reference_abs_error_better' if d1<d0 else 'same_reference_abs_error_worse' if d1>d0 else 'same_reference_tied']+=1
     else:moved['not_matched_either_not_known_wrong']+=1
 def calc(k):
  allg=[]
  for auds in by.values():
   vals=[]
   for rr in auds.values():
    aa=[r[k] for r in rr if r[k] is not None]
    if aa:vals.append(np.mean(aa))
   if vals:allg.append(np.mean(vals))
  return float(np.mean(allg)) if allg else None
 report['dense_ref_recall20']={'F':calc(0),'G':calc(1)};report['move_ref_diagnostics']=dict(moved)
 report['counts']={'branches':len(data),'candidate_count':sum(len(a['t']) for a in data),'moved':sum(int((a['d']!=0).sum()) for a in data),'isolated':sum(int(a['iso'].sum()) for a in data),'action_hist':np.sum([a['change']['action_hist'] for a in data],axis=0).tolist(),'gates_before_acoustic':sum(a['change']['decision_gain'] for a in data)}
 F20=report['metrics']['F']['20']['all']['macro_song']['f1'];G20=report['metrics']['G']['20']['all']['macro_song']['f1'];F30=report['metrics']['F']['30']['all']['macro_song']['f1'];G30=report['metrics']['G']['30']['all']['macro_song']['f1'];sm=report['metrics']['F']['20']['all']['per_song_f1'];gm=report['metrics']['G']['20']['all']['per_song_f1'];a=np.array([gm[g]-sm[g] for g in sorted(sm)]);ck(len(a)>0,'no eval groups')
 rng=np.random.default_rng(27122026);bb=rng.choice(a,size=(2000,len(a)),replace=True).mean(1)
 report['pair_diff']={'mean':float(a.mean()),'wins':int((a>0).sum()),'tied':int((a==0).sum()),'losses':int((a<0).sum()),'loss_gt_1pp':int((a<-.01).sum()),'groups':len(a),'paired_bootstrap_quantile95':np.quantile(bb,[.025,.975]).tolist()}
 W=report['weak_diag'];d=report['dense_ref_recall20'];report['gates']=dict(f1_20_no_loss=G20>=F20,goal_plus_point1pp=G20>=F20+.001,f1_30_no_loss=G30>=F30,weak_recall_floor=W['G']['weak_head_recall20']>=W['F']['weak_head_recall20']-.005,dense_recall_floor=d['F'] is not None and d['G']>=d['F']-.005,lost_large_song_fraction_le10pct=int((a<-.01).sum())/len(a)<=.10,spacing_order_invariants=True)
 return report
def main():
 if (HERE/'G-RESULT.json').exists():print('already frozen; refusing repeat cross-val');return
 t=time.perf_counter();entries,folds=inp();loaded=runtime_f.load_f(FP);note('fit_only_preprocessing',audios=len(entries),groups=len(folds),fold_counts=dict(C.Counter(folds.values())))
 data=prepare(entries,loaded);note('ready',branches=len(data),candidates=sum(len(a['t']) for a in data),eligible_labels=sum(len(a['ix']) for a in data))
 foldres={}
 for fi in range(3):
  trainset=[a for a in data if folds[a['group']]!=fi];testing=[a for a in data if folds[a['group']]==fi]
  ck(not {a['group'] for a in trainset}&{a['group'] for a in testing},'group leakage')
  net=train(trainset,fi)
  for a in testing:a['G'],a['d'],a['change']=apply(a,net)
  # No fold-level scoring until all fixed models completed, to prevent cross-fold design selection.
  foldres[fi]=len({a['group'] for a in testing})
 rr=evaluate(data);fr={}
 for fi in range(3):
  al=[a for a in data if folds[a['group']]==fi];pp=pool(al);fr[fi]={m:{str(tl):b.basic(pp,m,.45,tl)['macro_song'] for tl in (20,30)} for m in ('F','G')}
 rr.update(folds=fr,metadata=dict(fit_groups=110,inner_folds=foldres,outer_calibration_opened=False,development_opened=False,sealed_opened=False,gpu_started=False,default_changed=False,elapsed_s=round(time.perf_counter()-t,2)))
 obj('G-RESULT.json',rr);note('done',counts=rr['counts'],F20=rr['metrics']['F']['20']['all']['macro_song'],G20=rr['metrics']['G']['20']['all']['macro_song'],F30=rr['metrics']['F']['30']['all']['macro_song'],G30=rr['metrics']['G']['30']['all']['macro_song'],gates=rr['gates'],pair_diff=rr['pair_diff'])
if __name__=='__main__':main()
