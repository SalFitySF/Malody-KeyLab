"""Run only after local CPU prep all-report. No network, chart export, raw media serialization or holdout IO."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import collections as C,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import prep
from prep import HERE,check,obj
sys.path.insert(0,str(HERE/'old_inference_only'))
from local_audio import pcm_logmel
from selector import feature_matrix,peaks,match_counts,prf,score
from research_v2 import feature_context,predict
SEED=122827;W=384;B=32;E=8;H=48;STEPS=96
def note(stage,**kwargs):
 record=dict(stage=stage,**kwargs)
 print(json.dumps(record,ensure_ascii=True),flush=True)
 with (HERE/'gpu-progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=True)+'\n')
def flux(m):
 # Explicit low-cost local strength proxy; not pitch, loudness or human accent importance.
 a=np.empty(len(m),np.float32);a[0]=0
 for i in range(1,len(m),1024):
  v=m[i-1:i+1024].astype(np.float32); a[i:i+len(v)-1]=np.maximum(0,np.diff(v,axis=0)).mean(axis=1)
 return a
def attenuate(m):return np.clip((m.astype(np.float32)+10.)/6.,-3.,4.)
def readrec(r):
 f=(HERE/r['file']).resolve();check(f.is_relative_to((HERE/'private-cache'/r['split']).resolve()),'cache path')
 with np.load(f,allow_pickle=False) as a:
  m=a['mel'];times=a['head_ms'];idx=a['chart_offsets'];keys=a['keys'];ns=int(a['n_samples'])
 x=flux(m); refs={}
 for key in sorted(set(keys)):
  rr=[]
  for i in np.flatnonzero(keys==key):
   re=times[idx[i]:idx[i+1]];rr.append(re)
  refs[int(key)]=list({b.tobytes():b for b in rr}.values())
 labels={}
 for k,rr in refs.items():
  vote=np.zeros(len(m),np.float32)
  for re in rr:
   frames=np.minimum(len(m)-1,(re.astype('int64')+5)//10);vote[np.unique(frames)]+=1/len(rr)
  labels[k]=np.maximum.reduce([vote,np.r_[0.,vote[:-1]]*.35,np.r_[vote[1:],0.]*.35]).astype(np.float16)
 return dict(meta=r,mel=m,refs=refs,labels=labels,n=ns,flux=x,fluxcut=max(.08,float(np.quantile(x,.60))))
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.embed=nn.Embedding(2,4);self.input=nn.Conv1d(84,H,1);self.bl=nn.ModuleList([nn.Sequential(nn.Conv1d(H,H,5,padding=2*d,dilation=d),nn.GroupNorm(6,H),nn.SiLU(),nn.Conv1d(H,H,1)) for d in (1,2,4,8,16)]);self.out=nn.Conv1d(H,1,1)
 def forward(self,x,k):
  x=torch.cat([x,self.embed(k).unsqueeze(2).expand(-1,-1,x.size(-1))],axis=1);h=self.input(x)
  for block in self.bl:h=h+0.4*block(h)
  return self.out(h).squeeze(1)
def noise(seed):
 rng=np.random.default_rng(seed);N=9*24000;out=[]
 for genre in ('silence','white','pink'):
  if genre=='silence': z=np.zeros(N)
  else:
   z=rng.normal(size=N)
   if genre=='pink':
    spec=np.fft.rfft(z);spec/=np.sqrt(np.maximum(1,np.arange(len(spec))));z=np.fft.irfft(spec,n=N)
   z=z/(np.std(z)+1e-8)*.10
  a=np.clip(np.round(z*32768),-32768,32767).astype('<i2');out.append((genre,pcm_logmel(a,prep.DSP)))
 return out
def getbatch(groups,rng,noisebank):
 names=list(groups); bx=[];by=[];bw=[];bk=[]
 for _ in range(B):
  if rng.random()<.10:
   m=noisebank[rng.integers(len(noisebank))][1];p=rng.integers(len(m)-W+1);x=m[p:p+W];y=np.zeros(W,np.float32);wg=np.ones(W,np.float32);k=int(rng.choice([4,6]))
  else:
   g=groups[names[rng.integers(len(names))]];a=g[rng.integers(len(g))];k=int(rng.choice(list(a['refs'])));T=len(a['mel']);p=rng.integers(max(1,T-W+1));x=a['mel'][p:p+W];y=a['labels'][k][p:p+W].astype(np.float32)
   # High-flux but unselected heads are ambiguous, not certain negatives. Same-song version omissions are similarly soft.
   wg=np.where((y<.001)&(a['flux'][p:p+W]>=a['fluxcut']),.12,1.).astype(np.float32)
   if len(y)<W:
    missing=W-len(y);x=np.pad(x,((0,missing),(0,0)),mode='edge');y=np.pad(y,(0,missing));wg=np.pad(wg,(0,missing))
  bx.append(attenuate(x).T);by.append(y);bw.append(wg);bk.append((k-4)//2)
 t=lambda ar,d:torch.as_tensor(np.asarray(ar),dtype=d,device='cuda')
 return t(bx,torch.float32),t(by,torch.float32),t(bw,torch.float32),t(bk,torch.long)
@torch.no_grad()
def infer(net,mel,key):
 # Fixed-width windows both train/test due the normalization layer; evaluate identical context at chunk edges.
 out=np.empty(len(mel),np.float32);net.eval()
 for s in range(0,len(mel),256*16):
  segs=[];inds=[]
  for p in range(s,min(s+256*16,len(mel)),256):
   ix=np.clip(np.arange(p-64,p+320),0,len(mel)-1);segs.append(attenuate(mel[ix]).T);inds.append(p)
  a=torch.as_tensor(np.array(segs),device='cuda');k=torch.full((len(segs),),(key-4)//2,dtype=torch.long,device='cuda')
  arr=torch.sigmoid(net(a,k)).cpu().numpy()
  for i,p in enumerate(inds):
   n=min(256,len(mel)-p);out[p:p+n]=arr[i,64:64+n]
 return out
def gatherpool(recs,net,old=None):
 pool=[]
 for a in recs:
  cached={}
  if old:
   x,_=feature_matrix(a['mel'],10.);xe=feature_context(a['mel'],10.,True)
   for n in old:
    p=score(x,old[n]) if n=='v1' else predict(xe,old[n]);ts,sc=peaks(p,10.);m=ts<a['n']/24.;cached[n]=(ts[m],sc[m])
  for k,rr in a['refs'].items():
   ts,sc=peaks(infer(net,a['mel'],k),10.);m=ts<a['n']/24.
   pool.append((a['meta']['group'],a['meta']['audio'],k,rr,{**cached,'D':(ts[m],sc[m])},a['flux']))
 return pool
def basic(pool,n,th,tol,kselect=None):
 groups=C.defaultdict(lambda:C.defaultdict(list)); allcnt=np.zeros(3,np.int64)
 for g,aid,k,rr,can,x in pool:
  if kselect and k!=kselect:continue
  ts,sc=can[n];p=ts[sc>=th]
  for r in rr:
   c=match_counts(p,r,tol);groups[g][aid].append(prf(c));allcnt+=c
 ag={g:np.mean([np.mean(chart,axis=0) for chart in aud.values()],axis=0) for g,aud in groups.items()}
 def fmt(v):return dict(zip(('precision','recall','f1'),map(float,v)))
 return {'macro_song':fmt(np.mean(list(ag.values()),axis=0)),'micro_chart':fmt(prf(allcnt)),'groups':len(ag),'micro_counts':list(map(int,allcnt)),'per_song_f1':{g:float(q[2]) for g,q in ag.items()}}
def matching(pred,ref,tol):
 # Max cardinality first, min sum absolute residual second, via longest increasing chain of eligible pairs.
 nn=len(ref);bit=[(0,0,-1)]*(nn+1);links=[]
 for i,p in enumerate(pred):
  lo=np.searchsorted(ref,p-tol);hi=np.searchsorted(ref,p+tol,'right');updates=[]
  for j in range(lo,hi):
   q=j;st=(0,0,-1)
   while q:st=max(st,bit[q]);q-=q&-q
   idx=len(links);links.append((st[2],i,j));updates.append((j+1,(st[0]+1,st[1]-abs(int(p)-int(ref[j])),idx)))
  for q,st in updates:
   while q<=nn:bit[q]=max(bit[q],st);q+=q&-q
 last=max(bit)[2];ps=[];rs=[]
 while last>=0:last,i,j=links[last];ps.append(i);rs.append(j)
 return np.asarray(ps[::-1],int),np.asarray(rs[::-1],int)
def diag(pool,name,th):
 details=C.defaultdict(lambda:C.defaultdict(list));residuals=[];ng=0;nh=0
 for g,a,k,rr,can,x in pool:
  ts,sc=can[name];p=ts[sc>=th]
  for r in rr:
   pi,ri=matching(p,r,30); residuals.extend((p[pi]-r[ri]).tolist());pi,ri=matching(p,r,20)
   f=np.clip((r.astype('int64')+5)//10,0,len(x)-1);ac=np.max(np.stack([x[np.clip(f+offset,0,len(x)-1)] for offset in (-1,0,1)]),axis=0);strong=ac>=np.median(ac)
   recall=lambda mask:float(mask[ri].sum()/mask.sum()) if mask.any() else None
   details[g][a].append((recall(strong),recall(~strong)));ng+=len(ri);nh+=len(r)
 def avg(j):
  songs=[]
  for aud in details.values():
   aa=[]
   for ch in aud.values():
    vals=[q[j] for q in ch if q[j] is not None]
    if vals:aa.append(np.mean(vals))
   if aa:songs.append(np.mean(aa))
  return float(np.mean(songs)) if songs else None
 return dict(strong_head_recall20=avg(0),weak_head_recall20=avg(1),median_pred_minus_ref_ms=float(np.median(residuals)) if residuals else None,median_abs_residual_ms=float(np.median(np.abs(residuals))) if residuals else None,matched30=len(residuals),assigned20=ng,refs=nh)
def controls(net,old,threshold):
 result={}
 for seed in (77104,77105,77106):
  cases=noise(seed);none_or_ref={name:np.array([]) for name,m in cases}
  # Deterministic non-musical QA impulses; no source recording used.
  t=np.array([700,1430,2010,2630,3340,4150,4700,5380,6040,6830,7530,8170]);s=np.zeros(216000,'<i2')
  for ms in t:s[ms*24:ms*24+72]=np.round(19000*np.hanning(72)).astype('<i2')
  cases.append(('impulses',pcm_logmel(s,prep.DSP)));none_or_ref['impulses']=t
  for name,m in cases:
   x,_=feature_matrix(m,10.);xe=feature_context(m,10.,True);d={}
   for model in ('C','D4','D6'):
    v=predict(xe,old['C']) if model=='C' else infer(net,m,4 if model=='D4' else 6);ts,sc=peaks(v,10.);p=ts[(sc>=threshold.get(model,threshold['D']))&(ts<9000)];ref=none_or_ref[name]
    if len(ref):
     pi,ri=matching(p,ref,60);d[model]={'count':len(p),'matched60':len(ri),'offset60':float(np.median(p[pi]-ref[ri])) if len(ri) else None}
    else:d[model]=len(p)
   result[f'{seed}/{name}']=d
 return result
def main():
 torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;rng=np.random.default_rng(SEED)
 check(torch.cuda.is_available(),'no CUDA; never silently use another device');rows,c=prep.readsplit();report=json.loads((HERE/'all-report.json').read_text('utf-8'))
 check(report['number_of_selected_groups']==212,'unexpected scope');check(report['selection']=='all','full preprocessing required')
 # No decision is made on the values of the full preprocessing report's validation metrics.
 recs=report['cache']; allowed={(r['split'],r['song_group'],r['audio_sha256']) for r in rows};check(all((r['split'],r['group'],r['audio']) in allowed for r in recs),'out-of-split cache')
 orig=sorted({r['song_group'] for r in rows if r['split']=='train'});cal=set(orig[:math.ceil(len(orig)*.1)])
 # Load training/calibration only before a checkpoint and threshold are frozen.
 fit=C.defaultdict(list);hold=[]
 for r in recs:
  if r['split']!='train':continue
  a=readrec(r)
  if r['group'] in cal:hold.append(a)
  else:fit[r['group']].append(a)
 nb=noise(SEED);net=Net().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.001);start=time.perf_counter();cp=HERE/'onset-D.last.pt'
 note('training_started',device=torch.cuda.get_device_name(0),fit_groups=len(fit),fit_audio=sum(map(len,fit.values())),cal_groups=len(set(r['meta']['group'] for r in hold)),parameters=sum(x.numel() for x in net.parameters()))
 for ep in range(1,E+1):
  losses=[];net.train()
  for _ in range(STEPS):
   x,y,w,k=getbatch(fit,rng,nb);logits=net(x,k)
   loss=((F.softplus(-logits)*y*2.7+F.softplus(logits)*(1-y))*w).mean()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3.); opt.step();losses.append(float(loss.detach()))
  tmp=cp.with_suffix('.tmp');torch.save({'epoch':ep,'state_dict':net.state_dict(),'seed':SEED,'dsp':prep.DSP,'split':prep.SH,'params':sum(x.numel() for x in net.parameters())},tmp);tmp.replace(cp)
  note('epoch',epoch=ep,loss=float(np.mean(losses)),seconds=round(time.perf_counter()-start,2))
  if time.perf_counter()-start>=540 or (HERE/'STOP').exists():break
 if (HERE/'STOP').exists():note('stopped_after_checkpoint');return
 olds={n:json.loads((HERE/'old_inference_only'/('model_'+n+'.json')).read_text()) for n in ('v1','B','C')}
 calpool=gatherpool(hold,net);options=[]
 for th in np.linspace(.20,.8,13):
  m=basic(calpool,'D',float(th),20)['macro_song']; options.append((m['f1'],m['precision'],round(float(th),2)))
 threshold={n:float(m['threshold']) for n,m in olds.items()};threshold['D']=max(options)[2]
 obj(HERE/'threshold-frozen.json',dict(threshold=threshold,calibration_scores=options,cal_groups=sorted(cal),epoch=ep))
 del fit,hold,calpool;import gc;gc.collect(); note('threshold_frozen',threshold=threshold['D'])
 val=[readrec(r) for r in recs if r['split']=='validation'];pool=gatherpool(val,net,olds);scores={};checks={}
 for n,th in threshold.items():
  scores[n]={str(t):{str(k or 'all'):basic(pool,n,th,t,k) for k in (None,4,6) if k is None or any(p[2]==k for p in pool)} for t in (20,30)}
  if n in ('C','D'):checks[n]=diag(pool,n,th)
 noiseout=controls(net,olds,threshold);C20=scores['C']['20']['all']['macro_song'];D20=scores['D']['20']['all']['macro_song'];C30=scores['C']['30']['all']['macro_song'];D30=scores['D']['30']['all']['macro_song']
 total=lambda name:sum(v[name] for k,v in noiseout.items() if 'impulses' not in k)
 gates=dict(f1_20_gain_1pp=D20['f1']>=C20['f1']+.01,f1_30_no_loss=D30['f1']>=C30['f1'],precision_drop_le2pp=D20['precision']>=C20['precision']-.02,weak_recall_drop_le2pp=checks['D']['weak_head_recall20']>=checks['C']['weak_head_recall20']-.02,noise_D4_D6_not_above_C=all(total(n)<=total('C') for n in ('D4','D6')),offset_within_10ms=checks['D']['median_pred_minus_ref_ms'] is not None and abs(checks['D']['median_pred_minus_ref_ms'])<=10)
 # Paired song group resampling, fixed seeds; an uncertainty description, not another gate.
 ci={}
 for t in ('20','30'):
  aa=scores['D'][t]['all']['per_song_f1'];bb=scores['C'][t]['all']['per_song_f1'];dd=np.array([aa[g]-bb[g] for g in sorted(aa)]);rr=np.random.default_rng(27122026);boot=dd[rr.integers(len(dd),size=(2000,len(dd)))].mean(1)
  ci[t]={'diff_mean':float(dd.mean()),'paired_percentile_95':np.quantile(boot,[.025,.975]).tolist(),'wins':int((dd>0).sum()),'groups':len(dd)}
 obj(HERE/'GPU-RESULT.json',dict(epoch=ep,threshold=threshold,score=scores,diagnostics=checks,controls=noiseout,gates=gates,ci=ci,accepted_for_playtest_only=all(gates.values()),default_changed=False,blind_read=False))
 note('complete',C20=C20,D20=D20,C30=C30,D30=D30,gates=gates)
if __name__=='__main__':main()
