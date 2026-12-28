"""Local residual only, never reconstructs songs or opens protected splits. Run from any cwd."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import collections as C,hashlib,json,math,sys,time
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'27-Onset-GPU-Prep-20261228'
sys.path.insert(0,str(PREV))
import gpu_onset as base,prep
import numpy as np,torch
from scipy.ndimage import uniform_filter1d as uf, maximum_filter1d,minimum_filter1d
from scipy.special import expit,logit
from torch import nn
from torch.nn import functional as F
from research_v2 import feature_context,predict
from selector import peaks
SEED=122829
Cmodel=json.loads((PREV/'old_inference_only'/'model_C.json').read_text());Csum=prep.sha((PREV/'old_inference_only'/'model_C.json').read_bytes())
def norm(a,n):
 return uf(a.astype('f'),n,axis=0,mode='nearest')
def note(stage,**kw):
 v=json.dumps(dict(stage=stage,**kw));print(v,flush=True)
 with (HERE/'progress.jsonl').open('a') as f:f.write(v+'\n')
def features(m):
 m=np.clip(m.astype(np.float32),-25,18);p=predict(feature_context(m,10.,True),Cmodel);ts,sc=peaks(p,10.);sel=sc>=.03;ts=ts[sel];sc=sc[sel];ii=np.asarray(ts//10,int)
 b=m.reshape(len(m),8,10).mean(2);diff=b-np.r_[b[:1],b[:-1]];flux=np.maximum(0,np.diff(m,axis=0,prepend=m[:1])).mean(axis=1)
 floor=norm(b,101);bn=np.clip((b-floor)/3,-3,3);std=np.sqrt(np.maximum(.001,norm(b*b,101)-floor**2));fmean=norm(flux,101)
 fpeak=maximum_filter1d(flux,7,mode='nearest'); span=maximum_filter1d(b.mean(1),101,mode='nearest')-minimum_filter1d(b.mean(1),101,mode='nearest')
 logsc=logit(np.clip(sc,1e-5,1-1e-5)).astype('f')
 z=np.column_stack([logsc/3,sc,norm(p,51)[ii],norm(p,151)[ii],np.std(b[ii],axis=1)/5,b[ii].mean(1)/10,span[ii]/8,flux[ii],fpeak[ii],fmean[ii],(fpeak/(fmean+.1))[ii]/3,np.mean(std[ii],axis=1),np.max(std[ii],axis=1),bn[ii],diff[ii],std[ii]]).astype(np.float32)
 return ts,logsc,np.clip(z,-6,6),flux
def votes(t,rr,flux):
 if not len(t):return np.zeros(0,'f'),np.zeros(0,'f')
 score=np.zeros(len(t),'f');weak=np.zeros(len(t),'f')
 for r in rr:
  # Assign each annotated head to only its nearest permissible C proposal (deterministic ties); no many-to-many labels.
  j=np.searchsorted(t,r);lo=np.clip(j-1,0,len(t)-1);hi=np.clip(j,0,len(t)-1);idx=np.where(abs(r-t[lo])<=abs(r-t[hi]),lo,hi);ok=abs(t[idx]-r)<=20
  f=np.clip((r.astype('int64')+5)//10,0,len(flux)-1);power=np.max(np.stack([flux[np.clip(f+x,0,len(flux)-1)] for x in (-1,0,1)]),axis=0)
  w=power<np.median(power);score[np.unique(idx[ok])]+=1/len(rr);weak[np.unique(idx[ok&w])]+=1/len(rr)
 return np.clip(score,0,1),np.clip(weak,0,1)
def inputscore(a,key):
 ts,base_log,x,flux=features(a['mel']);sel=ts<a['n']/24
 return ts[sel],base_log[sel],x[sel],flux
def prepdata(recs,kind):
 out=[]
 for a in recs:
  k=next(iter(a['refs']));ts,l,x,flux=inputscore(a,k)
  if not len(ts):continue
  for k,rr in a['refs'].items():
   y,w=votes(ts,rr,flux);idx=np.clip((ts/10).astype(int),0,len(flux)-1);credible=maximum_filter1d(flux,5)[idx]>np.quantile(flux,.65)
   # Only relative preference that a chart selected an audible candidate, not semantic audio/no-audio ground truth.
   ww=np.where(y>0,1.+.5*w/np.maximum(y,.001),np.where(credible,.50,.90)).astype('f')
   data=dict(group=a['meta']['group'],aid=a['meta']['audio'],keys=k,x=x,l=l,t=ts,y=y,w=ww,refs=rr,flux=flux)
   out.append(data)
 return out
class Net(nn.Module):
 def __init__(self,n):super().__init__();self.a=nn.Linear(n+1,24);self.b=nn.Linear(24,1);nn.init.zeros_(self.b.weight);nn.init.zeros_(self.b.bias)
 def forward(self,x,k,l):
  h=torch.cat([x,k[...,None]],dim=-1); u=2.5*torch.tanh(self.b(F.silu(self.a(h))).squeeze(-1));return l+u,u
def synth():
 # Unpitched diagnostics only: short windowed independent noise impulses, silence and steady random backgrounds.
 rr=np.random.default_rng(500029);out=[];sr=24000;N=9*sr
 for j in range(30):
  raw=rr.normal(0,1,N)
  if j%3==1:
   s=np.fft.rfft(raw);s/=np.sqrt(np.maximum(1,np.arange(len(s))));raw=np.fft.irfft(s,n=N);raw/=np.maximum(.001,np.std(raw))
  if j%3==2:raw=norm(raw,rr.choice([5,9,15]));raw/=max(.001,np.std(raw))
  tag=j%2==1;raw*=rr.uniform(.001,.035) if tag else rr.uniform(.02,.12);off=[]
  if tag:
   anchors=np.arange(500,8500,530)+rr.integers(-100,100,16)
   for ms in anchors:
    ln=int(rr.integers(35,500));v=rr.normal(0,1,ln);v=norm(v,int(rr.choice([1,3,7])));v=v/(np.max(abs(v))+1e-8)
    v*=np.hanning(ln)*rr.uniform(.18,.76);raw[ms*24:ms*24+ln]+=v;off.append(ms)
  m=base.pcm_logmel(np.round(np.clip(raw,-.98,.98)*32767).astype('<i2'),prep.DSP);ts,l,x,fl=features(m);y=np.zeros(len(ts),'f')
  if len(ts):
   for s in off:
    i=np.argmin(abs(ts-s))
    if abs(ts[i]-s)<=45:y[i]=1
   out.append({'x':x,'l':l,'y':y,'w':np.ones(len(y),'f'),'keys':int(rr.choice([4,6]))})
 return out
def fit(data,net):
 rng=np.random.default_rng(SEED);groups=C.defaultdict(list)
 for a in data:groups[a['group']].append(a)
 names=list(groups);sy=synth();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
 start=time.perf_counter();note('gpu_fit_started',groups=len(names),cuda=torch.cuda.get_device_name(0),parameters=sum(p.numel() for p in net.parameters()))
 for ep in range(1,7):
  losses=[]
  for step in range(64):
   xx=[];yy=[];ww=[];kk=[];ll=[]
   for h in range(32):
    if h<4:a=sy[rng.integers(len(sy))]
    else:
     al=groups[names[rng.integers(len(names))]];a=al[rng.integers(len(al))]
    ix=rng.integers(len(a['y']),size=48)
    xx.append(a['x'][ix]);yy.append(a['y'][ix]);ww.append(a['w'][ix]);ll.append(a['l'][ix]);kk.append(np.full(len(ix),(a['keys']-5),'f'))
   tensor=lambda q:torch.as_tensor(np.concatenate(q),device='cuda',dtype=torch.float32)
   x,y,w,k,l=map(tensor,(xx,yy,ww,kk,ll));log,u=net(x,k,l);loss=(((F.softplus(-log)*y+F.softplus(log)*(1-y))*w).mean()+.06*u.square().mean())
   opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
  tmp=HERE/'onset-E.last.tmp';torch.save({'state':net.state_dict(),'input_width':data[0]['x'].shape[-1],'C_sha256':Csum,'epoch':ep,'seed':SEED,'gate':2.5},tmp);tmp.replace(HERE/'onset-E.last.pt')
  note('epoch',epoch=ep,mean_loss=float(np.mean(losses)),seconds=round(time.perf_counter()-start,2))
  if time.perf_counter()-start>=300 or (HERE/'STOP').exists():break
 return ep
@torch.no_grad()
def scores(net,x,key,l):
 if not len(x):return np.array([],dtype=float)
 return torch.sigmoid(net(torch.as_tensor(x,device='cuda'),torch.full((len(x),),key-5,device='cuda',dtype=torch.float32),torch.as_tensor(l,device='cuda'))[0]).cpu().numpy()
def pool(data,net):
 return [(a['group'],a['aid'],a['keys'],a['refs'],{'C':(a['t'],expit(a['l'])),'E':(a['t'],scores(net,a['x'],a['keys'],a['l']))},a['flux']) for a in data]
def weakonly(pp,which,th):
 # Use the identical max-cardinality/min-absolute-error assignment for ties in projected windows.
 groups=C.defaultdict(lambda:C.defaultdict(list))
 for g,aid,k,rs,ca,x in pp:
  t,sc=ca[which];p=t[sc>=th]
  for r in rs:
   _,ri=base.matching(p,r,20);f=np.clip((r.astype('int64')+5)//10,0,len(x)-1);aa=np.max(np.stack([x[np.clip(f+d,0,len(x)-1)] for d in (-1,0,1)]),axis=0);w=aa<np.median(aa)
   if w.any():groups[g][aid].append(float(w[ri].sum()/w.sum()))
 return float(np.mean([np.mean([np.mean(q) for q in a.values()]) for a in groups.values()]))
def eval_controls(net,th):
 d={}
 for seed in (77104,77105,77106):
  cases=base.noise(seed);t=np.array([700,1430,2010,2630,3340,4150,4700,5380,6040,6830,7530,8170]);s=np.zeros(216000,'<i2')
  for ms in t:s[ms*24:ms*24+72]=np.round(19000*np.hanning(72)).astype('<i2')
  cases.append(('impulses',base.pcm_logmel(s,prep.DSP)))
  for name,m in cases:
   ts,l,x,fl=features(m);row={}
   for k in (4,6):
    prob=scores(net,x,k,l);p=ts[(prob>=th)&(ts<9000)]
    if name=='impulses':
     pi,ri=base.matching(p,t,60);row[str(k)]={'count':len(p),'matched60':len(ri),'median_offset60':float(np.median(p[pi]-t[ri])) if len(ri) else None}
    else:row[str(k)]=len(p)
   d[f'{seed}/{name}']=row
 return d
def main():
 rng=np.random.default_rng(SEED);torch.manual_seed(SEED);torch.set_num_threads(1);prep.check(torch.cuda.is_available(),'requires local CUDA');rows,_=prep.readsplit()
 prev=json.loads((PREV/'all-report.json').read_text());frozen=json.loads((PREV/'threshold-frozen.json').read_text());cal=set(frozen['cal_groups']);recs=prev['cache']
 checkgroups=lambda l:len({a['group'] for a in l});trr=[r for r in recs if r['split']=='train' and r['group'] not in cal];car=[r for r in recs if r['split']=='train' and r['group'] in cal]
 prep.check(checkgroups(trr)==110 and checkgroups(car)==12 and len(set(r['group'] for r in recs if r['split']=='validation'))==18,'split drift')
 note('preparing_train_only',fit_groups=110,cal_groups=12,old_C_sha=Csum)
 ds=[]
 for j,r in enumerate(trr):
  ds.extend(prepdata([base.readrec(r)],'fit'))
  if (j+1)%24==0:note('proposals_ready',train_audios=j+1)
 net=Net(ds[0]['x'].shape[1]).cuda();ep=fit(ds,net);del ds
 if (HERE/'STOP').exists():note('stopped_after_checkpoint');return
 calibr=[]
 for r in car:calibr.extend(prepdata([base.readrec(r)],'cal'))
 pp=pool(calibr,net);cc=base.basic(pp,'C',.45,20)['macro_song'];wr=weakonly(pp,'C',.45);opts=[]
 for th in (.30,.35,.40,.45,.50,.55,.60):
  calp=base.basic(pp,'E',th,20)['macro_song'];weak=weakonly(pp,'E',th)
  gap=max(0.,cc['precision']-.02-calp['precision'],wr-.02-weak)
  opts.append((gap,calp['f1'],th,weak,calp['precision']))
 chosen=max(opts,key=lambda o:(-o[0],o[1],-abs(o[2]-.45)))[2]
 prep.obj(HERE/'threshold-frozen.json',dict(epoch=ep,threshold=chosen,C_weak=wr,C_precision=cc['precision'],candidates=opts));note('threshold_frozen',E=chosen)
 val=[]
 for r in recs:
  if r['split']=='validation':val.extend(prepdata([base.readrec(r)],'final_val'))
 vp=pool(val,net);sc={str(t):{str(k or 'all'):base.basic(vp,'E',chosen,t,k) for k in (None,4,6)} for t in (20,30)};dg=base.diag(vp,'E',chosen);ct=eval_controls(net,chosen)
 # D's comparison was already discussed, but read it only after freezing E. Its scores are descriptive and frozen.
 old=json.loads((PREV/'GPU-RESULT.json').read_text());c20=old['score']['C']['20']['all']['macro_song'];c30=old['score']['C']['30']['all']['macro_song'];e20=sc['20']['all']['macro_song'];e30=sc['30']['all']['macro_song']
 Cnoise=sum(v['C'] for k,v in old['controls'].items() if 'impulses' not in k);enoise={str(k):sum(q[str(k)] for n,q in ct.items() if 'impulses' not in n) for k in (4,6)}
 G={'f1_gain_ge_1pp':e20['f1']>=c20['f1']+.01,'f1_30_noninferior':e30['f1']>=c30['f1'],'weak_and_precision_floor':dg['weak_head_recall20']>=old['diagnostics']['C']['weak_head_recall20']-.02 and e20['precision']>=c20['precision']-.02,'noise_below_C':all(x<Cnoise for x in enoise.values()),'pulse_pos':all(ct['77104/impulses'][str(k)]['matched60']>=10 for k in (4,6)),'median_offset':dg['median_pred_minus_ref_ms'] is not None and abs(dg['median_pred_minus_ref_ms'])<=10}
 ci={}
 for t in ('20','30'):
  ee=sc[t]['all']['per_song_f1'];cc=old['score']['C'][t]['all']['per_song_f1'];prep.check(set(ee)==set(cc),'different scoring groups');dif=np.array([ee[g]-cc[g] for g in sorted(ee)]);rr=np.random.default_rng(27122026);q=rr.choice(dif,size=(2000,len(dif)),replace=True).mean(1)
  ci[t]=dict(mean=float(dif.mean()),quantile95=np.quantile(q,[.025,.975]).tolist(),wins=int((dif>0).sum()),groups=len(dif))
 prep.obj(HERE/'E-RESULT.json',dict(score=sc,diagnostics=dg,controls=ct,threshold=chosen,epoch=ep,gates=G,ci_vs_C=ci,fit=110,cal=12,val=18,model_C_sha256=Csum,validation_previously_seen=True,blind=False,default_changed=False))
 note('done',C20=c20,E20=e20,C30=c30,E30=e30,Eweak=dg['weak_head_recall20'],noise=enoise,pulses=ct['77104/impulses'],gates=G)
if __name__=='__main__':main()
