"""Digital-only response explanation. No melodies, scores, or actual music."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='2'
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
SR=24000;N=SR*3
POS=('broad','weak','reentry','resonant','spectral_change','mixed','fast_distinct','fast_identical','echo_single','echo_shaped','echo_pair')
NEG=('silence','stationary','am','slow_ramp','decay','sustain')
UNKNOWN=('noise_step',)
FAMS=POS+NEG+UNKNOWN
CFG=dict(seed_dev=2341770,seed_final=2342770,dev_per=40,final_per=64,hop=2,front_window_ms=20,front_novelty_ratio=2.4,front_sustained_ratio=3.0,spectral_min_bands=2,anchor_merge_ms=24,max_gap_ms=28,echo_min_delay_ms=14,echo_max_delay_ms=180,echo_search_ms=6,response_corr=.78,response_gain_max=1.2,response_gain_min=.06,min_precision=.85,min_recall=.45,min_weak=.15,min_pair=.25,min_reentry=.50,max_controls=.02,min_echo_precision=.80,min_echo_recall=.35,min_echo_improvement=.08,max_clear_loss=.05)
def need(v,s):
 if not v:raise ValueError(s)
def schedule(s):
 return [dict(family=f,seed=CFG['seed_'+s]+10000*j+i)for j,f in enumerate(FAMS)for i in range(CFG[s+'_per'])]
def digital(f,seed):
 r=np.random.default_rng(seed);t=np.arange(N)/SR
 amp=10**(-r.uniform(35,58)/20);w=r.standard_normal(N);w=np.convolve(w,[.15,.7,.15],'same');w/=max(1e-8,w.std())
 hz=r.uniform(170,710);tone=np.sin(2*np.pi*hz*t+r.uniform(0,2*np.pi))
 x=amp*(.35*w+.4*tone);ev=[];echo=[];tm=int(r.integers(1000,1600));waves=[]
 def inject(a,level,shape='broad',same=None):
  if same is None:
   if shape=='broad':
    L=int(r.integers(100,500));v=r.standard_normal(L)*np.hanning(L)
   else:
    L=int(.65*SR);q=np.arange(L)/SR;fr=r.uniform(160,1600);v=(np.sin(2*np.pi*fr*q)+.3*np.sin(2*np.pi*2*fr*q))*np.minimum(1,q/r.uniform(.002,.009))*np.exp(-q/r.uniform(.08,.28))
   v=v/max(1e-8,np.max(abs(v)))*level
  else:v=same.copy()
  i=a*24;end=min(N,i+len(v));x[i:end]+=v[:end-i];ev.append(a);waves.append((a,v));return v
 if f=='broad':inject(tm,amp*r.uniform(6,24))
 elif f=='weak':inject(tm,amp*r.uniform(1,3.2))
 elif f=='reentry':
  x[int(.6*SR):int(1.30*SR)]*=.015;tm=int(r.integers(1320,1740));inject(tm,amp*r.uniform(1.2,6))
 elif f=='resonant':inject(tm,amp*r.uniform(4,17),'tone')
 elif f=='spectral_change':
  i=tm*24;q=np.arange(N-i)/SR;g=np.minimum(1,q/.007);x[i:]+=amp*2.3*g*np.sin(2*np.pi*hz*1.67*q);ev.append(tm)
 elif f=='mixed':
  x+=amp*2.5*np.sin(2*np.pi*r.uniform(70,150)*t);inject(tm,amp*r.uniform(1.2,9))
 elif f in ('fast_distinct','fast_identical','echo_pair'):
  v=inject(tm,amp*r.uniform(6,18));delta=int(r.integers(38,81));inject(tm+delta,amp*r.uniform(2,7),same=v if f=='fast_identical' else None)
 elif f in ('echo_single','echo_shaped'):inject(tm,amp*r.uniform(6,24),'tone' if r.random()<.35 else 'broad')
 elif f=='silence':x[:]=0
 elif f=='stationary':x=amp*w
 elif f=='am':x*=.40+.60*(1+np.sin(2*np.pi*r.uniform(1.2,6.2)*t))/2
 elif f=='slow_ramp':x=amp*.2*w+amp*tone*(.15+6*np.clip((t-tm/1000)/r.uniform(.18,.45),0,1))
 elif f=='decay':x=amp*4*tone*np.exp(-np.maximum(0,t-tm/1000)/r.uniform(.15,.35))
 elif f=='sustain':x=amp*(tone+.3*np.sin(2*np.pi*hz*2*t))
 elif f=='noise_step':x+=amp*5*w*(t>=tm/1000)
 else:raise ValueError(f)
 if f.startswith('echo_'):
  for a,v in waves:
   for d in (int(r.integers(18,60)),int(r.integers(65,151))):
    g=r.uniform(.18,.8)*(1 if r.random()>.25 else -1);z=v.copy()
    if f!='echo_single':
     z=np.convolve(z,[.15,.5,.35],'same')
     if r.random()<.5:z=np.convolve(z,[.15,.7,.15],'same')
    z*=g;i=(a+d)*24;end=min(N,i+len(z));x[i:end]+=z[:end-i];echo.append(a+d)
 gain=10**(r.uniform(-7,7)/20);pcm=np.rint(np.clip(x*gain,-.98,.98)*32768).astype('<i2')
 cand=[450,720,tm-180,tm+220,2300]
 for a in ev+echo:cand.extend([a+int(r.choice([-12,-7,0,7,12])),a+int(r.choice([-33,33]))])
 if not ev:cand.extend([tm-18,tm,tm+18,tm+95])
 c=np.array(sorted(set(c for c in cand if 250<=c<=2600)),np.int64)
 return pcm,c,np.asarray(sorted(ev),np.int64),np.asarray(sorted(echo),np.int64)
def front(pcm):
 x=pcm.astype(float)/32768;N=len(x);hop=48;ix=np.arange(0,N,hop);F=len(ix);a=np.diff(x,prepend=x[0]);tiny=1e-12
 def mean2(w,start,stop):
  c=np.r_[0.,np.cumsum(w*w)];i=np.clip(ix+start,0,N);j=np.clip(ix+stop,0,N);return (c[j]-c[i])/np.maximum(1,j-i)
 # Independent broadband onset cues: short future/pre-history innovation,
 # immediate causal difference, and simultaneous multi-band change.
 e=mean2(a,0,192);e0=mean2(a,-192,0);back=median_filter(e,size=25,mode='nearest')[np.clip(np.arange(F)-17,0,F-1)]
 novelty=(e+tiny)/(e0+tiny);sust=(e+tiny)/(back+tiny)
 W=288;idx=ix[:,None]+np.arange(W)[None,:];v=np.where(idx<N,x[np.clip(idx,0,N-1)],0);v*=np.hanning(W+1)[:-1];q=abs(np.fft.rfft(v,axis=1))**2;hz=np.fft.rfftfreq(W,1/SR)
 b=np.stack([q[:,(hz>=lo)&(hz<hi)].sum(1)for lo,hi in ((0,400),(400,1000),(1000,2500),(2500,5500),(5500,12001))],1);pre=median_filter(b,size=(25,1),mode='nearest')[np.clip(np.arange(F)-17,0,F-1)]
 band=np.sum(b>2.5*(pre+tiny),axis=1)
 score=np.log(np.maximum(novelty,1.))*np.sqrt(np.log(np.maximum(sust,1.)))*np.sqrt(band/5)
 support=(novelty>=CFG['front_novelty_ratio'])&(sust>=CFG['front_sustained_ratio'])&(band>=CFG['spectral_min_bands'])
 score[~support]=0;score[:35]=0;score[-20:]=0
 pk=find_peaks(score,height=.85,prominence=.35,distance=4)[0]
 out=[]
 for j in pk:
  # Adjacent peaks only merge inside a contiguous response; evidence gap
  # allows genuinely distinct fast attack fronts.
  if out and (j-out[-1])*2<=CFG['anchor_merge_ms'] and np.min(score[out[-1]:j+1])>.15:
   if score[j]>score[out[-1]]:out[-1]=int(j)
  else:out.append(int(j))
 return np.asarray(out,dtype=np.int64)*2,score
def corr_response(pcm,early,late):
 """Coherence of same delayed waveform = ambiguity, not proven echo.
 Compare two physically distinct low/high-passed views and gain; no labels."""
 x=pcm.astype(float)/32768
 best=0.;bg=0.;view=0.
 for q in range(-CFG['echo_search_ms'],CFG['echo_search_ms']+1,2):
  e=(early+q-5)*24;l=(late-5)*24;L=24*25
  if e<0 or l<0 or e+L>len(x) or l+L>len(x):continue
  u=x[e:e+L];v=x[l:l+L];u=u-u.mean();v=v-v.mean();du=np.diff(u);dv=np.diff(v)
  def cr(a,b):return float(abs(a@b)/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))
  c0=cr(u,v);c1=cr(du,dv)
  # Two views of the same data are correlated, not independent sources.
  c=max(0.,min(c0,c1));g=float(np.linalg.norm(v)/max(1e-9,np.linalg.norm(u)))
  if CFG['response_gain_min']<=g<=CFG['response_gain_max'] and c>best:best=c;bg=g;view=max(c0,c1)
 return best,bg,view
def select(pcm,cand):
 a,score=front(pcm);t=np.asarray(cand,np.int64);base=np.zeros(len(t),bool);opaque=np.zeros(len(t),bool)
 if not len(t)or not len(a):return base,base.copy(),opaque
 d=abs(a[:,None]-t[None,:]);valid=d<=CFG['max_gap_ms'];pen=10000
 cost=np.full((len(a),len(t)+len(a)),float(pen));cost[:,:len(t)]=np.where(valid,d+np.arange(len(t))[None,:]*1e-9,pen*2)
 ia,ic=linear_sum_assignment(cost);hist=[]
 for i,j in zip(ia,ic):
  if j>=len(t)or not valid[i,j]:continue
  at=int(a[i]);base[j]=True
  for old in hist:
   delay=at-old
   if CFG['echo_min_delay_ms']<=delay<=CFG['echo_max_delay_ms']:
    cr,g,v=corr_response(pcm,old,at)
    if cr>=CFG['response_corr']:opaque[j]=True;break
  hist.append(at) # coherent events remain causal explanatory history
 return base,base&~opaque,opaque
def matching(t,a,tol=20):
 i=j=0;out=[]
 while i<len(t) and j<len(a):
  if t[i]<a[j]-tol:i+=1
  elif a[j]<t[i]-tol:j+=1
  else:out.append((i,j));i+=1;j+=1
 return out
def metrics(records,arm):
 out={f:dict(clips=0,known=0,selected=0,hits=0,candidates=0,ambiguous=0,pairs=0,complete=0,echo_candidates=0,echo_only_supported=0)for f in FAMS}
 for r in records:
  f=r['family'];t=r['candidate'];a=r['events'];e=r['echoes'];m=r[arm];u=r['ambiguous'];d=out[f]
  d['clips']+=1;d['known']+=len(a);d['selected']+=int(m.sum());d['candidates']+=len(t);d['ambiguous']+=int(u.sum());z=matching(t[m],a);d['hits']+=len(z)
  if len(a)==2:
   d['pairs']+=1
   if len(z)==2:d['complete']+=int(abs((t[m][z[1][0]]-t[m][z[0][0]])-(a[1]-a[0]))<=20)
  if len(e):
   ee=(np.min(abs(t[:,None]-e[None,:]),axis=1)<=20)&(np.min(abs(t[:,None]-a[None,:]),axis=1)>20)
   d['echo_candidates']+=int(ee.sum());d['echo_only_supported']+=int((m&ee).sum())
 for f,d in out.items():
  d['recall']=d['hits']/d['known']if d['known']else None;d['precision']=d['hits']/d['selected']if d['selected']and f in POS else None;d['pair_complete']=d['complete']/d['pairs']if d['pairs']else None;d['positive_rate']=d['selected']/d['candidates'];d['ambiguous_rate']=d['ambiguous']/d['candidates']
 def summ(fs):
  h=sum(out[f]['hits']for f in fs);n=sum(out[f]['known']for f in fs);p=sum(out[f]['selected']for f in fs);return h,n,p
 h,n,p=summ(POS);p+=sum(out[f]['selected']for f in NEG);eh,en,ep=summ(tuple(f for f in POS if f.startswith('echo_')));ch,cn,cp=summ(tuple(f for f in POS if not f.startswith('echo_')and f!='fast_identical'))
 return dict(families=out,hits=h,known=n,selected_non_ambiguous=p,precision=h/p if p else 0.,recall=h/n,clear_recall=ch/cn,weak_recall=out['weak']['recall'],pair_complete=out['fast_distinct']['pair_complete'],identical_pair_complete=out['fast_identical']['pair_complete'],reentry_recall=out['reentry']['recall'],max_control_fp=max(out[f]['positive_rate']for f in NEG),echo_precision=eh/ep if ep else 0.,echo_recall=eh/en)
def gates(A,B):
 c=CFG
 return dict(precision=B['precision']>=c['min_precision'],recall=B['recall']>=c['min_recall'],weak=B['weak_recall']>=c['min_weak'],pair=B['pair_complete']>=c['min_pair'],reentry=B['reentry_recall']>=c['min_reentry'],negative_controls=B['max_control_fp']<=c['max_controls'],echo_precision=B['echo_precision']>=c['min_echo_precision'],echo_recall=B['echo_recall']>=c['min_echo_recall'],echo_improvement=B['echo_precision']>=A['echo_precision']+c['min_echo_improvement'] or (A['echo_precision']>=.9 and B['echo_precision']>=A['echo_precision']),clear_noninferior=B['clear_recall']>=A['clear_recall']-c['max_clear_loss'])
