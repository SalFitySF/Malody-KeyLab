"""Pure feature-only beat-window sampling/path hypotheses. Static synthetic API.
No author reference argument, no actual/cache/source file entry or chart output."""
import hashlib,json,math
from fractions import Fraction as F
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.stats import rankdata
C=np.float32(.45);STRONG=np.float32(.85)
MAX_WINDOWS=20000;MAX_CAND_PER_WINDOW=240
@dataclass(frozen=True)
class W:
 lo:F;hi:F;anchor:F;beat:F;complete:bool
def need(x,m):
 if not x:raise ValueError(m)
def fr(q):
 need(type(q) in (list,tuple)and len(q)==2 and all(type(x)is int for x in q)and q[1]>0,'strict rational pair');return F(*q)
def native_windows(red,samples):
 """Native phase reset at each redline. Fixed four-beat analysis windows,
 segment partial clipped; no invented window before first positive redline."""
 need(type(samples)is int and 16*24000<=samples<=900*24000,'sample clock')
 dur=F(samples,24);r=[(fr(x['t_ms']),fr(x['beat_ms']))for x in red]
 need(r and all(a<b for (a,p),(b,q)in zip(r,r[1:]))and all(p>0 for a,p in r),'ordered native redline')
 ws=[]
 for j,(a,p)in enumerate(r):
  lo=max(F(0),a);hi=min(dur,r[j+1][0]if j+1<len(r)else dur)
  if lo>=hi:continue
  span=p*4;k=(lo-a)//span
  while lo<hi:
   nxt=min(hi,a+(k+1)*span);need(nxt>lo,'positive window')
   ws.append(W(lo,nxt,a,p,(nxt-lo)==span and (lo-a)%span==0));need(len(ws)<=MAX_WINDOWS,'window resource')
   lo=nxt;k+=1
 need(ws and ws[-1].hi==dur and all(a.hi==b.lo for a,b in zip(ws,ws[1:])),'valid full known suffix partition')
 return ws,F(max(F(0),r[0][0]))
def key(mother,red,samples):
 # Same clock same mother exact regardless of version, no score or author.
 z=json.dumps([mother,red,samples],sort_keys=True,separators=(',',':')).encode();return hashlib.sha256(z).hexdigest()
def blocks(ws,identity):
 n=len(ws);need(n>0,'nonempty windows')
 if n<12:
  # All short suffix windows once; partition into <=4 consecutive windows.
  return [tuple(range(a,min(a+4,n)))for a in range(0,n,4)]
 b=[0,n//3,2*n//3,n];out=[]
 for i in (0,1):
  a,z=b[i:i+2];need(z-a>=4,'stratum support')
  u=int(hashlib.sha256((identity+'|stratum|'+str(i)).encode()).hexdigest(),16);k=a+u%(z-a-3);out.append(tuple(range(k,k+4)))
 out.append(tuple(range(n-4,n)))
 need(len(set().union(*map(set,out)))==sum(map(len,out)),'no sampled overlap')
 return out
def validate(a,samples):
 need(set(a)=={'mel','C','times_ms','candidate_scores','candidate_groups'},'only five existing pure fields')
 t=a['times_ms'];c=a['candidate_scores'];C0=a['C'];g=a['candidate_groups'];mel=a['mel']
 need(t.dtype==np.int64 and t.ndim==1 and (len(t)==0 or np.all(np.diff(t)>=30))and np.all(t%10==0)and np.all(t>=0)and np.all(t<math.ceil(samples/24)),'original candidate clock')
 need(c.dtype==C0.dtype==g.dtype==np.float32 and c.shape==t.shape and g.shape==(len(t),4)and C0.shape==(len(mel),) and mel.dtype==np.float16 and mel.ndim==2 and mel.shape[1]==80 and abs(len(mel)-math.ceil(samples/240))<=1,'original pure dimensions')
 need(np.all(t//10<len(C0))and np.array_equal(c,C0[t//10])and np.isfinite(c).all()and np.isfinite(C0).all()and np.isfinite(mel).all()and np.isfinite(g).all()and np.all((C0>=0)&(C0<=1)),'exact C score and finite pure cues')
 return t,c,g,mel
def membership(t,ws):
 # exact fractions converted only for search via integer comparison using ceil,
 # preserving strict half-open membership for integer-ms candidate clock.
 return [np.arange(np.searchsorted(t,math.ceil(w.lo)),np.searchsorted(t,math.ceil(w.hi)),dtype=int)for w in ws]
def ranked(x):
 x=np.asarray(x,float)
 return (rankdata(x,method='average')-.5)/max(1,len(x))
def top(ids,score,k):
 ix=sorted(range(len(ids)),key=lambda j:(-score[j],int(ids[j])))[:k];return tuple(sorted(int(ids[j])for j in ix))
def candidate_counts(K,N):
 if N==0:return (0,)
 return tuple(sorted({min(N,max(0,int(q)))for q in (0,1,math.ceil(K/2),K-2,K,K+2,math.ceil(1.5*K),2*K)}))
def stable_paths(ids,t,score,beat,counts):
 """Best path per prescribed count and candidate period from native beat.
 Positive timing/spacing bonus only; no insertion at unobserved grid cells.
 Existing fixed clocks, long rest allowed with zero transition bonus."""
 if len(ids)<2:return []
 times=t[ids].astype(float);N=len(ids);dt=times[None,:]-times[:,None];out=[]
 for div in (2,3,4,6,8):
  period=float(beat/div)
  if not 30<=period<=120:continue
  err=np.minimum(abs(dt-period),abs(dt-2*period))/period
  bonus=.18*np.maximum(0.,1-err/.25)*((dt>=30)&(dt<=120))
  A=np.where(dt>0,bonus,-np.inf);d=score.astype(float);back=[]
  for k in range(1,max(counts)+1):
   if k in counts:
    end=int(np.argmax(d))
    if np.isfinite(d[end]):
     seq=[end]
     for z in back[::-1]:seq.append(int(z[seq[-1]]))
     out.append(tuple(int(ids[j])for j in reversed(seq)))
   if k==max(counts):break
   v=d[:,None]+A;best=np.argmax(v,axis=0);d=v[best,np.arange(N)]+score;back.append(best)
 return out
def signature(mel,w):
 # 32 equal subdivisions over original complete analysis window; 8 bands.
 # These are mixture texture proxies, not source/instrument labels.
 pos=[min(len(mel)-1,max(0,int((w.lo+(w.hi-w.lo)*F(2*i+1,64))//10)))for i in range(32)]
 x=mel[pos].astype(float).reshape(32,8,10).mean(2);x-=x.mean(0,keepdims=True);x=x.ravel();n=np.linalg.norm(x)
 return x/n if n>1e-9 else None
def transfer(t,src,other,wa,wb):
 """Ordered maximum-cardinality matching normalized phase between C source
 and existing target candidates, tolerance 1/50 of full 4 beats."""
 x=[F(int(t[i])-wb.lo,wb.hi-wb.lo)for i in src];y=[F(int(t[i])-wa.lo,wa.hi-wa.lo)for i in other]
 # two-pointer max cardinality; exact tolerance. Stable first compatible,
 # no nearest-distance claim, no extrapolation.
 out=[];i=j=0
 while i<len(x)and j<len(y):
  if x[i]<y[j]-F(1,50):i+=1
  elif y[j]<x[i]-F(1,50):j+=1
  else:out.append(int(other[j]));i+=1;j+=1
 return tuple(out)
def plan(a,red,samples,mother):
 t,c,g,mel=validate(a,samples);ws,prefix=native_windows(red,samples);win=membership(t,ws);b=blocks(ws,key(mother,red,samples));base=np.flatnonzero(c>=C)
 # Materialize signatures only for complete windows; repeat nearest nonadjacent
 # reference windows selected audio-only. Candidate masks remain unchanged.
 sig=[signature(mel,w)if w.complete else None for w in ws];lib={}
 for bi in b:
  blocklo=ws[bi[0]].lo;blockhi=ws[bi[-1]].hi
  for j in bi:
   ids=win[j];need(len(ids)<=MAX_CAND_PER_WINDOW,'window candidate resource; no resampling')
   cb=tuple(int(i)for i in ids if c[i]>=C);K=len(cb);cnt=candidate_counts(K,len(ids));paths={cb,()}
   if len(ids):
    q=c[ids].astype(float);positive=ranked(g[ids,3]);change=ranked(g[ids,2])
    u=.70*q+.30*positive;v=.50*q+.50*change
    for k in cnt:
     paths.add(top(ids,u,k));paths.add(top(ids,v,k))
    paths.update(stable_paths(ids,t,u,ws[j].beat,cnt))
    if sig[j]is not None:
     repeat=[]
     for k,vv in enumerate(sig):
      if vv is None or abs(j-k)<=1:continue
      sim=float(np.dot(sig[j],vv))
      if sim>=.80:repeat.append((-sim,k))
     for _,k in sorted(repeat)[:2]:
      src=[int(i)for i in win[k]if c[i]>=C];paths.add(transfer(t,src,ids,ws[j],ws[k]))
   need(all(tuple(sorted(set(v)))==v and set(v)<=set(ids.tolist())for v in paths),'strict existing candidate path/no moved clock')
   anchor=[int(i)for i in cb if c[i]>=STRONG or F(int(t[i]))<=80 or F(samples,24)-int(t[i])<=80 or int(t[i])-blocklo<30 or blockhi-int(t[i])<=30]
   lib[j]=dict(ids=ids.tolist(),original_C=list(cb),paths=[list(p)for p in sorted(paths)],protected_anchor_ids=anchor,window_ms=[[ws[j].lo.numerator,ws[j].lo.denominator],[ws[j].hi.numerator,ws[j].hi.denominator]],complete=ws[j].complete)
 return dict(windows_total=len(ws),prefix_unknown_ms=[prefix.numerator,prefix.denominator],blocks=[list(v)for v in b],sampled_windows=sum(map(len,b)),sampled_duration_ms=float(sum(ws[j].hi-ws[j].lo for block in b for j in block)),known_duration_ms=float(sum(w.hi-w.lo for w in ws)),total_duration_ms=samples/24,plan=lib,no_author=True,no_clock_moved=True,original_base_count=len(base),selected_block_budget=[sum(len(lib[j]['original_C'])for j in q)for q in b])