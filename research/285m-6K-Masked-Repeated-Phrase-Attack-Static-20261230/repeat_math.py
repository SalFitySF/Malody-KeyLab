"""Pure context-support on existing real unowned candidates; not onset truth."""
from fractions import Fraction as F
import hashlib
import numpy as np
LIMIT=960;TOL=480;BINS=32;BANDS=8

def need(x,s):
 if not bool(x):raise ValueError(s)
def clk(t,n):
 t=np.asarray(t);need(t.dtype==np.int64 and t.ndim==1 and np.all(t>=0)and np.all(t<n)and np.all(np.diff(t)>0),'integer physical clock');return t

def nearest(a,t):
 if not len(a):return np.full(len(t),np.iinfo(np.int64).max,np.int64)
 i=np.searchsorted(a,t);return np.minimum(np.abs(t-a[np.clip(i,0,len(a)-1)]),np.abs(t-a[np.clip(i-1,0,len(a)-1)]))
def windows(red,n,mel):
 # Native redline metadata, never shift for lead-in; no windows crossing BPM change.
 z=[(F(a)*24,F(b)*24)for a,b in red];need(z and all(b>0 for a,b in z)and all(a[0]<b[0]for a,b in zip(z,z[1:])),'strict native redline order/positive tempo');out=[];desc=[]
 need(mel.ndim==2 and mel.shape[1]==80 and np.isfinite(mel).all(),'existing pure 10ms mel')
 for i,(start,beat)in enumerate(z):
  end=min(F(n),z[i+1][0]if i+1<len(z)else F(n));j=max(0,-((-max(F(0)-start,F(0)))//(4*beat)))
  while start+(j+1)*4*beat<=end:
   st=start+j*4*beat
   if st>=0:
    # Bin center nearest actual 10ms context frame; not onset interpolation.
    centers=[st+beat*F(2*k+1,16)for k in range(BINS)];idx=np.array([round(x/240)for x in centers],np.int64);need(np.all((idx>=0)&(idx<len(mel))),'context frame clock')
    desc.append(mel[idx].astype(np.float32).reshape(BINS,BANDS,10).mean(2));out.append((st,beat))
    need(len(out)<=2000,'context window cap')
   j+=1
 return out,np.asarray(desc,np.float32).reshape(-1,BINS,BANDS)

def similarity(v,idx):
 # Remove candidate-centered 9 bins (>=0.5beat), same position both query/retrieved window.
 mask=np.abs(np.arange(BINS)-idx)>=5;z=v[:,mask,:].astype(np.float64);z-=z.mean(axis=1,keepdims=True);flat=z.reshape(len(v),-1);norm=np.linalg.norm(flat,axis=1);valid=norm>=.1*np.sqrt(flat.shape[1]);flat[valid]/=norm[valid,None];flat[~valid]=0
 # preselect stable similar before/after on masked context only, never candidate audio/score.
 sim=flat@flat.T;sim[~valid,:]=-1.;sim[:,~valid]=-1.;return sim

def selections(t,score,budget):
 # Every proposal separated >40ms from A; extras also >40ms. No old slot removal.
 ix=np.lexsort((t,-score));chosen=[]
 from bisect import bisect_left,insort
 for j in ix:
  x=int(t[j]);i=bisect_left(chosen,x)
  if (i>0 and x-chosen[i-1]<=LIMIT)or(i<len(chosen)and chosen[i]-x<=LIMIT):continue
  insort(chosen,x)
  if len(chosen)>=budget:break
 return np.array(chosen,np.int64)if budget>0 else np.empty(0,np.int64)

def build(a,b,dp,proxy,ps,c25,mel,red,n,token):
 a=clk(a,n);b=clk(b,n);dp=clk(dp,n);proxy=clk(proxy,n);need(proxy.shape==ps.shape and np.isin(ps,[0,1,2]).all(),'original proxy ledger')
 allx=np.union1d(b,dp);d=nearest(a,allx);t=allx[d>LIMIT];dcount=dict(unowned_le20=int((d<=480).sum()),unowned_20_to40=int(((d>480)&(d<=LIMIT)).sum()),unowned_gt40=len(t))
 need(np.all(t%60==0)and np.all(t//60<len(c25))and np.isfinite(c25).all(),'real 2.5ms existing C')
 L=c25[t//60].astype(np.float64)+.10*np.isin(t,dp);R=L.copy();S=L.copy();wins,v=windows(red,n,mel)
 # Restrict to actual non-overlapping complete 4-beat windows. Earlier/later each one,
 # separated by at least one whole window in order. Gap across redline never interpolated.
 left=np.full(len(t),-1,np.int32);right=left.copy();eR=np.zeros(len(t),np.int8);eS=eR.copy();echo=nearest(proxy[ps==2],t)<=240;unk=nearest(proxy[ps==0],t)<=240
 if len(wins)>=5:
  starts=[w[0]for w in wins];from bisect import bisect_right
  wi=np.array([bisect_right(starts,int(x))-1 for x in t],np.int32);pos=np.full(len(t),-1,np.int8);phase=[None]*len(t)
  for j,i in enumerate(wi):
   if i<0:continue
   st,beat=wins[i];p=(int(t[j])-st)/beat
   if 0<=p<4:pos[j]=min(31,int(p*8));phase[j]=p
  for idx in range(BINS):
   jobs=np.flatnonzero(pos==idx)
   if not len(jobs):continue
   sim=similarity(v,idx)
   for j in jobs:
    i=int(wi[j]);l=np.arange(0,max(0,i-1));h=np.arange(i+2,len(wins))
    if not len(l)or not len(h):continue
    # Stable max similarity and earliest index tie; contexts fixed before support queries.
    il=int(l[np.argmax(sim[i,l])]);ir=int(h[np.argmax(sim[i,h])]);
    if sim[i,il]<.8 or sim[i,ir]<.8:continue
    left[j]=il;right[j]=ir
    p=phase[j];offset=1+int.from_bytes(hashlib.sha256(('REPEAT-S-285-v1|'+token+'|'+str(int(t[j]))).encode()).digest()[:4],'little')%3
    alt=(p+offset)%4
    rr=np.array([round(wins[k][0]+p*wins[k][1])for k in (il,ir)],np.int64);ss=np.array([round(wins[k][0]+alt*wins[k][1])for k in (il,ir)],np.int64)
    # Independent different-window observation via old A or supported D proxy near 20ms.
    eR[j]=int(((nearest(a,rr)<=TOL)|(nearest(dp,rr)<=TOL)).sum());eS[j]=int(((nearest(a,ss)<=TOL)|(nearest(dp,ss)<=TOL)).sum())
    R[j]+=.15*eR[j]/2;S[j]+=.15*eS[j]/2
 L=L.astype(np.float32);R=R.astype(np.float32);S=S.astype(np.float32)
 budget=len(a)*3//100;first={k:selections(t,z,budget)for k,z in (('L',L),('R',R),('S',S))};common=min(budget,*(len(z)for z in first.values()));out={k:selections(t,z,common)for k,z in (('L',L),('R',R),('S',S))}
 need(all(len(z)==common and np.all(nearest(a,z)>LIMIT)and np.all(np.diff(z)>LIMIT)and set(z)<=set(t)for z in out.values()),'equal candidate count and permanent A, no fabricated candidate')
 stats=dict(**dcount,windows=len(wins),context_pairs=int((left>=0).sum()),target_budget=budget,common_budget=common,shortfall=budget-common,R_context_support=int((eR>0).sum()),S_context_support=int((eS>0).sum()),R_double=int((eR==2).sum()),S_double=int((eS==2).sum()),RvsS_different=int((eR!=eS).sum()),L_R_selection_changed=len(set(out['R'])-set(out['L'])),R_S_selection_changed=len(set(out['R'])-set(out['S'])))
 arr=dict(A=a,pool=t,L_score=L.astype(np.float32),R_score=R.astype(np.float32),S_score=S.astype(np.float32),context_eR=eR,context_eS=eS,context_available=(left>=0),echo_near=echo,unknown_near=unk,D_supported=np.isin(t,dp),L=out['L'],R=out['R'],S=out['S'])
 return arr,stats
