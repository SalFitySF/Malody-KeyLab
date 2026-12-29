"""Pure integer-sample slot proposals. No reference or audio input."""
import hashlib
import numpy as np
LIMIT=240 # 10 ms
STEP=60 # true 2.5 ms centers

def need(x,s):
 if not bool(x):raise ValueError(s)

def ordered(t,n):
 t=np.asarray(t);need(t.dtype==np.int64 and t.ndim==1 and np.all(t>=0)and np.all(t<n)and np.all(np.diff(t)>0),'candidate sample clock');return t

def owners(t0,x,n):
 t0=ordered(t0,n);x=ordered(x,n);need(np.all(np.diff(t0)>=720),'frozen original slots 30ms gap')
 if not len(t0):return np.full(len(x),-1,np.int64)
 j=np.searchsorted(t0,x);l=np.clip(j-1,0,len(t0)-1);r=np.clip(j,0,len(t0)-1);dl=np.abs(x-t0[l]);dr=np.abs(x-t0[r]);o=np.where(dl<=dr,l,r);return np.where(np.minimum(dl,dr)<=LIMIT,o,-1).astype(np.int64)

def verify(t0,slots,n):
 t0=ordered(t0,n);need(slots.dtype==np.int64 and slots.shape==(len(t0),3)and np.array_equal(slots[:,1],t0),'each slot permanently includes t0')
 for j,sign in ((0,-1),(2,1)):
  v=slots[:,j];ok=v>=0;delta=(v[ok]-t0[ok])*sign;need(np.all(v[ok]<n)and np.all((delta>0)&(delta<=LIMIT))and np.all(v[ok]%STEP==0),'true fine clock alternatives bounded left/right')
 if len(t0)>1:
  mn=np.where(slots[:,0]>=0,slots[:,0],t0);mx=np.where(slots[:,2]>=0,slots[:,2],t0);need(np.all(mx[:-1]<mn[1:]),'all paths strictly time ordered unique')
 return slots

def shuffle(t0,p,n,token):
 q=p.copy();groups={}
 for i,t in enumerate(t0):
  sig=(p[i,0]>=0,p[i,2]>=0,min(LIMIT,int(t)),min(LIMIT,n-1-int(t)))
  groups.setdefault(sig,[]).append(i)
 for ix in groups.values():
  order=sorted(ix,key=lambda i:hashlib.sha256(('SLOT-S-281-v1|'+token+'|'+str(int(t0[i]))).encode()).digest())
  if len(order)<2:continue
  src=order[len(order)//2:]+order[:len(order)//2]
  for dst,origin in zip(order,src):
   for j in (0,2):
    if p[origin,j]>=0:q[dst,j]=t0[dst]+p[origin,j]-t0[origin]
 verify(t0,q,n);need(np.array_equal(p>=0,q>=0),'same per-slot hypothesis counts and sign occupancy')
 for j in (0,2):
  mask=p[:,j]>=0;need(np.array_equal(np.sort(p[mask,j]-t0[mask]),np.sort(q[mask,j]-t0[mask])),'identical signed displacement multiset')
 return q

def build(t0,b,c25,proxy,proxy_status,proxy_strength,n,token):
 t0=ordered(t0,n);b=ordered(b,n);proxy=ordered(proxy,n)
 need(np.all(t0%240==0)and np.all(b%STEP==0)and np.all(proxy%STEP==0),'true fine/raw integer physical grids')
 need(c25.ndim==1 and len(c25)>=(n-1)//STEP+1 and np.isfinite(c25).all() and np.all((c25>=0)&(c25<=1)),'exact fixed C25 scores')
 need(proxy_status.shape==proxy_strength.shape==proxy.shape and np.isin(proxy_status,[0,1,2]).all()and np.isfinite(proxy_strength).all()and np.all(proxy_strength>=0),'proxy state ledger')
 ib=owners(t0,b,n);ip=owners(t0,proxy,n);sup=proxy_status==1
 # Explicitly retain ownership for all evidence, including unknown/echo-like, so
 # no witness can belong to two slots. Outside windows cannot add slots.
 witness=[{}for _ in t0];bset=set(map(int,b));pindex={int(t):i for i,t in enumerate(proxy)}
 for t,i in zip(b,ib):
  if i>=0:witness[int(i)].setdefault(int(t),0);witness[int(i)][int(t)]|=1
 for j in np.flatnonzero(sup):
  t=int(proxy[j]);i=int(ip[j]);
  if i>=0:witness[i].setdefault(t,0);witness[i][t]|=2
 p=np.full((len(t0),3),-1,np.int64);p[:,1]=t0;source=np.zeros_like(p,np.int8);safe=p.copy();safe[:,(0,2)]=-1
 for i,t in enumerate(t0):
  for sign,col in ((-1,0),(1,2)):
   options=[x for x in witness[i]if (x-t)*sign>0]
   if not options:continue
   def priority(x):
    bits=witness[i][x];v=float(proxy_strength[pindex[x]])if bits&2 else 0.
    # Fixed pure C raw evidence priority before supported proxy-only; then frozen C score,
    # supported strength, nearest shift, earlier sample. No reference or label.
    return (bool(bits&1),float(c25[x//STEP]),v,-abs(x-int(t)),-x)
   x=max(options,key=priority);bits=witness[i][x];p[i,col]=x;source[i,col]=bits
   # P-safe is a conservative dual-evidence subset of P; no alternate substitution.
   j0=np.searchsorted(proxy,x-STEP);j1=np.searchsorted(proxy,x+STEP,side='right');js=np.arange(j0,j1);js=js[ip[js]==i]
   if x in bset and np.any(proxy_status[js]==1)and not np.any(proxy_status[js]==2):safe[i,col]=x
 verify(t0,p,n);verify(t0,safe,n);need(np.all((safe<0)|(safe==p)),'P-safe is exact subset')
 s=shuffle(t0,p,n,token)
 out=dict(t0=t0,P=p,P_source=source,P_safe=safe,S=s,B_raw_samples=b,B_owner=ib,D_proxy_samples=proxy,D_proxy_owner=ip,D_proxy_status=proxy_status)
 return out

def geometric_bound(t0,r,path):
 # Synthetic-only assertion helper: arbitrary path cannot exceed A's 30ms max match
 # under +/-10ms shift and same slot capacity. Use when score code is authorized.
 from capacity_math import matched
 t0=np.asarray(t0,np.int64);r=np.asarray(r,np.int64);p=np.asarray(path,np.int64)
 need(p.shape==t0.shape and np.all(np.abs(p-t0)<=LIMIT)and np.all(np.diff(p)>0),'one ordered path')
 return int(matched(p,r,480).sum())<=int(matched(t0,r,720).sum())
