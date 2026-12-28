"""Causal, smoothed categorical sequence model. No numerical dependencies."""
import bisect,collections,functools,gzip,json,math,random
from pathlib import Path
from corpus import digest
BITS=[i.bit_count() for i in range(64)]
COL=[tuple(j for j in range(6) if m&(1<<j)) for m in range(64)]
REV=[sum(1<<(5-j) for j in COL[m]) for m in range(64)]
TREND=[[0 if not a or not b else ((d:=sum(COL[b])*BITS[a]-sum(COL[a])*BITS[b])>0)-(d<0) for b in range(64)] for a in range(64)]
LEGAL=[tuple(k for k in range(1,64) if not k&occ) for occ in range(64)]
BOUNDS=(125,250,500,1000,2000)
def bucket(n):return bisect.bisect_right(BOUNDS,n)
def mirror(m):return REV[m]
def key(*args):return '/'.join(map(str,args))
class State:
 def __init__(self):
  self.p2=self.p=self.last_lmask=0;self.t=None
  self.ends=[-10**12]*6;self.last=[-10**12]*6;self.was=[0]*6
  self.q=collections.deque();self.n=self.ln=self.left=self.right=0
 def occupied(self,t):
  return sum(1<<i for i in range(6) if self.ends[i]>t)
 def view(self,t,beat_phase,flip=False):
  beat,phase=beat_phase;dt=(t-self.t) if self.t is not None else 999999
  if dt<=0:raise ValueError('strictly increasing onset times required')
  speed=bisect.bisect_right((85,145,240,420),dt)
  gap=bisect.bisect_right((.18,.32,.57,1.12),dt/beat)
  trend=TREND[self.p2][self.p];prev,prev2=self.p,self.p2
  prevh=self.last_lmask
  bias=(self.left>self.right+2)-(self.right>self.left+2)
  if flip: prev,prev2=REV[prev],REV[prev2];trend=-trend;bias=-bias;prevh=REV[prevh]
  occ=self.occupied(t);nr=BITS[occ];ls=4 if self.n<1 else (0 if not self.ln else 1 if self.ln/self.n<.18 else 2 if self.ln/self.n<.5 else 3)
  return prev,prev2,trend,bias,speed,gap,phase,occ,nr,ls,prevh
 def advance(self,t,notes):
  if self.t is not None and t<=self.t:raise ValueError('nonmonotone')
  m=lm=0
  for c,n in notes:
   if not 0<=c<6 or n<0 or self.ends[c]>t or m&(1<<c):raise ValueError('invalid lane/hold structure')
   m|=1<<c;self.last[c]=t;self.ends[c]=t+n;self.was[c]=int(n>0)
   if n:lm|=1<<c
  if not m:return # A fully held rollout row is skipped, not a fictitious tap.
  a,b,h=BITS[m&7],BITS[m>>3],BITS[lm]
  self.q.append((a,b,h));self.left+=a;self.right+=b;self.n+=a+b;self.ln+=h
  if len(self.q)>12:
   a,b,h=self.q.popleft();self.left-=a;self.right-=b;self.n-=a+b;self.ln-=h
  self.p2,self.p,self.t,self.last_lmask=self.p,m,t,lm
def lane_keys(v):
 p,p2,tr,b,sp,g,phase,oc,nr,ls,ph=v
 return ('all',key('d',sp,phase,min(nr,2)),key('p',p),key('pg',p,g),key('dir',p,g,tr),
         key('hand',p,g,tr,b,min(nr,2)),key('pair',p,p2,g))
def hold_keys(st,t,v,m,c):
 p,p2,tr,b,sp,g,phase,oc,nr,ls,ph=v
 bit=1<<c;home=7 if c<3 else 56
 since=t-st.last[c];rep=bisect.bisect_right((125,250,500),since);col=min(c,5-c);wd=BITS[m]
 # All aspects of m can be used only after the mask has been selected.
 shape=(int((m&5)==5) if c<3 else int((m&40)==40))
 return ('all',key('rate',ls),key('width',ls,wd),key('rh',ls,wd,g,phase),
         key('lane',ls,wd,g,phase,st.was[c],min(nr,2)),
         key('coord',ls,g,sp,wd,col,rep,int(bool(ph&bit)),shape,BITS[m&home]))
class Table:
 def __init__(self,classes,alphas):
  self.k=classes;self.a=alphas;self.c={};self._cache=functools.lru_cache(maxsize=12288)(self._prob)
 def add(self,keys,y):
  for k in keys:
   d=self.c.get(k)
   if d is None:self.c[k]=d={}
   d[y]=d.get(y,0)+1
 def _prob(self,keys):
  p=[1/self.k]*self.k
  for a,k in zip(self.a,keys):
   row=self.c.get(k)
   if row:
    z=1/(sum(row.values())+a);p=[(row.get(i,0)+a*x)*z for i,x in enumerate(p)]
  return tuple(p)
 def prob(self,k):return self._cache(k)
 def pack(self):return [self.k,self.a,self.c]
 @classmethod
 def unpack(cls,x):
  t=cls(x[0],x[1]);t.c={k:{int(i):n for i,n in r.items()} for k,r in x[2].items()};return t
def legalize(p,occ):
 cand=LEGAL[occ]
 if not cand:return (0.,)*64
 if not occ:return (0.,)+p
 z=sum(p[i-1] for i in cand);return (0.,)+tuple(x/z if not (j+1)&occ else 0. for j,x in enumerate(p))
class Old:
 def __init__(self,counts):self.counts=counts
 @functools.lru_cache(maxsize=512)
 def prob(self,p,tr):
  # Exact v0.3.1 KeyModel.probs for available mixed contexts. The shipped model has no style or band count.
  out=[1/63]*63
  for k,a in [('g/6',3),(key('p',6,'mixed',p),14),(key('t',6,'mixed',p,tr),18)]:
   row=self.counts.get(k)
   if row:
    z=sum(row.values())+a;out=[(row.get(i+1,0)+a*x)/z for i,x in enumerate(out)]
  return tuple(out)
class Model:
 def __init__(self):
  self.lane=Table(63,(5,70,65,65,95,125,165))
  self.hold=Table(2,(3,45,45,75,95,130));self.dur=Table(6,(5,55,65,90,105,160))
  self.hists=[collections.Counter() for _ in range(6)];self.reps=[80,185,370,750,1500,2500]
  self.summary=collections.Counter()
 def update(self,rows):
  st=State();self.summary['charts']+=1
  for t,bp,notes in rows:
   v=st.view(t,bp);m=sum(1<<c for c,n in notes)
   self.lane.add(lane_keys(v),m-1);self.summary['rows']+=1
   for c,n in notes:
    h=hold_keys(st,t,v,m,c);self.hold.add(h,int(n>0));self.summary['heads']+=1
    if n:
     y=bucket(n);self.dur.add(h,y);self.hists[y][n]+=1;self.summary['ln_heads']+=1
   st.advance(t,notes)
 def finish(self):
  for i,h in enumerate(self.hists):
   total=sum(h.values());partial=0
   for n,c in sorted(h.items()):
    partial+=c
    if partial*2>=total:self.reps[i]=n;break
  for table in (self.lane,self.hold,self.dur):table._cache.cache_clear()
 def save(self,path):
  obj={'version':'6k-lane-ln-1','lane':self.lane.pack(),'hold':self.hold.pack(),'duration':self.dur.pack(),'representative_duration_ms':self.reps,'training':dict(self.summary)}
  path.write_bytes(gzip.compress(json.dumps(obj,sort_keys=True,separators=(',',':')).encode(),mtime=0))
 @classmethod
 def load(cls,path):
  o=json.loads(gzip.decompress(path.read_bytes()))
  if o['version']!='6k-lane-ln-1':raise ValueError('bad model schema')
  m=cls();m.lane,m.hold,m.dur=(Table.unpack(o[k]) for k in ('lane','hold','duration'));m.reps=o['representative_duration_ms'];m.summary.update(o['training']);return m
 def sample(self,st,t,bp,rng):
  v=st.view(t,bp);occ=v[7]
  if not LEGAL[occ]:return []
  p=legalize(self.lane.prob(lane_keys(v)),occ)
  m=rng.choices(range(64),weights=p,k=1)[0];out=[]
  for c in COL[m]:
   h=hold_keys(st,t,v,m,c);do=rng.random()<self.hold.prob(h)[1]
   n=self.reps[rng.choices(range(6),weights=self.dur.prob(h),k=1)[0]] if do else 0
   out.append((c,n))
  return out
