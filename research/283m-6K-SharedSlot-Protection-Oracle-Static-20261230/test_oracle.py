import itertools
import numpy as np
import shared_oracle as q

def a(x):return np.asarray(x,np.int64)
def subsets(c,r):
 edges=[(i,j)for i,x in enumerate(c)for j,y in enumerate(r)if abs(int(x)-int(y))<=480]
 for k in range(min(len(c),len(r))+1):
  for z in itertools.combinations(edges,k):
   if all(i<x and j<y for (i,j),(x,y)in zip(z[:-1],z[1:])):yield z

def brute(t,opts,rs,mode):
 bl=[set(q.pair(t,r))for r in rs];best=-1;shift=None
 for p in itertools.product(*[[int(x)for x in v if x>=0]for v in opts]):
  scores=[]
  for k,r in enumerate(rs):
   z=[len(z)for z in subsets(p,r)if mode==1 or (mode==2 and {j for i,j in bl[k]}<={j for i,j in z})or(mode==3 and bl[k]<=set(z))]
   if not z:break
   scores.append(max(z))
  if len(scores)!=len(rs):continue
  count=sum(scores);cost=sum(abs(x-y)for x,y in zip(p,t))
  if count>best or (count==best and cost<shift):best=count;shift=cost
 return best,shift
rng=np.random.default_rng(283001);N=0
for i in range(100):
 t=a([720,1440,2160]);opts=np.stack((t-240,t,t+240),axis=1);rs=[a(np.sort(rng.choice(np.arange(0,3000,120),3,replace=False))) for k in range(1+i%2)]
 for k in (1,2,3):
  p,z,m=q.solve(t,opts,rs,3200,k);assert (sum(map(len,z)),m['shift_cost'])==brute(t,opts,rs,k);N+=1
# Version conflict: separate oracle would score 2; shared slot max 1.
t=a([720]);opts=np.stack((t-240,t,t+240),axis=1);rs=[a([10]),a([1430])];p,z,m=q.solve(t,opts,rs,1800,1);assert sum(map(len,z))==1;N+=1
# Empty reference; no unnecessary shift. O2/O3 preserve existing baseline.
for mode in (1,2,3):
 p,z,m=q.solve(t,opts,[a([])],1800,mode);assert np.array_equal(p,t) and z==[()];N+=1
# Far split components: same exact outcome as brute
x=a([720,5000]);opts=np.stack((x-240,x,x+240),axis=1);rs=[a([720,5420]),a([1100,5000])]
for mode in (1,2,3):
 p,z,m=q.solve(x,opts,rs,6000,mode);assert (sum(map(len,z)),m['shift_cost'])==brute(x,opts,rs,mode);N+=1
print('exact shared oracle synthetic contracts',N)
