import sys,itertools
from pathlib import Path
import numpy as np
import slot_math as q
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'279m-6K-HighResolution-Capacity-Known-FIT-Audit-20261230'))
import capacity_math as cm

def a(x):return np.array(x,np.int64)
N=0
def check(v):
 global N
 assert v
 N+=1
n=6000;t=a([0,960,1920,2880,3840,4800,5760]);b=a([0,180,720,840,900,1020,1080,1260,1860,2040,2820,3120,3600,3900,4800,5700,5940]);p=a([180,840,1020,1260,1860,2040,2820,3120,3600,3900,5700,5940]);st=np.ones(len(p),np.int8);st[np.where(p==1020)[0]]=2;c=np.full((n+59)//60,.5,np.float32);c[900//60]=.9
z=q.build(t,b,c,p,st,np.ones(len(p),np.float32),n,'synthetic');check(np.array_equal(z['P'][:,1],t));check(z['P'][1,0]==900);check(z['P_safe'][1,2]==-1);check(z['B_owner'][np.where(b==1260)[0][0]]==-1);check(z['P'][0,0]==-1);check(z['P'][6,2]<n);check(np.array_equal(z['P']>=0,z['S']>=0));check(np.all((z['P_safe']<0)|(z['P_safe']==z['P'])));check(np.array_equal(z['P'],q.build(t,b,c,p,st,np.ones(len(p),np.float32),n,'synthetic')['P']))
check(np.array_equal(q.owners(a([]),a([0]),100),a([-1])))
# Matrix with boundary-safe same-sign shuffle exact counts and histogram.
t=a([240,1200,2160,3120,4080]);v=np.column_stack((t-a([60,120,180,240,60]),t,t+a([240,180,120,60,240])));s=q.shuffle(t,v,5000,'shuffle');check(np.array_equal(np.sort(v[:,0]-t),np.sort(s[:,0]-t)));check(np.array_equal(np.sort(v[:,2]-t),np.sort(s[:,2]-t)));check(np.any(v!=s))
# Exhaustively enumerate nonmusic paths and reference sets: cardinality bound.
t=a([720,1440,2160]);opts=[(int(x)-240,int(x),int(x)+240)for x in t]
for path in itertools.product(*opts):
 for r in itertools.combinations((200,500,800,1100,1400,1700,2000,2300,2600),3):check(q.geometric_bound(t,a(r),a(path)))
# Shared path can never use per-edition hindsight: conflicting one-slot choices.
t=a([720]);paths=[a([480]),a([720]),a([960])];r1=a([10]);r2=a([1430]);sums=[sum(cm.matched(p,r,480).sum()for r in [r1,r2])for p in paths];check(max(sums)==1 and sum(max(cm.matched(p,r,480).sum()for p in paths)for r in [r1,r2])==2)
try:q.owners(a([0,240]),a([0]),1000)
except ValueError:check(True)
else:check(False)
print('numeric slot contracts',N)
