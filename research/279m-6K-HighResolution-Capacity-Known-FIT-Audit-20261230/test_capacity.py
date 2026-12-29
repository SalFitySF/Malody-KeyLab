import itertools
import numpy as np
import capacity_math as q
N=0
def check(v):
 global N
 assert v
 N+=1

def arr(v):return np.array(v,np.int64)
def brute(a,b,tol):
 best=0
 for k in range(1,min(len(a),len(b))+1):
  if any(all(abs(x-y)<=tol for x,y in zip(i,j)) for i in itertools.combinations(a,k)for j in itertools.combinations(b,k)):best=k
 return best
for a in itertools.combinations(range(5),3):
 for b in itertools.combinations(range(5),3):
  for tol in (0,1,2):
   check(q.matched(arr(a),arr(b),tol).sum()==q.matched(arr(a),arr(b),tol,True).sum()==brute(a,b,tol))
check(q.distance_bins(q.nearest(arr([1000]),arr([0,280,520,1000,2440,2441])),np.ones(6,bool))==[2,1,2,1])
check(q.runs(arr([0,720,1440,9000,10000,11000,16000]))==[(0,3),(3,6)])
check(q.nearest(arr([]),arr([0])).tolist()==[np.iinfo(np.int64).max])
check(q.retention(arr([1000,3000]),arr([1000,2000,3000]),arr([1000,2000]),0)==[dict(old_hit=2,kept=1,lost=1,gained=1,net=0)]*2)
# Same count cannot imply same old-hit retention; forward/reverse ambiguity explicit.
check(q.retention(arr([999]),arr([950,1050]),arr([1001]),100)[0]['kept']==1)
check(q.features(arr([0,720,1440,4000]),arr([0,720,1440]),np.ones(3,bool),5000)['tol']['20']['directions'][0]['complete_rapid_runs']==1)
check(q.features(arr([0,720,4000]),arr([0,720,1440]),np.ones(3,bool),5000)['far_post_last_ref_candidates']==1)
check(q.features(arr([500]),arr([0,1000]),np.zeros(2,bool),1800)['tol']['30']['competition_unmatched']==1)
for bad in ([1,1],[2,1],[-1,2]):
 try:q.clock(arr(bad))
 except ValueError:check(True)
 else:check(False)
print('numeric synthetic contracts',N)
