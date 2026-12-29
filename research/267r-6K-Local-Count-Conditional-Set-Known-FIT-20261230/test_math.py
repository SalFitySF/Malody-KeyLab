import json,itertools
import numpy as np
from fractions import Fraction
import count_math as q
def check(x):
    if not x:raise AssertionError('contract')
def brute(s,k,labels=None):
    n=len(s);sets=list(itertools.combinations(range(n),k))
    if labels is not None:sets=[v for v in sets if all((labels[i]!=1 or i in v) and (labels[i]!=0 or i not in v) for i in range(n))]
    need=len(sets)>0;check(need)
    z=np.array([s[list(v)].sum()for v in sets]);a=q.softmax_log(z);w=np.exp(a);inc=np.zeros(n)
    for v,p0 in zip(sets,w):inc[list(v)]+=p0
    return q.lse(z),inc
def test():
    rng=np.random.default_rng(267902);out={}
    for _ in range(96):
        n=int(rng.integers(1,9));s=rng.normal(0,2,n);F=q.log_dp(s);pk=rng.random(n+1);pk/=pk.sum()
        bb=[brute(s,k)for k in range(n+1)]
        check(np.max(np.abs(F[-1]-[v[0]for v in bb]))<1e-10)
        check(np.max(np.abs(q.mixture_marginals(s,pk)-np.sum([p0*v[1]for p0,v in zip(pk,bb)],axis=0)))<1e-10)
    out['96_all_cardinality_partition_and_reverse_DP_brute']=True
    for _ in range(128):
        n=int(rng.integers(1,9));k=int(rng.integers(0,n+1));s=rng.normal(0,2,n);y=np.zeros(n,np.int8);y[rng.choice(n,size=k,replace=False)]=1;y[rng.random(n)<.5]=-1
        l,g=q.rank_loss(s,y,k);d,a=brute(s,k);e,b=brute(s,k,y);check(abs(l-(d-e))<1e-9 and np.max(np.abs(g-(a-b)),initial=0)<1e-9)
    out['128_partial_unknown_integrated_subset_loss_gradient_brute']=True
    for n in (0,1,6,12):
        s=rng.normal(size=n)
        for k in (0,n):
            y=np.full(n,-1,np.int8);l,g=q.rank_loss(s,y,k);check(l==0 and np.all(g==0))
            y=np.full(n,1 if k else 0,np.int8);l,g=q.rank_loss(s,y,k);check(l==0 and np.all(g==0))
        v=rng.random(n);s,b=q.baseline(v);mp=q.mixture_marginals(s,np.exp(b));check(np.max(np.abs(mp-np.clip(v,q.EPS,1-q.EPS)),initial=0)<1e-10)
    out['empty_full_and_zero_pool_count_only_baseline_exact']=True
    s,b=q.baseline(rng.random(12));x=rng.normal(size=5);W=rng.normal(0,.1,(5,3));l,g=q.count_loss_grad(b,x,W,4)
    for i in range(5):
        for j in range(3):
            h=np.zeros_like(W);h[i,j]=1e-6
            fd=(q.count_loss_grad(b,x,W+h,4)[0]-q.count_loss_grad(b,x,W-h,4)[0])/2e-6
            check(abs(fd-g[i,j])<1e-6)
    out['count_residual_analytic_gradient']=True
    for _ in range(256):
        a=np.unique(rng.integers(0,300,size=rng.integers(1,10)));r=np.unique(rng.integers(0,300,size=rng.integers(1,10)));n,_=q.exact_max_and_mandatory(a,r,20);check(q.max_count(a,r,20)==n)
    out['256_complete_cardinality_greedy_matches_exact_DP']=True
    clk=q.Clock([['100','500'],['1100','250']])
    check(clk.beat(1100)==2 and clk.time(2)==1100 and clk.window(1099)==0 and clk.window(1100)==1 and clk.window(99)==-1 and clk.time(4)==1600)
    out['native_fraction_red_boundary_2beat_no_shift']=True
    # Artificial crossing and unreachable reference: invalid is not falsely REST.
    clk=q.Clock([['0','500']])
    z={'t':np.array([100,990,1100,3000],np.int64),'weak_candidate':np.zeros(4,bool),'frame_energy':np.ones(401),'weak_energy_floor':1.}
    _,_,z['w'],_,z['cid'],z['off']=q.window_grid([['0','500']],4000*24,z['t'])
    y=q.targets(z,np.array([100,1010,2050],np.int64),clk,Fraction(4000),20)
    check(list(y['cross'])==[True,True,False,False]and y['cap'][2]and not y['valid'][2]and y['restwin'][3]and y['valid'][3])
    out['half_open_cross_window_and_unreachable_not_zero']=True
    return dict(all_pass=True,count=len(out),contracts=out,nonmusic_numeric_only=True,no_actual_model_or_data=True)
if __name__=='__main__':print(json.dumps(test(),sort_keys=True))
