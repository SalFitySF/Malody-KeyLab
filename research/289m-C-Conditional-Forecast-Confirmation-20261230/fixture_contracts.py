import itertools
from collections import Counter,defaultdict
import numpy as np
import fixtures as f
def ck(x):
    if not x:raise AssertionError('contract')
def test():
    hard=list(f.isolated_cases());paired=list(f.same_prefix_cases());ctrl=list(f.control_cases());allx=hard+paired+ctrl
    ck(len(hard)==128 and len(paired)==32 and len(ctrl)==128 and len(allx)==288 and len(set(x['case_id']for p,x in allx))==288)
    ck(Counter(x['family']for p,x in hard)=={k:32 for k in f.SHAPES} and Counter(x['family']for p,x in ctrl)=={k:16 for k in f.CONTROL_FAMILIES})
    for p,x in allx:
        ck(p.dtype==np.int16 and p.shape==(57600,)and np.max(np.abs(p.astype(np.int32)))<=32767 and x['sample_rate']==24000)
        ck(x['anchors_samples']==sorted(set(x['anchors_samples'])) and all(0<=v<f.N for v in x['anchors_samples']))
        ck(x['truth_kind']in ('exact','unknown')and (x['truth_kind']=='exact'or not x['anchors_samples']))
        if x['is_control']:ck(x['requires_zero_shift'])
    for p,x in hard:
        bg=f._background(x['background'],x['background_seed']);d=p.astype(np.int32)-bg
        ck(np.flatnonzero(d)[0]==x['anchors_samples'][0]==f.BASE+x['phase_samples'] and x['truth_kind']=='exact'and not x['is_control'])
    pp=defaultdict(list)
    for p,x in paired:pp[x['pair_id']].append((p,x))
    ck(len(pp)==16)
    for k,z in pp.items():
        ck(len(z)==2);(a,x),(b,y)=sorted(z,key=lambda q:q[1]['anchors_samples'])
        pre=x['prefix_sample'];ck(pre==y['prefix_sample']==x['anchors_samples'][0] and np.array_equal(a[:pre],b[:pre])and a[pre]!=b[pre])
        ck(y['anchors_samples'][0]-pre==x['true_shift_ms']*24 and 15<=x['true_shift_ms']<=35)
        bg=f._background(x['background'],x['background_seed']);q=a.astype(np.int32)-bg;r=b.astype(np.int32)-bg
        ck(np.array_equal(q[pre:pre+x['attack_length_samples']],r[y['anchors_samples'][0]:y['anchors_samples'][0]+x['attack_length_samples']]))
    for p,x in ctrl:
        if x['family']in ('strong_doublet','weak_reentry'):ck(len(x['anchors_samples'])==2 and (x['anchors_samples'][1]-x['anchors_samples'][0])//24==x['gap_ms'])
        elif x['family']=='silence':ck(not p.any() and x['truth_kind']=='exact'and not x['anchors_samples'])
        else:ck(x['truth_kind']=='unknown'and not x['anchors_samples'])
    ck(all(np.array_equal(a,b)and x==y for (a,x),(b,y)in zip(hard,f.isolated_cases())))
    v=f.match([100,120,200],[115,95,205,500],15);ck((v['matched'],v['FP'],v['FN'])==(3,1,0)and v['signed_residual_samples']==[-5,-5,5]and v['pairs'][0]['proposal_input_index']==1)
    v=f.match([100,120],[110],10);ck(v['matched']==1 and v['FN']==1 and v['signed_residual_samples']==[10])
    ck(f.match([],[],0)['matched']==0 and f.match([1],[],1)['FN']==1 and f.match([],[-1,0],1)['FP']==2)
    rng=np.random.default_rng(28940001)
    for _ in range(256):
        r=np.sort(rng.choice(50,int(rng.integers(1,5)),replace=False));p=np.sort(rng.choice(50,int(rng.integers(1,7)),replace=False));tol=int(rng.integers(0,15));z=[]
        for k in range(min(len(r),len(p))+1):
            for i in itertools.combinations(range(len(r)),k):
                for j in itertools.combinations(range(len(p)),k):
                    d=[abs(int(r[x])-int(p[y]))for x,y in zip(i,j)]
                    if all(q<=tol for q in d):z.append((-k,sum(d),tuple(zip(i,j))))
        v=f.match(r,p,tol);ck((-v['matched'],v['total_abs_error_samples'],tuple((x['ref_index'],x['proposal_index'])for x in v['pairs']))==min(z))
    print('13 synthetic fixture and matching contracts; 128+32+128 unique; 256 exhaustive ordered match cases')
if __name__=='__main__':test()
