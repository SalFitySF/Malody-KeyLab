import math,itertools
import numpy as np
import fixtures as f
def ck(v):
    if not v:raise AssertionError('contract')
def test():
    iso=list(f.isolated_cases());pair=list(f.double_cases());bd=list(f.boundary_cases())
    ck(len(iso)==96 and len(pair)==120 and len(bd)==5)
    ck(len({x['case_id']for _,x in iso+pair+bd})==221)
    for pcm,x in iso+pair+bd:
        ck(pcm.dtype==np.int16 and pcm.shape==(28800,)and np.flatnonzero(pcm)[0]==x['first_nonzero_sample'])
        ck(all(pcm[k]!=0 for k in x['anchor_samples'])and x['anchor_ms']==[k/24 for k in x['anchor_samples']])
        ck(x['anchors_samples']==x['anchor_samples'] and x['half50_samples']==(None if x['envelope_half_sample'] is None else [x['envelope_half_sample']]))
        if x['kind']!='boundary':ck(x['anchor_samples'][0]==14400+x['phase_samples'])
        if x['kind']=='isolated'and x['pulse_kind'].startswith('ramp'):
            ms=int(x['pulse_kind'].split('_')[1][:-2]);ck(x['envelope_half_sample']==x['anchor_samples'][0]+ms*12-1 and x['pulse_length_samples']==ms*24+720)
        if x['kind']=='double':
            a,b=x['anchor_samples'];ck(b-a==x['gap_ms']*24 and not pcm[a+48:b].any())
    ck(all(np.array_equal(a,b)and x==y for (a,x),(b,y)in zip(iso,f.isolated_cases())))
    a=f.match([100,120],[115,95,135],15);ck(a['matched']==2 and a['FP']==1 and a['FN']==0 and a['signed_residual_samples']==[-5,-5])
    a=f.match([100,120],[110],15);ck(a['matched']==1 and a['FP']==0 and a['FN']==1 and a['signed_residual_samples']==[10])
    a=f.match([100,120],[110,115],15);ck(a['matched']==2 and a['signed_residual_samples']==[10,-5])
    a=f.match([100,120],[80,131],5);ck(a['matched']==0 and a['FP']==2 and a['FN']==2)
    # Independent exhaustive all ordered pair assignments.
    rng=np.random.default_rng(2874000)
    for _ in range(128):
        refs=np.sort(rng.choice(60,2,replace=False));props=np.sort(rng.choice(60,5,replace=False));tol=int(rng.integers(0,15));options=[]
        for k in range(3):
            for i in itertools.combinations(range(2),k):
                for j in itertools.combinations(range(5),k):
                    dd=[abs(int(refs[x])-int(props[y]))for x,y in zip(i,j)]
                    if all(x<=tol for x in dd):options.append((-k,sum(dd),tuple(zip(i,j))))
        z=min(options);v=f.match(refs,props,tol);ck(((-v['matched'],v['total_abs_error_samples'],tuple((q['ref_index'],q['proposal_index'])for q in v['pairs'])))==z)
    ck(len(f.frame_centers())==121 and f.frame_centers()[-1]==28800 and len(f.frame_centers(28799))==121 and f.frame_centers(120)[-1]==240 and f.frame_centers(119)[-1]==0)
    ck(f.hann_nonzero_support(0)==(-511,512)and f.hann_nonzero_support(0,length=28800)==(0,512))
    ck(f.hann_weight(0,0)==1 and f.hann_weight(-512,0)==0 and f.hann_weight(512,0)==0 and f.hann_weight(-511,0)>0 and f.hann_weight(511,0)>0)
    ck(f.nearest_centers(120)==(0,240)and f.nearest_centers(239)==(240,)and f.nearest_centers(28799)==(28800,))
    for pcm,x in bd:
        t=x['anchor_samples'][0];w=f.impulse_frame_weights(t);ck(bool(w)and all(a>0 for _,a in w))
        best=max(a for _,a in w);ck(tuple(c for c,a in w if abs(a-best)<=1e-14)==f.nearest_centers(t))
    ck(f.match([],[],0)['matched']==0 and f.match([1],[],1)['FN']==1)
    print('14 synthetic PCM clock, exact ordered matching and periodic-Hann boundary contracts')
if __name__=='__main__':test()
