"""Artificial non-music digital clock fixtures, never writes audio.
PCM16 24kHz, deterministic broadband impulses/noise only, no tones.
"""
import math
from functools import lru_cache
import numpy as np
SR=24000
LENGTH=28800
HOP=240
FFT=1024
PHASES=(0,30,60,90,120,150,180,210)
DOUBLE_PHASES=(0,60,120,180)
GAPS=(15,20,25,30,35,40,50,60,90,120)
ISOLATED_TYPES=('single_sample','rect_2ms','rect_8ms','ramp_8ms','ramp_30ms','ramp_60ms')
AMPS=(.18,.8)
DOUBLE_AMPS=(('equal',.7,.7),('strong_weak',.7,.25),('weak_strong',.25,.7))
BASE=600*24
def need(ok,msg):
    if not ok:raise ValueError(msg)
def _pulse(kind,amp,seed):
    """A deterministic sign-random broadband noise pulse multiplied by the declared envelope.
    Clamp carrier magnitude to >=.5 so the first nonzero 60ms/.18 ramp sample survives PCM16 rounding.
    Linear ramp starts at 1/L, not at a quantized zero. Half-cos 30ms tail ends at 0.
    """
    rng=np.random.default_rng(seed);half=None
    if kind=='single_sample':env=np.ones(1,np.float64)
    elif kind.startswith('rect_'):
        n=int(kind.split('_')[1][:-2])*24;env=np.ones(n,np.float64)
    else:
        need(kind.startswith('ramp_'),'valid pulse')
        n=int(kind.split('_')[1][:-2])*24;ramp=np.arange(1,n+1,dtype=np.float64)/n
        j=np.arange(1,30*24+1,dtype=np.float64);tail=.5*(1+np.cos(np.pi*j/(30*24)))
        env=np.r_[ramp,tail];half=n//2-1
        need(env[half]==.5,'known 50 percent envelope sample')
    carrier=(rng.integers(0,2,len(env))*2-1)*rng.uniform(.5,1.,len(env))
    # Impulse is single signed full declared amplitude; noise pulses max envelope amp is the nominal bound.
    if kind=='single_sample':carrier[0]=1 if carrier[0]>0 else -1
    v=np.rint(32767*amp*env*carrier).astype(np.int16)
    need(v[0]!=0 and np.max(np.abs(v.astype(np.int32)))<=round(32767*amp)+1,'nonzero digital first sample exact; no clipping')
    return v,half
def _meta(x):
    # Compact names for the frozen forensic runner; original explicit aliases retained.
    x['family']=x['pulse_kind'] if x['kind']=='isolated' else x['kind']
    x['phase']=x['phase_samples'];x['amp']=x['amplitudes'] if 'amplitudes'in x else x['amplitude']
    x['anchors_samples']=list(x['anchor_samples'])
    x['half50_samples']=None if x['envelope_half_sample'] is None else [x['envelope_half_sample']]
    return x
def isolated_cases():
    """96 fixed isolated fixtures. Iterable (int16 PCM, metadata)."""
    idx=0
    for kind in ISOLATED_TYPES:
        for phase in PHASES:
            for amp in AMPS:
                seed=2871000+idx;idx+=1;t=BASE+phase
                p,half=_pulse(kind,amp,seed);pcm=np.zeros(LENGTH,np.int16);pcm[t:t+len(p)]=p
                actual=int(np.flatnonzero(pcm)[0]);need(actual==t,'first nonzero exact physical sample')
                anchors=[t];half_abs=None if half is None else t+half
                yield pcm,_meta(dict(case_id='iso_%03d'%idx,kind='isolated',pulse_kind=kind,phase_samples=phase,amplitude=amp,seed=seed,sample_rate=SR,samples=LENGTH,anchor_samples=anchors,anchor_ms=[a/24 for a in anchors],first_nonzero_sample=t,envelope_half_sample=half_abs,envelope_half_ms=None if half_abs is None else half_abs/24,pulse_length_samples=len(p),anchor_definition='first digitally nonzero signed PCM sample; ramp half point is envelope convention, not inferred acoustic percept'))
def double_cases():
    """120 two-attack fixtures. Nonoverlapping, independent 2ms broadband noise pulses."""
    idx=0
    for gap in GAPS:
        for phase in DOUBLE_PHASES:
            for relation,a,b in DOUBLE_AMPS:
                seed=2872000+2*idx;idx+=1;t0=BASE+phase;t1=t0+gap*24
                p,_=_pulse('rect_2ms',a,seed);q,_=_pulse('rect_2ms',b,seed+1);pcm=np.zeros(LENGTH,np.int16)
                need(t1>=t0+len(p),'separate pulse starts')
                pcm[t0:t0+len(p)]=p;pcm[t1:t1+len(q)]=q
                need(pcm[t0]!=0 and pcm[t1]!=0 and not np.any(pcm[t0+len(p):t1]),'distinct digital anchors')
                yield pcm,_meta(dict(case_id='pair_%03d'%idx,kind='double',pulse_kind='rect_2ms',phase_samples=phase,gap_ms=gap,amplitude_order=relation,amplitudes=[a,b],seeds=[seed,seed+1],sample_rate=SR,samples=LENGTH,anchor_samples=[t0,t1],anchor_ms=[t0/24,t1/24],first_nonzero_sample=t0,envelope_half_sample=None,pulse_length_samples=48,anchor_definition='each isolated 2ms pulse starts at exact first nonzero PCM sample'))
def boundary_cases():
    for k,t in enumerate((0,1,239,240,LENGTH-1)):
        seed=2873000+k;pcm=np.zeros(LENGTH,np.int16);p,_=_pulse('single_sample',.8,seed);pcm[t]=p[0]
        yield pcm,_meta(dict(case_id='boundary_%02d'%(k+1),kind='boundary',pulse_kind='single_sample',sample_rate=SR,samples=LENGTH,phase_samples=t%HOP,amplitude=.8,seed=seed,anchor_samples=[t],anchor_ms=[t/24],first_nonzero_sample=t,envelope_half_sample=None,pulse_length_samples=1,anchor_definition='first nonzero PCM sample; at exact finite track boundary'))
def all_cases(include_boundary=True):
    yield from isolated_cases();yield from double_cases()
    if include_boundary:yield from boundary_cases()
def match(ref_samples,proposal_samples,tol_samples):
    """Order-preserving one-to-one matching: maximize matched count, minimize
    total abs sample distance; lexicographic index pairs only to break exact ties.
    <=2 distinct refs; proposal times can be arbitrary unsorted integers and duplicates.
    Report sorted index pairs, residual proposal-reference, unmatched FP/FN.
    """
    refs=sorted(int(x)for x in ref_samples);props=sorted(int(x)for x in proposal_samples)
    need(len(refs)<=2 and len(set(refs))==len(refs)and tol_samples>=0,'known <=2 distinct refs and nonnegative tolerance')
    # Dynamic over proposals, keeping at most 3 reference suffix choices; no recursion proportional to P.
    # Each value: (count, cost, tuple(index pairs)); choose max count, min cost, lexicographic pairs.
    def best(a):return min(a,key=lambda v:(-v[0],v[1],v[2]))
    nr=len(refs);np_=len(props);dp=[(0,0,())for _ in range(nr+1)]
    for j,p in enumerate(props):
        cur=[(0,0,())]
        for i,r in enumerate(refs):
            candidates=[dp[i+1],cur[i]]
            d=abs(p-r)
            if d<=tol_samples:
                k,cost,z=dp[i];candidates.append((k+1,cost+d,z+((i,j),)))
            cur.append(best(candidates))
        dp=cur
    k,total,pairs=dp[-1];mi={x for x,y in pairs};mj={y for x,y in pairs}
    records=[dict(ref_index=i,proposal_index=j,ref_sample=refs[i],proposal_sample=props[j],signed_residual_samples=props[j]-refs[i],signed_residual_ms=(props[j]-refs[i])/24)for i,j in pairs]
    return dict(ref_count=nr,proposal_count=np_,matched=k,FP=np_-k,FN=nr-k,total_abs_error_samples=total,pairs=records,signed_residual_samples=[x['signed_residual_samples']for x in records],signed_residual_ms=[x['signed_residual_ms']for x in records],unmatched_ref_samples=[x for i,x in enumerate(refs)if i not in mi],unmatched_proposal_samples=[x for j,x in enumerate(props)if j not in mj])
def frame_centers(length=LENGTH,hop=HOP):
    """Exact old rounded-to-nearest center count; last center may extend beyond track."""
    need(length>0 and hop>0,'positive physical length/hop')
    return np.arange((2*length+hop)//(2*hop)+1,dtype=np.int64)*hop
def hann_weight(sample,center,N=FFT):
    """Periodic Hann: h[n]=.5−.5 cos(2πn/N), n∈[0,N).
    Frame center is aligned to n=N/2. Weight exactly 0 outside support and at n=0.
    """
    need(N>0 and N%2==0,'even periodic FFT')
    n=int(sample)-int(center)+N//2
    if not 0<n<N:return 0.
    if n==N//2:return 1.
    return .5-.5*math.cos(2*math.pi*n/N)
def hann_nonzero_support(center,N=FFT,length=None):
    """Half-open nonzero sample interval [center−N/2+1, center+N/2)."""
    need(N>0 and N%2==0,'even periodic FFT')
    a=int(center)-N//2+1;b=int(center)+N//2
    if length is not None:a=max(0,a);b=min(int(length),b)
    return a,b
def nearest_centers(sample,length=LENGTH,hop=HOP):
    c=frame_centers(length,hop);d=np.abs(c-int(sample));return tuple(int(x)for x in c[d==d.min()])
def impulse_frame_weights(sample,length=LENGTH,hop=HOP,N=FFT):
    """Exact positive periodic-Hann multiplication weights for a single digital impulse
    under zero padding. Does not infer Mel, C onset probability or true perceptual timing.
    """
    need(0<=sample<length,'physical sample in track')
    return tuple((int(c),hann_weight(sample,c,N))for c in frame_centers(length,hop)if hann_weight(sample,c,N)>0)
