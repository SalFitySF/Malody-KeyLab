"""Static artificial nonmusic broadband clock controls. No file read/write or models.
PCM16 24kHz, 2.4s; all sounds are signed impulsive or random broadband noise.
"""
import itertools,math
import numpy as np
SR=24000
N=57600
BASE=24000
PHASES=(0,30,60,90,120,150,180,210)
SHAPES=('bipolar_spike','exp_decay_3ms','exp_decay_7ms','tapered_notch_5ms')
AMPS=(.22,.72)
BACKGROUNDS=('silence','verylow_stationary')
CONTROL_FAMILIES=('strong_doublet','weak_reentry','echo_samewave','sustained_AM','slow_ramp','slow_fade','quiet_background','silence')
def need(v,s):
    if not v:raise ValueError(s)
def _noise(rng,n):
    # Nonzero random independent signs and broad amplitude support; no pitched oscillator.
    return (2*rng.integers(0,2,size=n)-1)*rng.uniform(.35,1.,size=n)
def _background(kind,seed):
    if kind=='silence':return np.zeros(N,np.int32)
    need(kind=='verylow_stationary','declared fixed background')
    return np.rint(_noise(np.random.default_rng(seed),N)*24).astype(np.int32)
def _attack(shape,amp,seed):
    rng=np.random.default_rng(seed)
    if shape=='bipolar_spike':
        sign=1 if rng.integers(0,2) else -1
        z=np.array([sign,-sign*.83],dtype=np.float64)
    elif shape in ('exp_decay_3ms','exp_decay_7ms'):
        n=(3 if shape=='exp_decay_3ms'else 7)*24
        z=_noise(rng,n)*np.exp(-4*np.arange(n,dtype=np.float64)/n)
    elif shape=='tapered_notch_5ms':
        n=120;env=np.linspace(1.,.15,n);env[32:44]*=.02
        z=_noise(rng,n)*env
    else:raise ValueError('unknown hard shape')
    v=np.rint(z*32767*amp).astype(np.int32)
    need(v[0]!=0 and len(v)<=7*24,'hard first digital added sample')
    return v
def _add(raw,t,v):
    need(0<=t and t+len(v)<=N,'attack wholly inside physical track')
    raw[t:t+len(v)]+=v
def _pcm(raw):
    need(raw.shape==(N,)and np.max(np.abs(raw))<=32767,'no clipping')
    return raw.astype(np.int16)
def _meta(cid,family,phase,amp,anchors,control=False,truth='exact',pair_id=None,prefix_sample=None,**extra):
    anchors=list(map(int,anchors))
    need(anchors==sorted(set(anchors)) and all(0<=x<N for x in anchors),'exact distinct ordered anchor indices')
    need(truth in ('exact','unknown') and (truth=='exact' or not anchors),'unknown no fabricated anchors')
    return dict(case_id=cid,family=family,is_control=bool(control),anchors_samples=anchors,phase_samples=int(phase),amp=amp,pair_id=pair_id,prefix_sample=prefix_sample,truth_kind=truth,sample_rate=SR,samples=N,**extra)
def isolated_cases():
    idx=0
    for shape,phase,amp,bg in itertools.product(SHAPES,PHASES,AMPS,BACKGROUNDS):
        idx+=1;bgseed=28910000+2*idx;aseed=bgseed+1;t=BASE+phase
        baseline=_background(bg,bgseed);raw=baseline.copy();pulse=_attack(shape,amp,aseed);_add(raw,t,pulse)
        need(int(np.flatnonzero(raw-baseline)[0])==t,'first added digital anchor exact in background')
        m=_meta('hard_%03d'%idx,shape,phase,amp,[t],background=bg,background_seed=bgseed,attack_seed=aseed,attack_length_samples=len(pulse),anchor_definition='first nonzero added PCM sample vs fixed shared background')
        yield _pcm(raw),m
def same_prefix_cases():
    """16 groups × early/late with identical prefix, attack carrier, amplitude and background.
    prefix_sample is exactly the first earlier attack sample; equality holds [0,prefix_sample).
    """
    for k in range(16):
        phase=PHASES[k%8];shape=SHAPES[k%4];amp=AMPS[(k//4)%2];bg=BACKGROUNDS[(k//8)%2]
        gap=(15,20,25,30,35)[k%5];t=BASE+phase;bgseed=28920000+2*k;aseed=bgseed+1;b=_background(bg,bgseed);pulse=_attack(shape,amp,aseed)
        for variant,anchor in (('early',t),('late',t+gap*24)):
            raw=b.copy();_add(raw,anchor,pulse);need(np.flatnonzero(raw-b)[0]==anchor,'pair exact digital anchor')
            yield _pcm(raw),_meta('prefix_%02d_%s'%(k+1,variant),'same_prefix_'+shape,phase,amp,[anchor],pair_id='pair_%02d'%(k+1),prefix_sample=t,variant=variant,true_shift_ms=gap,background=bg,background_seed=bgseed,attack_seed=aseed,attack_length_samples=len(pulse),anchor_definition='first nonzero added PCM sample; paired identical prefix')
def control_cases():
    """16 controls per each of eight diagnostic families; exact hard attacks only for distinct drops.
    UNKNOWN means no physical hard-anchor truth and no shifts authorized.
    """
    idx=0
    for fam in CONTROL_FAMILIES:
        for k in range(16):
            idx+=1;phase=PHASES[k%8];variant=k//8;t=BASE+phase;seed=28930000+4*idx
            rng=np.random.default_rng(seed);bg='silence' if variant==0 else 'verylow_stationary';raw=_background(bg,seed+1)
            anchors=[];truth='unknown';amp=None;extra={}
            if fam in ('strong_doublet','weak_reentry'):
                gaps=(15,20,25,35,45,60,90,120)if fam=='strong_doublet'else(10,15,20,30,50,70,100,150)
                gap=gaps[k%8];amp=[.70,.68]if fam=='strong_doublet' else ([.70,.17]if variant==0 else [.16,.72])
                # Two short broadband decays with an explicit gap (valid distinct attacks).
                p=_attack('exp_decay_3ms',amp[0],seed+2);q=_attack('exp_decay_3ms',amp[1],seed+3)
                t1=t+gap*24;need(t+len(p)<t1,'distinct physical drops with silence in the added waveform')
                _add(raw,t,p);_add(raw,t1,q)
                anchors=[t,t1];truth='exact';extra=dict(gap_ms=gap,amplitude_order=('strong_weak'if amp[0]>amp[1]else'weak_strong'),attack_seeds=[seed+2,seed+3])
            elif fam=='echo_samewave':
                gap=(18,24,35,50,70,90,110,140)[k%8];amp=[.68,.24 if variant==0 else .36]
                p=_attack('exp_decay_7ms',amp[0],seed+2);q=np.rint(p*amp[1]/amp[0]).astype(np.int32)
                _add(raw,t,p);_add(raw,t+gap*24,q)
                # Same exact wave delayed: echo not an independent true attack label.
                extra=dict(gap_ms=gap,unknown_reason='delayed identical broadband waveform, echo role uncertain')
            elif fam=='sustained_AM':
                amp=.50 if variant==0 else .25;n=1100*24;s=700*24+phase
                x=np.arange(n,dtype=np.float64)/SR;carrier=_noise(rng,n)
                # Smooth amplitude modulation of noise (not a pitched signal), periodic envelope only.
                mod=.54+.36*np.cos(2*np.pi*(2.3 if variant==0 else 3.7)*x)
                ramp=np.minimum(1.,np.arange(1,n+1)/(180*24));end=np.minimum(1.,np.arange(n,0,-1)/(180*24))
                v=np.rint(carrier*mod*ramp*end*32767*amp).astype(np.int32);_add(raw,s,v)
                extra=dict(unknown_reason='continuous amplitude-modulated broadband; no discrete hard attack reference')
            elif fam in ('slow_ramp','slow_fade'):
                amp=.65 if variant==0 else .42;n=1000*24;s=720*24+phase
                x=np.arange(1,n+1)/n;carrier=_noise(rng,n)
                if fam=='slow_ramp':env=np.minimum(1.,x/(.48 if variant==0 else .65))*np.minimum(1.,(1-x)/.18)
                else:env=np.minimum(1.,x/.30)*np.power(1-x,1.8 if variant==0 else 2.5)
                _add(raw,s,np.rint(carrier*env*32767*amp).astype(np.int32))
                extra=dict(unknown_reason='smooth uncertain broadband envelope, no exact hard onset target')
            elif fam=='quiet_background':
                amp=.0025 if variant==0 else .005
                raw=np.rint(_noise(rng,N)*32767*amp).astype(np.int32)
                extra=dict(unknown_reason='stationary quiet broadband only')
            elif fam=='silence':
                amp=0.;raw=np.zeros(N,np.int32);truth='exact'
                extra=dict(known_no_added_attack=True)
            else:raise ValueError('unknown control')
            yield _pcm(raw),_meta('ctrl_%03d'%idx,fam,phase,amp,anchors,control=True,truth=truth,background=bg,seed=seed,requires_zero_shift=True,**extra)
def all_cases():
    yield from isolated_cases();yield from same_prefix_cases();yield from control_cases()
def match(ref_samples,proposal_samples,tol_samples):
    """Discrete one-to-one monotone maximum-cardinality then minimum abs error.
    Input iterable integer sample indices; reordered ascending stable, returns sorted
    and original indices. Empty refs/props and finite arbitrary (small) sets supported.
    """
    def ordered(x):
        arr=[]
        for i,t in enumerate(x):
            need(math.isfinite(float(t))and int(t)==t,'integer finite sample clock')
            arr.append((int(t),i))
        return sorted(arr,key=lambda q:(q[0],q[1]))
    refs=ordered(ref_samples);props=ordered(proposal_samples)
    need(math.isfinite(float(tol_samples))and tol_samples>=0,'finite nonnegative tolerance')
    need(len({x for x,i in refs})==len(refs),'distinct reference anchors')
    # Lexicographic tertiary tie only; no candidate used twice.
    best=lambda vs:min(vs,key=lambda v:(-v[0],v[1],v[2]))
    nr=len(refs);dp=[(0,0,())for _ in range(nr+1)]
    for p,(pv,pi) in enumerate(props):
        curr=[(0,0,())]
        for i,(rv,ri)in enumerate(refs):
            opts=[dp[i+1],curr[i]];d=abs(pv-rv)
            if d<=tol_samples:
                k,c,v=dp[i];opts.append((k+1,c+d,v+((i,p),)))
            curr.append(best(opts))
        dp=curr
    k,c,v=dp[-1];ir={i for i,p in v};ip={p for i,p in v};out=[]
    for i,p in v:
        rv,ri=refs[i];pv,pi=props[p];delta=pv-rv
        out.append(dict(ref_index=i,proposal_index=p,ref_input_index=ri,proposal_input_index=pi,ref_sample=rv,proposal_sample=pv,signed_residual_samples=delta,signed_residual_ms=delta/24))
    return dict(ref_count=len(refs),proposal_count=len(props),matched=k,FP=len(props)-k,FN=len(refs)-k,total_abs_error_samples=c,pairs=out,signed_residual_samples=[q['signed_residual_samples']for q in out],signed_residual_ms=[q['signed_residual_ms']for q in out],unmatched_ref_samples=[v for i,(v,j)in enumerate(refs)if i not in ir],unmatched_proposal_samples=[v for i,(v,j)in enumerate(props)if i not in ip])
