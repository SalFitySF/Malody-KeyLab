"""Pure nonmusic causal physical confirmation. No C import, no model, no media IO."""
import math
import numpy as np
from scipy.signal import lfilter
SR=24000;HOP=240;SCALES=(24,60,120,240);HALF=512;MAX_SHIFT=1200
TH=.45;EPS=1e-6;CF_MIN_DROP=.15
# RMS amplitude floors in fraction of signed PCM full scale: generic conservative physics, not trained.
FLOORS=np.array([[.003,.003,.0025,.002], [.0012,.001,.0009,.0007], [.0015,.0012,.001,.0008], [.0015,.0012,.001,.0008]],np.float64)
BASE_START=-240*24;BASE_END=-200*24;PAST_START=-195*24;CHECK_END=200*24
CONTEXT_LEFT=260*24;CONTEXT_RIGHT=210*24;NEIGHBOR=100*24

def need(v,s):
    if not v:raise ValueError(s)
def span(t,a,b):return slice(t+a,t+b)
def rms(x,n):
    """Strictly causal: value k covers sample max(0,k-n+1) through k, zero initial padding."""
    x=np.asarray(x,np.float64);z=np.r_[0.,np.cumsum(x*x)];end=np.arange(1,len(x)+1);a=np.maximum(0,end-int(n))
    return np.sqrt(np.maximum(0.,z[end]-z[a])/n)
def bands(x):
    """Causal one-pole residual decomposition. These are broad physics evidence, not source IDs."""
    x=np.asarray(x,np.float64)
    a=math.exp(-1/(SR*.002));b=math.exp(-1/(SR*.00020))
    lo=lfilter([1-a],[1,-a],x);fast=lfilter([1-b],[1,-b],x)
    return np.stack([x,lo,fast-lo,x-fast],axis=0)
def evidence(x):
    sig=bands(x);return sig,np.array([[rms(y,n)for n in SCALES]for y in sig],np.float64)
def robust(x):
    med=np.median(x,axis=-1);mad=1.4826*np.median(np.abs(x-med[...,None]),axis=-1);return med,mad
def runs(mask,merge_gap=0):
    y=np.r_[False,np.asarray(mask,bool),False].astype(np.int8);a=np.flatnonzero(np.diff(y)==1);b=np.flatnonzero(np.diff(y)==-1);out=[]
    for l,u in zip(a,b):
        l=int(l);u=int(u)
        if out and l-out[-1][1]<=merge_gap:out[-1]=(out[-1][0],u)
        else:out.append((l,u))
    return out

def physical(pcm,t,prev,next):
    """No reference clock, family, or score. Integer samples. Return proposal only when unique, quiet and causal."""
    n=len(pcm);t=int(t);o={'original_sample':t,'proposed_sample':None,'reason':None}
    def fail(s):o['reason']=s;return o
    if t<CONTEXT_LEFT or t+CONTEXT_RIGHT>=n:return fail('missing_full_context')
    if (prev is not None and t-prev<NEIGHBOR)or(next is not None and next-t<NEIGHBOR):return fail('old_candidate_neighbor')
    a=t-CONTEXT_LEFT;b=t+CONTEXT_RIGHT+1;zero=CONTEXT_LEFT
    x=np.asarray(pcm[a:b],np.float64)/32768.;sig,en=evidence(x)
    base=span(zero,BASE_START,BASE_END);med,mad=robust(en[:,:,base]);threshold=np.maximum(FLOORS,np.maximum(4*med,med+6*mad))
    absmed,absmad=robust(np.abs(x[base]));sample_gate=max(.003,4*float(absmed),float(absmed)+6*float(absmad))
    o.update(raw_1ms_baseline=float(med[0,0]),raw_10ms_baseline=float(med[0,3]),sample_residual_gate=sample_gate,thresholds=threshold.tolist())
    # Absolute low background guard and all bands/scales independent current/past evidence.
    if med[0,3]>.004:return fail('background_not_quiet')
    prior=span(zero,PAST_START,HALF)
    o['prior_evidence_max_ratio']=float(np.max(en[:,:,prior]/threshold[:,:,None]));o['prior_raw10_peak']=float(np.max(en[0,3,prior]))
    if o['prior_evidence_max_ratio']>=1 or np.any(np.abs(x[prior])>=sample_gate):return fail('current_or_history_has_independent_edge')
    # Search the entire fixed context for a single short physical run, not the largest arbitrary future peak.
    start=zero+PAST_START;end=zero+CHECK_END
    rr=[(l+start,u+start)for l,u in runs(en[0,0,start:end]>=threshold[0,0],merge_gap=24)]
    o['raw_active_runs_relative']=[[l-zero,u-zero]for l,u in rr]
    if len(rr)!=1:return fail('no_unique_raw_run')
    l,u=rr[0];peak=float(np.max(en[0,0,l:u]));o['raw_active_peak']=peak
    if l-zero<HALF or l-zero>MAX_SHIFT+max(SCALES):return fail('raw_run_outside_future_window')
    if u-l>20*24 or u+10*24>end:return fail('sustained_or_no_return_context')
    if peak<max(.025,10*float(med[0,0])):return fail('weak_indistinct_attack')
    if float(np.max(en[0,0,u:u+10*24]))>=threshold[0,0]:return fail('no_quiet_return')
    # Cumulative energy threshold crossing is not the physical edge. Backtrack *at most* one 1ms accumulation window to the first actual residual sample.
    lo=max(zero+HALF,l-SCALES[0]+1);hits=np.flatnonzero(np.abs(x[lo:l+1])>=sample_gate)
    if not len(hits):return fail('no_sample_front_edge')
    front=lo+int(hits[0]);delta=front-zero;o.update(front_relative_sample=delta,first_raw_detection_relative=l-zero,front_uncertainty_interval_relative=[lo-zero,l-zero])
    if not(HALF<=delta<=MAX_SHIFT):return fail('outside_allowed_positive_move')
    # Confirm independent trailing RMS scales without pretending each detection time is the edge.
    td=[]
    for k,w in enumerate(SCALES):
        q=np.flatnonzero(en[0,k,front:front+w]>=threshold[0,k])
        if not len(q):return fail('missing_cross_scale_confirmation')
        td.append(int(q[0]))
    o['causal_detection_lag_samples_by_scale']=td
    # Two residual bands agree with the same physical edge. No source classification.
    bc=[]
    for k in range(1,4):
        q=np.flatnonzero(en[k,1,front:front+5*24]>=threshold[k,1]);bc.append(None if not len(q)else int(q[0]))
    o['causal_band_lag_samples']=bc
    if sum(q is not None for q in bc)<2:return fail('missing_cross_band_confirmation')
    # No second active evidence run in another scale inside the successor window (e.g. weak re-entry, echo).
    for k in range(1,4):
        alt=[(i+start,j+start)for i,j in runs(en[0,k,start:end]>=threshold[0,k],merge_gap=24)]
        if len(alt)!=1:return fail('competing_energy_in_other_scale')
        if alt[0][0]<front or alt[0][1]>u+max(SCALES):return fail('inconsistent_energy_extent')
    o['reason']='physical_unique_offer';o['proposed_sample']=t+delta;return o

def surrogate_pair(pcm,t):
    """Preserve the real current centered Hann support, then two low-background continuations. Neither replaces candidate data."""
    t=int(t);cut=t+HALF
    need(t>=CONTEXT_LEFT and t+CONTEXT_RIGHT<len(pcm)and pcm.ndim==1,'full context surrogate')
    s=np.array(pcm,copy=True);q=np.array(pcm,copy=True);s[cut:]=0
    history=pcm[t-240*24:t-200*24];need(len(history)==40*24,'fixed earlier background segment')
    q[cut:]=np.resize(history,len(q)-cut)
    need(np.array_equal(s[:cut],pcm[:cut])and np.array_equal(q[:cut],pcm[:cut]),'exact unchanged physical prefix')
    return s,q

def counter_ok(p,p_cf,current_errors,rest_errors):
    """Joint E+BG group replacement at fixed C row; both physically distinct surrogates must agree."""
    return len(p_cf)==len(current_errors)==len(rest_errors)==2 and p>=TH and all(math.isfinite(float(x))for x in [p,*p_cf,*current_errors,*rest_errors]) and all(0<=z<TH and p-z>=CF_MIN_DROP for z in p_cf) and all(0<=z<=EPS for z in [*current_errors,*rest_errors])

def ordinary_energy(pcm,t):
    """Naive local energy peak baseline (not fitted); max causal 1ms RMS in +/-50ms, no causality guard."""
    t=int(t);a=max(0,t-51*24);b=min(len(pcm),t+50*24+1);x=np.asarray(pcm[a:b],np.float64)/32768.;e=rms(x,24);l=max(0,t-50*24-a)
    if not len(e[l:])or np.max(e[l:])<.003:return t
    return a+l+int(np.argmax(e[l:]))

def apply_locked(old,offers,n):
    """No moving/deleting/reordering original IDs; revert both moved participants in a spacing conflict. No filling."""
    old=np.array(old,dtype=np.int64);new=np.array(offers,dtype=np.int64)
    need(old.ndim==new.ndim==1 and len(old)==len(new)and np.all((old>=0)&(old<n))and np.all(np.diff(old)>=3*HOP),'original frozen event geometry')
    new[(new<0)|(new>=n)]=old[(new<0)|(new>=n)]
    while len(new)>1:
        bad=np.flatnonzero(np.diff(new)<3*HOP)
        if not len(bad):break
        ix=np.unique(np.r_[bad,bad+1]);m=ix[new[ix]!=old[ix]];need(len(m)>0,'original collision impossible');new[m]=old[m]
    need(len(new)==len(old)and np.all(np.diff(new)>=3*HOP),'preserve all old IDs, order and min spacing')
    return new
