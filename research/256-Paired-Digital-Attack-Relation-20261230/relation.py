"""Fixed nonmusical two-candidate causal relation counterexamples. No audio exported."""
import numpy as np
from scipy import signal,stats
SR=24000
SEED=25620261230;N=64
FAMILIES=('exact_repeat_echo','same_colour_filtered','mixed_background','weak_middle','sustain_modulation','alternating_colour')
FEATURES=('gap_ms','log_energy_ratio','spectral_cosine_distance','wave_cosine_distance','innovation_fraction','spectral_flux_second','change_bands_second','pre_energy_fraction')
def need(v,m):
 if not v:raise ValueError(m)
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=float)**2)))
def unit(x):return x/max(rms(x),1e-20)
def burst(rng,colour=0):
 # Independent short stochastic impacts, not a score, pitched sequence or music.
 n=480;t=np.arange(n)/SR;w=rng.normal(size=n)
 k=np.array([.25,.5,.25]);x=signal.lfilter(k,[1],w)if colour==0 else signal.lfilter([1,-.8],[1],w)
 return unit(x*np.exp(-t/.004)*np.minimum(1,t/.0005))
def add(x,y,i,gain):x[i:i+len(y)]+=gain*y
def local(x,i):return x[i-240:i+480]
def eq_second(y,z,i):
 # Match realized candidate-local energy exactly, without changing time/shape.
 v=local(y,i);w=local(z,i);need(rms(w)>0,'nonzero local comparison')
 if np.array_equal(v,w):return
 z[i-240:i+480]=w*(rms(v)/rms(w))
def sample(fam,j):
 # Each pair shares candidate clocks, initial sound, energy ratio, background.
 # "repeat"/"other" are construction relations, not author choices or chart labels.
 rng=np.random.default_rng(np.random.SeedSequence([SEED,FAMILIES.index(fam),j]))
 n=12000;i=3200;gap=int(rng.integers(50,111))*24;k=i+gap;tm=[i,k];x=np.zeros(n);p=burst(rng,0);q=burst(rng,0);gain=float(rng.uniform(.32,.85));background=np.zeros(n)
 if fam in ('mixed_background','weak_middle','sustain_modulation'):
  w=rng.normal(size=n);background=.08*unit(signal.lfilter([.1],[1,-.9],w))
  # A stationary nonmusical multisine resonator, not a melody.
  t=np.arange(n)/SR
  background+=.04*sum(np.sin(2*np.pi*v*t+float(rng.uniform(0,6.28)))for v in (277,413,619,971))
 if fam=='weak_middle':
  gain=.045;tm.append(k+gap)
 x+=background;add(x,p,i,1.)
 if fam=='weak_middle':add(x,p,tm[-1],.8)
 y=x.copy();z=x.copy()
 # True new action: independent onset. Alternate colour deliberately varies
 # local timbre; same-colour repeat ranges from similar to independently noisy.
 if fam=='exact_repeat_echo':
  add(y,p,k,gain);add(z,p,k,gain)
 elif fam=='same_colour_filtered':
  # true re-excitation varies excitation; reflection of first uses FIR coloration.
  h=np.array([.7,.2,.1]);r=unit(signal.lfilter(h,[1],p));v=unit(.85*p+.35*q)
  add(y,v,k,gain);add(z,r,k,gain)
 elif fam in ('mixed_background','weak_middle'):
  v=unit(.7*p+.55*q);r=unit(signal.lfilter([.7,.2,.1],[1],p))
  add(y,v,k,gain);add(z,r,k,gain)
 elif fam=='alternating_colour':
  v=burst(rng,1);r=unit(signal.lfilter([.8,.2],[1],p))
  add(y,v,k,gain);add(z,r,k,gain)
 else:
  # A separate pulse vs an amplitude modulation of an already sustained field.
  # No new excitation in z. Modulation may look like novelty.
  add(y,q,k,gain)
  env=np.exp(-np.arange(480)/96.)*np.minimum(1,np.arange(480)/8.)
  mod=env*background[k:k+480]
  add(z,unit(mod),k,gain)
 eq_second(y,z,k)
 return y,z,tm
def spec(x):
 return np.abs(np.fft.rfft(x*np.hanning(len(x))))+1e-12
def cosine(a,b):return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-24))
def features(x,tm):
 i,j=tm[:2];a=local(x,i);b=local(x,j);aa=a[240:];bb=b[240:]
 A=spec(aa);B=spec(bb)
 # Wave fit small lag captures repeat/echo similarity, not causal identifiability.
 # Max signed magnitude correlation, then squared residual after best gain.
 vals=[]
 for lag in range(-24,25):
  p=np.roll(aa,lag);vals.append(abs(cosine(p,bb)))
 w=max(vals)
 bn=unit(b);P=spec(bn[:240]);Q=spec(bn[240:480]);ratio=np.log((Q+1e-10)/(P+1e-10));f=float(np.mean(np.maximum(ratio,0)))
 band=np.array([np.mean(z)for z in np.array_split(ratio,8)])
 return dict(gap_ms=(j-i)/24.,log_energy_ratio=np.log((rms(b)+1e-20)/(rms(a)+1e-20)),spectral_cosine_distance=1-cosine(np.log1p(A/max(A.mean(),1e-20)),np.log1p(B/max(B.mean(),1e-20))),wave_cosine_distance=1-w,innovation_fraction=max(0.,1-w*w),spectral_flux_second=f,change_bands_second=float(np.sum(band>.4)),pre_energy_fraction=rms(b[:240])/max(rms(b),1e-20))
def compare(a,b):
 # Predeclared new attack direction high; descriptive paired dominance and
 # unpaired AUC only; no fitting, selection, or class threshold.
 a=np.array(a);b=np.array(b);v=a-b;ties=np.isclose(a,b,atol=1e-10,rtol=1e-9)
 r=stats.rankdata(np.r_[a,b]);auc=(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
 return dict(paired_high=float(np.mean((v>0)&~ties)+.5*np.mean(ties)),auc=float(auc),tie=int(np.sum(ties)),median_new=float(np.median(a)),median_other=float(np.median(b)),new_range=[float(np.min(a)),float(np.max(a))],other_range=[float(np.min(b)),float(np.max(b))])
def execute():
 result={};inv={};energy=[];exact=0
 for f in FAMILIES:
  L=[];R=[];err=0.;gerr=0.;quant=0
  for j in range(N):
   a,b,tm=sample(f,j);L.append(features(a,tm));R.append(features(b,tm));energy.append(abs(20*np.log10(rms(local(a,tm[1]))/rms(local(b,tm[1])))))
   if np.array_equal(a,b):exact+=1
   z=np.pad(a,(777,0))*1.7;c=features(z,[i+777 for i in tm])
   for v in FEATURES:
    err=max(err,abs(c[v]-L[-1][v]))
   gerr=max(gerr,abs(L[-1]['gap_ms']-R[-1]['gap_ms']))
  result[f]=dict(n=N,features={v:compare([q[v]for q in L],[q[v]for q in R])for v in FEATURES},max_control_gap_error=gerr)
  inv[f]=err
 return dict(seed=SEED,pairs=len(FAMILIES)*N,cases=2*len(FAMILIES)*N,exact_waveform_identical_pairs=exact,matched_local_energy_max_abs_db=max(energy),offset_and_level_max_feature_error=inv,results=result,causal_relation_only_not_author_or_physical_source_classification=True,no_threshold_fit=True,no_music_no_audio_output=True)
