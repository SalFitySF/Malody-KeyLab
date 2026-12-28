"""Train-only rollout policy and fixed 6K occupancy reserve. Standard-library only."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import sys,collections,functools,hashlib,itertools,math,random,statistics
from pathlib import Path
HOME=Path(__file__).resolve().parent
BASE=HOME.parent/'24-6K-Lane-LN-Pilot-20261228'
# Prior code is part of the frozen engineering baseline. Refuse changes.
SOURCE_SHA={'corpus.py':_private_digest('28_calibration_receipt_1'),'model.py':_private_digest('28_calibration_receipt_2'),'evaluate.py':_private_digest('28_calibration_receipt_3')}
FULL_SHA=_private_digest('28_calibration_receipt_4')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in SOURCE_SHA.items():
 if sha(BASE/n)!=h:raise ValueError('prior code bytes changed: '+n)
sys.path.insert(0,str(BASE))
from corpus import ROOT,HASHES,charts,digest
from model import Model,State,COL,BITS,LEGAL,legalize,lane_keys,hold_keys,bucket
from evaluate import Profile
class Policy:
 def __init__(self,model,a=1.,b=1.,c=0.):
  if not 0<a or not 0<b or not 0<=c<1:raise ValueError('bad calibration')
  self.m=model;self.a=a;self.b=b;self.c=c;self.prior=model.hold.prob(('all',))[1]
  self.tilt=tuple(b**(i/5) for i in range(6))
  self._p=functools.lru_cache(maxsize=8192)(self._binary)
  self._d=functools.lru_cache(maxsize=8192)(self._duration)
 def _binary(self,h):
  q=(1-self.c)*self.m.hold.prob(h)[1]+self.c*self.prior
  return self.a*q/((1-q)+self.a*q)
 def _duration(self,h):
  return tuple(x*y for x,y in zip(self.m.dur.prob(h),self.tilt))
 def probs(self,st,t,v,m):
  hs=[hold_keys(st,t,v,m,i) for i in COL[m]]
  return hs,[self._p(h) for h in hs]
 def sample(self,st,t,bp,rng):
  v=st.view(t,bp);occupied=v[7]
  cap=5-BITS[occupied]
  if cap<0:raise ValueError('state violated reserve')
  p=legalize(self.m.lane.prob(lane_keys(v)),occupied)
  m=rng.choices(range(64),weights=p,k=1)[0]
  hs,qs=self.probs(st,t,v,m)
  chosen=sample_subset(qs,cap,rng)
  return [(col,self.m.reps[rng.choices(range(6),weights=self._d(h),k=1)[0]] if chosen&(1<<i) else 0)
          for i,(col,h) in enumerate(zip(COL[m],hs))]
def subset_choices(qs,cap):
 if cap<=0:return [0],[1.]
 masks=[];weights=[]
 for m in range(1<<len(qs)):
  if m.bit_count()>cap:continue
  p=math.prod(q if m&(1<<i) else 1-q for i,q in enumerate(qs))
  masks.append(m);weights.append(p)
 if not sum(weights)>0:raise ValueError('degenerate conditional subset')
 return masks,weights
def sample_subset(qs,cap,rng):
 if cap<=0:return 0
 # Exact conditional Bernoulli sampling: an unconditional draw followed, only when
 # illegal, by a direct draw from the exact truncated distribution.
 m=sum(1<<i for i,q in enumerate(qs) if rng.random()<q)
 if m.bit_count()<=cap:return m
 masks,weights=subset_choices(qs,cap)
 return rng.choices(masks,weights=weights,k=1)[0]
def marginal(qs,cap):
 if cap>=len(qs):return qs
 masks,weights=subset_choices(qs,cap);z=sum(weights)
 return [sum(w for m,w in zip(masks,weights) if m&(1<<i))/z for i in range(len(qs))]
class Extra(Profile):
 def __init__(self):
  super().__init__();self.holds=collections.Counter();self.masks=collections.Counter()
 def update(self,t,ns,st):
  super().update(t,ns,st)
  m=sum(1<<c for c,n in ns)
  if m:self.masks[m]+=1
  self.holds.update(bucket(n) for _,n in ns if n)
 def report(self):
  p=super().report();c=self.c
  p.update(grid=c['grid'],rows=c['rows'],heads=c['heads'],ln=c['ln'],
           skipped=c['suppressed'],collisions=c['violations'],
           ln_bin_counts=[self.holds[i] for i in range(6)],
           mask_entropy=-sum(x/c['rows']*math.log2(x/c['rows']) for x in self.masks.values()) if c['rows'] else 0.,
           distinct_masks=len(self.masks),heads_per_grid=c['heads']/c['grid'])
  p['ln_bins']=list(x/c['ln'] for x in p['ln_bin_counts']) if c['ln'] else [0.]*6
  return p
def err(a,b):
 def av(x,y):return abs(x-y)
 def relative(x,y):return abs(x-y)/max(1e-8,y)
 def tv(x,y):return sum(abs(i-j) for i,j in zip(x,y))/2
 wd=lambda x:[x[k+'_per_emitted_row'] or 0 for k in ('single','double','triple','fourplus')]
 pp=[relative(a[k],b[k]) for k in ('p95_heads_in_preceding_500ms','p95_peak_hand_in_preceding_1s','p95_heads_in_preceding_4s')]
 return {'ln':av(a['ln_per_head'] or 0,b['ln_per_head'] or 0),'long_ln':av(a['ln500_per_head'] or 0,b['ln500_per_head'] or 0),
         'duration':tv(a['ln_bins'],b['ln_bins']) if bool(a['ln'])==bool(b['ln']) else 1.,
         'active':av(a['with_active_hold_per_grid_row'] or 0,b['with_active_hold_per_grid_row'] or 0),
         'width':tv(wd(a),wd(b)),'throughput':relative(a['heads_per_grid'],b['heads_per_grid']),
         'entropy':av(a['mask_entropy'],b['mask_entropy'])/6.,'pressure':statistics.fmean(pp)}
W={'ln':3.,'long_ln':2.,'duration':1.,'active':1.,'width':1.,'throughput':1.,'entropy':.3,'pressure':.3}
def score(e):return sum(e[k]*w for k,w in W.items())
def summarize(pred,ref):
 def report_all(ps):return {g:p.report() for g,p in ps.items()}
 a,b=report_all(pred),report_all(ref);errs={g:err(a[g],b[g]) for g in b}
 def mean(d,k):return statistics.fmean(x[k] for x in d.values())
 def macro(ps):
  result={}
  for k in next(iter(ps.values())):
   vals=[p[k] for p in ps.values() if p[k] is not None]
   if not vals:result[k]=None
   elif isinstance(vals[0],list):result[k]=[statistics.fmean(y[i] for y in vals) for i in range(len(vals[0]))]
   else:result[k]=statistics.fmean(vals)
  return result
 ma,mb=macro(a),macro(b)
 lr=ma['ln_per_head']/mb['ln_per_head'];dr=ma['ln500_per_head']/mb['ln500_per_head']
 skip=sum(x['skipped'] for x in a.values());collision=sum(x['collisions'] for x in a.values())
 return {'score':statistics.fmean(score(e) for e in errs.values()),
         'gate':not skip and not collision and .75<lr<1.25 and .6<dr<1.5,
         'ratio':{'ln':lr,'long_ln':dr},'counts':{'groups':len(b),'grid':sum(x['grid'] for x in b.values()),'skipped':skip,'collisions':collision,
         'generated_heads':sum(x['heads'] for x in a.values()),'reference_heads':sum(x['heads'] for x in b.values())},
         'errors':{k:mean(errs,k) for k in W},'ref_macro':mb,'sample_macro':ma,
         'per_group_errors':errs}
def refs(data):
 ps={}
 for r,rows in data:
  p=ps.setdefault(r['song_group'],Extra());p.reset();st=State()
  for t,bp,notes in rows:p.update(t,notes,st);st.advance(t,notes)
 return ps
def rollout(data,policy,ref,trial_offset=0):
 ps={}
 for r,rows in data:
  p=ps.setdefault(r['song_group'],Extra());p.reset();st=State()
  rng=random.Random(int(r['chart_sha256'][:16],16)^671926^trial_offset)
  for t,bp,notes in rows:
   generated=policy.sample(st,t,bp,rng);p.update(t,generated,st);st.advance(t,generated)
   if isinstance(policy,Policy) and BITS[st.occupied(t)]>5:raise ValueError('reserve broken')
 return summarize(ps,ref)
def teacher(data,m,policy):
 """Teacher-forced LN head marginal and bucket scores. A real 6-held row is impossible under
 the policy, so report reserve-affected rows and capped likelihood separately, not clip history."""
 groups={}
 for r,rows in data:
  p=groups.setdefault(r['song_group'],collections.Counter());st=State()
  for t,bp,notes in rows:
   v=st.view(t,bp);oc=v[7];mask=sum(1<<c for c,n in notes)
   hs,qs=policy.probs(st,t,v,mask);cap=5-BITS[oc]
   if cap<sum(n>0 for c,n in notes):p['reserve_excluded_true_rows']+=1
   ys=marginal(qs,max(0,cap))
   for (c,n),h,q in zip(notes,hs,ys):
    y=n>0;old=m.hold.prob(h)[1]
    p['heads']+=1;p['ln']+=int(y)
    p['baseline_nll']-=math.log2(old if y else 1-old)
    pp=q if y else 1-q
    p['cal_nll_capped']-=math.log2(max(pp,1e-9));p['impossible_marginal']+=int(not pp)
    if n:
     z=policy._duration(h);p['new_dur_nll']-=math.log2(z[bucket(n)]/sum(z))
     p['old_dur_nll']-=math.log2(m.dur.prob(h)[bucket(n)])
   st.advance(t,notes)
 return {'groups':len(groups),'reserve_excluded_true_rows':sum(p['reserve_excluded_true_rows'] for p in groups.values()),'impossible_marginal':sum(p['impossible_marginal'] for p in groups.values()),
  'bits':{k:statistics.fmean(p[k]/p['heads' if 'dur' not in k else 'ln'] for p in groups.values() if p['heads' if 'dur' not in k else 'ln']) for k in ('baseline_nll','cal_nll_capped','new_dur_nll','old_dur_nll')},
  'zero_probability_note':'For descriptive marginal NLL, exact zeros from reserve are capped at 1e-9; this cannot hide true impossible rows.'}
