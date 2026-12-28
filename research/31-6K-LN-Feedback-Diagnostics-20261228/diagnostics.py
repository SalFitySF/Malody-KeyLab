"""Causal 6K CPU diagnostic: one-feature intervention, matched re-fit, joint release."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,math,random,hashlib,csv,io,json,statistics
HOME=Path(__file__).resolve().parent
CAL=HOME.parent/'28-6K-LN-Rollout-Calibration-20261228'
if hashlib.sha256((CAL/'calibration.py').read_bytes()).hexdigest()!=_private_digest('31_diagnostics_receipt_1'):raise ValueError('prior helper changed')
sys.path.insert(0,str(CAL))
from calibration import *
from model import Table
FIT_SHA=_private_digest('31_diagnostics_receipt_2')
# Older imported HOME points to 28; use the explicit local folder instead.
HERE=Path(__file__).resolve().parent
FIT=HERE.parent/'28-6K-LN-Rollout-Calibration-20261228'/'fit_weights.json.gz'
def group_split():
 raw=(ROOT/'23-Evening-Split-20261228'/'train.csv').read_bytes()
 if digest(raw)!=HASHES['train']:raise ValueError('train SHA changed')
 rows=[r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))) if (r['status'],r['mode'],r['keys'],r['specialstyle'])==('ordinary_candidate','3','6','0')]
 if any(r['problem'] or r['special_hint'] or r['split']!='train' for r in rows):raise ValueError('contamination')
 gs={r['song_group'] for r in rows}
 if (len(rows),len(gs))!=(263,108):raise ValueError('wrong input counts')
 chosen=set(sorted(gs,key=lambda g:hashlib.sha256(('ln-rollout-20261228-v1:'+g).encode()).hexdigest())[:27])
 f=[r for r in rows if r['song_group'] not in chosen];c=[r for r in rows if r['song_group'] in chosen]
 if (len(f),len(c))!=(191,72):raise ValueError('internal group counts changed')
 for k in ('pack_sha256','chart_sha256','audio_sha256','event_sha256'):
  if {r[k] for r in f if r[k]}&{r[k] for r in c if r[k]}:raise ValueError('identity crossover '+k)
 return f,c
def set_ls(v,ls):return v[:9]+(ls,)+v[10:]
def hkey(st,t,v,m,c,freeze=None):
 return hold_keys(st,t,set_ls(v,freeze) if freeze is not None else v,m,c)
def refit_no_ratio(full,fit_rows):
 out=Model();out.lane=full.lane; # exact same trained lane model
 for r,rows in charts(fit_rows):
  st=State();out.summary['charts']+=1
  for t,bp,ns in rows:
   v=st.view(t,bp);m=sum(1<<c for c,n in ns);out.summary['rows']+=1
   for c,n in ns:
    k=hkey(st,t,v,m,c,2);out.hold.add(k,int(n>0));out.summary['heads']+=1
    if n:
     i=bucket(n);out.dur.add(k,i);out.hists[i][n]+=1;out.summary['ln_heads']+=1
   st.advance(t,ns)
 out.finish()
 if out.reps!=full.reps or dict(out.summary)!=dict(full.summary):raise ValueError('matched cohort mismatch')
 return out
def draw(w,rng):
 if not sum(w)>0:raise ValueError('no admissible outcome')
 return rng.choices(range(len(w)),weights=w,k=1)[0]
def first_safe_product(weights,safe,rng):
 """Exactly sample a product of per-lane categorical outcomes conditioned on >=1 safe.
 State space is tiny (7 states per head) and first-safe decomposition is O(6*7)."""
 if len(weights)!=len(safe):raise ValueError('shape')
 positives=[sum(w for w,b in zip(ws,ss) if b)/sum(ws) for ws,ss in zip(weights,safe)]
 fail=1.;first=[]
 for p in positives:
  first.append(fail*p);fail*=1-p
 j=draw(first,rng);out=[]
 for i,(ws,ss) in enumerate(zip(weights,safe)):
  out.append(draw([w*(int(not b) if i<j else int(b) if i==j else 1) for w,b in zip(ws,ss)],rng))
 return out
def draw_joint(st,t,next_t,cols,weights,reps,rng,guard):
 ds=(0,*reps)
 if len(cols)!=len(weights):raise ValueError('incompatible')
 if next_t is not None and next_t<=t:raise ValueError('candidate clock')
 if len(cols)!=len(set(cols)) or any(st.ends[c]>t for c in cols):raise ValueError('invalid lane draw')
 # Prior holds and current head choices leave no guaranteed free lane at next candidate?
 if guard and next_t is not None:
  cs=set(cols)
  if all(st.ends[c]>next_t or c in cs for c in range(6)):
   safe=[[d<=next_t-t for d in ds] for c in cols]
   indexes=first_safe_product(weights,safe,rng)
   return [(c,ds[i]) for c,i in zip(cols,indexes)],True
 indexes=[draw(ws,rng) for ws in weights]
 return [(c,ds[i]) for c,i in zip(cols,indexes)],False
class Decoder:
 def __init__(self,m,freeze=None,guard=False):
  self.m=m;self.freeze=freeze;self.guard=guard;self.guard_rows=0
 @lru_cache(maxsize=8192)
 def weights(self,k):
  q=self.m.hold.prob(k)[1];u=self.m.dur.prob(k)
  return (1-q,)+tuple(q*x for x in u)
 def sample(self,st,t,bp,next_t,rng):
  v=st.view(t,bp);occ=v[7]
  if not LEGAL[occ]:
   if self.guard:raise ValueError('previous joint guard failed')
   return []
  p=legalize(self.m.lane.prob(lane_keys(v)),occ)
  m=rng.choices(range(64),weights=p,k=1)[0];cols=COL[m]
  ws=[self.weights(hkey(st,t,v,m,c,self.freeze)) for c in cols]
  out,changed=draw_joint(st,t,next_t,cols,ws,self.m.reps,rng,self.guard)
  self.guard_rows+=changed
  return out
class Diag(Extra):
 def __init__(self):
  super().__init__();self.extra=Counter()
 def update(self,t,ns,st):
  super().update(t,ns,st)
  active=st.occupied(t)|sum(1<<c for c,n in ns if n>0)
  self.extra['six_held_after']+=int(active==63);self.extra['ln_rows']+=int(any(n>0 for c,n in ns))
 def report(self):
  x=super().report();x.update(six_held_after=self.extra['six_held_after'],ln_rows=self.extra['ln_rows'])
  return x
def macro_means(ds,keys):
 return {k:statistics.fmean(x[k] for x in ds.values()) for k in keys}
def teacher(d,models):
 groups={}
 for r,rows in d:
  c=groups.setdefault(r['song_group'],Counter());s=State()
  for t,bp,ns in rows:
   v=s.view(t,bp);m=sum(1<<c for c,n in ns);ls=v[9]
   for i,n in ns:
    y=bool(n);c['heads']+=1;c['ln']+=y;strat='ln' if y else 'tap';c[strat+'_count']+=1
    for name,mo,fr in models:
     h=hkey(s,t,v,m,i,fr);q=mo.hold.prob(h)[1];c[name+'_p']+=q;c[name+'_ln_nll']-=math.log2(q if y else 1-q)
     if y:c[name+'_dur_nll']-=math.log2(mo.dur.prob(h)[bucket(n)])
    for k in range(4):
     q=models[0][1].hold.prob(hkey(s,t,v,m,i,k))[1];c[f'{strat}_counterfactual_{k}']+=q
    c['ratio_observed_'+str(ls)]+=1
   s.advance(t,ns)
 scores={}
 for g,z in groups.items():
  out={}
  for name,_,_ in models:
   out.update({name+'_avg_p':z[name+'_p']/z['heads'],name+'_ln_nll':z[name+'_ln_nll']/z['heads'],name+'_dur_nll':z[name+'_dur_nll']/z['ln'] if z['ln'] else None})
  for strat in ('ln','tap'):
   for k in range(4):out[f'{strat}_counterfactual_{k}']=z[f'{strat}_counterfactual_{k}']/z[strat+'_count'] if z[strat+'_count'] else None
  out.update(ref_ln_rate=z['ln']/z['heads'],counts={k:z[k] for k in z if k.startswith('ratio_observed_') or k in ('heads','ln')})
  scores[g]=out
 keys=[k for k in next(iter(scores.values())) if k!='counts']
 macro={k:statistics.fmean([d[k] for d in scores.values() if d[k] is not None]) for k in keys}
 return {'macro':macro,'per_group':scores}
def rc_profile(d):
 ps={}
 for r,rows in d:
  p=ps.setdefault(r['song_group'],Diag());p.reset();s=State()
  for t,bp,ns in rows:p.update(t,ns,s);s.advance(t,ns)
 return ps
def roll(d,dec,ref,feedback=False):
 ps={};match={}
 original_calls=dec.guard_rows
 for r,rows in d:
  g=r['song_group'];p=ps.setdefault(g,Diag());p.reset();sim=State();truth=State()
  rng=random.Random(int(r['chart_sha256'][:16],16)^671926)
  z=match.setdefault(g,Counter())
  for ri,(t,bp,ns) in enumerate(rows):
   nxt=rows[ri+1][0] if ri+1<len(rows) else None
   if feedback:
    actual=truth.view(t,bp);past=sim.view(t,bp);m=sum(1<<i for i,n in ns)
    z['scheduled_rows']+=1;z['scheduled_heads']+=len(ns)
    z['real_rate_bucket_'+str(actual[9])]+=1;z['sim_rate_bucket_'+str(past[9])]+=1
    if m&past[7]:z['simulated_occupied_ref_row']+=1
    else:
     z['matching_available_rows']+=1;z['matching_available_heads']+=len(ns)
     bins=('all','same_ratio' if actual[9]==past[9] else 'different_ratio',
           'same_active_mask' if actual[7]==past[7] else 'different_active_mask')
     for i,n in ns:
      a=dec.m.hold.prob(hkey(truth,t,actual,m,i))[1];b=dec.m.hold.prob(hkey(sim,t,past,m,i))[1]
      # Controlled only ratio exchange, other reference fields unchanged.
      ratio_only=dec.m.hold.prob(hkey(truth,t,actual,m,i,past[9]))[1]
      for bin in bins:
       z[bin+'_n']+=1;z[bin+'_real_p']+=a;z[bin+'_autonomous_p']+=b;z[bin+'_ratio_only_p']+=ratio_only
   gen=dec.sample(sim,t,bp,nxt,rng);p.update(t,gen,sim);sim.advance(t,gen)
   if feedback:truth.advance(t,ns)
 res=summarize(ps,ref);res['counts'].update(emitted=sum(p.c['rows'] for p in ps.values()),
   full_six_held_after=sum(p.extra['six_held_after'] for p in ps.values()),joint_conditioned_rows=dec.guard_rows-original_calls)
 res['profiles_per_group']={g:p.report() for g,p in ps.items()}
 if feedback:
  out={}
  for g,z in match.items():
   p={'coverage_rows':z['matching_available_rows']/z['scheduled_rows'],'coverage_heads':z['matching_available_heads']/z['scheduled_heads']}
   for k in ('all','same_ratio','different_ratio','same_active_mask','different_active_mask'):
    n=z[k+'_n']
    for mode in ('real_p','autonomous_p','ratio_only_p'):p[k+'_'+mode]=z[k+'_'+mode]/n if n else None
   p['counts']={k:v for k,v in z.items() if k.endswith('_n') or k.startswith(('scheduled_','matching_','simulated_occupied','real_rate_bucket_','sim_rate_bucket_'))}
   out[g]=p
  keys=[k for k in next(iter(out.values())) if k!='counts'];res['matched_real_sim']={'per_group':out,'macro':{k:statistics.fmean([d[k] for d in out.values() if d[k] is not None]) for k in keys}}
 return res
