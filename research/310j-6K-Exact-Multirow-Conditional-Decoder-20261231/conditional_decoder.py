"""6K exact conditional finite-support head/LN decoder.
All timing and width data must already be decided by the caller's generator.
No model loading, audio, score parser, clock changes, chart serialization.
"""
from __future__ import annotations
from bisect import bisect_right
import argparse
import json
import math
import sys

K=6
ALL=(1<<K)-1
MAX_CLOCK=86_400_000_000
MAX_FUTURE=20_000
MAX_TAIL_OPTIONS=256
MAX_LOG=1_000_000
MAX_INPUT=8*1024*1024
ZERO=float('-inf')

class Invalid(ValueError):
    pass
class ResourceLimit(RuntimeError):
    pass

def need(ok,why):
    if not ok:raise Invalid(why)

def integer(x,a,b):
    return type(x) is int and a<=x<=b

def pc(x):
    return x.bit_count()

def logplus(a,b):
    if a==ZERO:return b
    if b==ZERO:return a
    if b>a:a,b=b,a
    return a+math.log1p(math.exp(b-a))

def logsum(values):
    out=ZERO
    for x in values:out=logplus(out,x)
    return out

def logweight(x):
    if x is None:return ZERO
    need(type(x) in (int,float) and -MAX_LOG<=x<=MAX_LOG and math.isfinite(x),
         'finite bounded log weight or null')
    return float(x)

def normalized(items):
    """Normalize first, including subsequently infeasible model outcomes."""
    need(bool(items) and any(v!=ZERO for _,v in items),'zero original support')
    a=max(v for _,v in items)
    z=logsum(v-a for _,v in items if v!=ZERO)
    return [(k,(v-a-z) if v!=ZERO else ZERO) for k,v in items]

def aggregate_durations(items):
    normalized_options=normalized(items)
    out={}
    for d,p in normalized_options:
        out[d]=logplus(out.get(d,ZERO),p)
    return tuple(sorted((d,p) for d,p in out.items() if p!=ZERO))

def draw_log(items,u):
    """Stable discrete draw from log masses. Zero mass never selected.
    Fixed uniforms use canonical ordering. Float CDF accuracy, no exp-tail
    underflow rejection or retries; u=0 selects first nonzero support.
    """
    need(type(u) in (int,float) and 0<=u<1 and math.isfinite(u),'uniform')
    positive=[(k,v) for k,v in items if v!=ZERO]
    need(bool(positive),'empty conditional support')
    total=logsum(v for _,v in positive)
    target=ZERO if u==0 else math.log(u)+total
    c=ZERO
    for k,v in positive:
        c=logplus(c,v)
        if c>target:return k
    # Only final floating-point rounding can get equality at the last CDF.
    return positive[-1][0]

class Work:
    def __init__(self,cap):
        self.cap=cap
        self.used=0
    def add(self,n=1):
        self.used+=n
        if self.used>self.cap:raise ResourceLimit('work cap')

def prefix_deadlines(previous_ends,future_times,future_widths):
    """D[k-1] is latest future row ordinal that kth-largest tail may block."""
    n=len(future_times)
    D=[n]*K
    for j,(q,w) in enumerate(zip(future_times,future_widths),1):
        old=sum(e is not None and e>=q for e in previous_ends)
        cap=K-w-old
        if cap<0:return None
        for k in range(cap+1,K+1):
            if D[k-1]==n:D[k-1]=j-1
    need(all(a>=b for a,b in zip(D,D[1:])),'deadline order')
    return tuple(D)

def parse_specs(head_specs,width,occupied):
    need(type(head_specs) in (list,tuple) and 0<len(head_specs)<=64,'head specs')
    hp=[];parsed={}
    for q in head_specs:
        need(type(q) is dict and set(q)=={'mask','log_weight','ln_subsets','tails'},'head spec schema')
        m=q['mask']
        need(integer(m,1,ALL) and pc(m)==width and m&occupied==0 and m not in parsed,
             'allowed current head mask')
        hp.append((m,logweight(q['log_weight'])))
        ss=q['ln_subsets']
        need(type(ss) in (list,tuple) and 0<len(ss)<=64,'subsets')
        subsets=[];seen=set()
        for sc in ss:
            need(type(sc) is dict and set(sc)=={'mask','log_weight'},'subset schema')
            lm=sc['mask']
            need(integer(lm,0,ALL) and lm&m==lm and lm not in seen,'LN subset')
            seen.add(lm);subsets.append((lm,logweight(sc['log_weight'])))
        subsets=normalized(sorted(subsets))
        tail_specs=q['tails']
        need(type(tail_specs) in (list,tuple) and len(tail_specs)<=K,'tail distributions')
        tails={}
        need_tail=0
        for lm,w in subsets:
            if w!=ZERO:need_tail|=lm
        for ls in tail_specs:
            need(type(ls) is dict and set(ls)=={'lane','options'},'lane tail schema')
            l=ls['lane']
            need(integer(l,0,K-1) and m&(1<<l) and l not in tails,'tail lane')
            opts=ls['options']
            need(type(opts) in (list,tuple) and 0<len(opts)<=MAX_TAIL_OPTIONS,'tail option count')
            dw=[]
            for o in opts:
                need(type(o) is dict and set(o)=={'duration','log_weight'},'tail option schema')
                dur=o['duration']
                need(integer(dur,1,MAX_CLOCK),'positive original duration')
                dw.append((dur,logweight(o['log_weight'])))
            tails[l]=aggregate_durations(dw)
        need(all(l in tails for l in range(K) if need_tail&(1<<l)),'missing modeled tail distribution')
        parsed[m]=(tuple(subsets),tails)
    return normalized(sorted(hp)),parsed

class TailPlan:
    def __init__(self,lm,tails,t,future_times,D,duration,work):
        self.lm=lm
        self.lanes=tuple(l for l in range(K) if lm&(1<<l))
        self.n=len(self.lanes)
        self.work=work
        self.group_options=[]
        self.class_mass=[]
        for lane in self.lanes:
            groups={}
            for dur,lp in tails[lane]:
                work.add()
                e=t+dur
                if e>duration:continue
                s=bisect_right(future_times,e)
                r=sum(s<=limit for limit in D[:self.n])
                if r<=0:continue
                groups.setdefault(r,[]).append((dur,lp))
            mass={r:logsum(p for _,p in z) for r,z in groups.items()}
            self.group_options.append(groups)
            self.class_mass.append(tuple(sorted(mass.items())))
        self.cache={}
        self.root=(0,)*self.n
        self.mass=self.z(0,self.root)

    def extend(self,h,r):
        q=list(h);q[r-1]+=1
        c=0
        for j,v in enumerate(q,1):
            c+=v
            if c>j:return None
        return tuple(q)

    def z(self,i,h):
        if i==self.n:return 0.0
        key=(i,h)
        if key in self.cache:return self.cache[key]
        self.work.add()
        total=ZERO
        for r,ll in self.class_mass[i]:
            self.work.add()
            nh=self.extend(h,r)
            if nh is None:continue
            remain=self.z(i+1,nh)
            if remain!=ZERO:total=logplus(total,ll+remain)
        self.cache[key]=total
        return total

    def draw(self,uniforms):
        need(self.mass!=ZERO,'zero tail plan')
        h=self.root
        chosen={}
        for i,lane in enumerate(self.lanes):
            options=[]
            for r,ll in self.class_mass[i]:
                nh=self.extend(h,r)
                if nh is None:continue
                mass=self.z(i+1,nh)
                if mass!=ZERO:options.append((r,ll+mass))
            r=draw_log(options,uniforms[2+2*lane])
            h=self.extend(h,r)
            chosen[lane]=draw_log(self.group_options[i][r],uniforms[3+2*lane])
        return chosen

class Prepared:
    def __init__(self,t,width,old,future_times,future_widths,duration,head_specs,work):
        self.t=t;self.width=width;self.old=old;self.future_times=future_times
        self.future_widths=future_widths;self.duration=duration
        self.deadlines=prefix_deadlines(old,future_times,future_widths)
        self.plans={};self.head_mass={};self.joint={};self.logmass=ZERO
        # Validate all supported model entries even when committed prefix fails.
        occupied=sum(1<<l for l,e in enumerate(old) if e is not None and e>=t)
        self.reason=None
        if K-pc(occupied)<width:
            need(type(head_specs) in (list,tuple) and len(head_specs)==0,
                 'no legal mask for committed current width')
            self.status='PREFIX_INFEASIBLE';self.reason='COMMITTED_CURRENT_WIDTH'
            return
        hp,parsed=parse_specs(head_specs,width,occupied)
        self.status='PREFIX_INFEASIBLE' if self.deadlines is None else 'ZERO_FEASIBLE_SUPPORT'
        self.reason='COMMITTED_FUTURE_WIDTH' if self.deadlines is None else 'NO_MODEL_SUPPORT_FOR_ALLOWED_ACTIONS'
        if self.deadlines is None:return
        for m,headlp in hp:
            work.add()
            if headlp==ZERO:continue
            subsets,tails=parsed[m]
            value=ZERO
            for lm,lpln in subsets:
                if lpln==ZERO:continue
                plan=TailPlan(lm,tails,t,future_times,self.deadlines,duration,work)
                if plan.mass==ZERO:continue
                self.plans[m,lm]=plan
                w=lpln+plan.mass
                value=logplus(value,w)
                self.joint[m,lm]=headlp+w
            self.head_mass[m]=(value,headlp+value if value!=ZERO else ZERO)
        self.logmass=logsum(w for _,w in self.head_mass.values())
        if self.logmass!=ZERO:
            need(self.logmass<=1e-8,'probability mass exceeds one')
            self.status='OK';self.reason=None

    def summary(self):
        a={'schema':'keylab-6k-exact-multirow-conditional-v1','status':self.status,
           'log_feasible_mass':None if self.logmass==ZERO else min(0.0,self.logmass),
           'failure_reason':self.reason,
           'per_head_conditional_event_log_mass':[
               {'mask':m,'log_mass_given_mask':None if q==ZERO else min(0.0,q)}
               for m,(q,_) in sorted(self.head_mass.items())],
           'conditional_heads':[],'conditional_head_ln':[],
           'distribution_scope':'fixed_width_explicit_allowed_masks_model_tail_support_frozen_future_grid_widths',
           'quality_or_dan_certified':False}
        if self.logmass!=ZERO:
            a['conditional_heads']=[{'mask':m,'log_probability':w-self.logmass}
                  for m,(_,w) in sorted(self.head_mass.items()) if w!=ZERO]
            a['conditional_head_ln']=[{'mask':m,'ln_mask':lm,'log_probability':w-self.logmass}
                  for (m,lm),w in sorted(self.joint.items())]
        return a

    def sample(self,uniforms):
        """One ephemeral row action, never mutates model/state/clock.
        Uniforms: head, LN subset, then class/duration for each of six lanes.
        Non-OK returns abstention without fallback action.
        """
        need(type(uniforms) in (list,tuple) and len(uniforms)==2+2*K
             and all(type(u) in (int,float) and 0<=u<1 and math.isfinite(u) for u in uniforms),'14 uniforms')
        if self.status!='OK':return {'status':self.status,'action':None}
        m=draw_log(sorted((m,w) for m,(_,w) in self.head_mass.items()),uniforms[0])
        lm=draw_log(sorted((l,w) for (mask,l),w in self.joint.items() if mask==m),uniforms[1])
        tails=self.plans[m,lm].draw(uniforms)
        action=[[k,tails.get(k,0)] for k in range(K) if m&(1<<k)]
        need(len(action)==self.width and all(self.t+d<=self.duration for _,d in action),'internal action invariant')
        e=list(self.old)
        for k,d in action:
            need(e[k] is None or e[k]<self.t,'internal overlap invariant')
            e[k]=self.t+d if d else None
        need(all(sum(x is not None and x>=q for x in e)+w<=K
                 for q,w in zip(self.future_times,self.future_widths)),'internal future invariant')
        return {'status':'OK','head_mask':m,'ln_mask':lm,'action':action}

def prepare(*,t,width,previous_ends,future_times,future_widths,duration,head_specs,
            work_limit=5_000_000):
    """Pure adapter for a caller's already planned future predicted widths.
    Does not derive widths from author labels or choose musical timing.
    All times are one declared integer clock (legacy inference uses ms).
    """
    need(integer(duration,1,MAX_CLOCK) and integer(t,0,duration-1) and integer(width,1,K),'clock/width')
    need(type(previous_ends) in (list,tuple) and len(previous_ends)==K and
         all(e is None or integer(e,0,duration) for e in previous_ends),'committed ends')
    need(type(future_times) in (list,tuple) and type(future_widths) in (list,tuple)
         and len(future_times)==len(future_widths)<=MAX_FUTURE,'future forecast')
    prior=t
    for q,w in zip(future_times,future_widths):
        need(integer(q,prior+1,duration-1) and integer(w,1,K),'future ordered clock/width')
        prior=q
    need(integer(work_limit,1,50_000_000),'work cap')
    work=Work(work_limit)
    work.add((len(future_times)+1)*K)
    return Prepared(t,width,tuple(previous_ends),tuple(future_times),tuple(future_widths),duration,head_specs,work)

def legacy_prob_spec(mask, head_log_weight, subset_probabilities, tail_probabilities, tail_durations):
    """Bridge 61/153b-style 64 submask probabilities and [6][classes] tails.
    Convert NumPy arrays to regular lists upstream. Zero model probability is
    zero support; use prepare() with logits for low-mass probabilities which
    had already underflowed in softmax. No model files or imports.
    """
    need(integer(mask,1,ALL) and type(subset_probabilities) in (tuple,list)
         and len(subset_probabilities)==64,'legacy submask array')
    def p(v):
        need(type(v) in (int,float) and 0<=v<=1 and math.isfinite(v),'legacy probabilities')
        return None if v==0 else math.log(v)
    subsets=[]
    for lm,q in enumerate(subset_probabilities):
        w=p(q)
        if lm&mask!=lm:
            need(w is None,'non-subset probability')
        elif w is not None:
            subsets.append(dict(mask=lm,log_weight=w))
    need(type(tail_probabilities) in (tuple,list) and len(tail_probabilities)==K and
         type(tail_durations) in (tuple,list) and len(tail_durations)==K,'legacy tail arrays')
    tails=[]
    for l in range(K):
        if not mask&(1<<l):continue
        w,d=tail_probabilities[l],tail_durations[l]
        need(type(w) in (tuple,list) and type(d) in (tuple,list) and len(w)==len(d)>0,'legacy tail shape')
        tails.append(dict(lane=l,options=[dict(duration=dur,log_weight=p(q)) for q,dur in zip(w,d)]))
    return dict(mask=mask,log_weight=head_log_weight,ln_subsets=subsets,tails=tails)

def request(obj):
    required={'t','width','previous_ends','future_times','future_widths','duration','head_specs','uniforms'}
    need(type(obj) is dict and set(obj)==required,'request')
    d=prepare(**{k:v for k,v in obj.items() if k!='uniforms'})
    return {'diagnostic':d.summary(),'sample':d.sample(obj['uniforms'])}

def demo_request():
    # Invented all-six chord with three lanes needing release before later width.
    return dict(t=0,width=6,previous_ends=[None]*6,future_times=[50,120],
        future_widths=[1,3],duration=250,
        head_specs=[dict(mask=63,log_weight=0,ln_subsets=[dict(mask=63,log_weight=0)],
           tails=[dict(lane=l,options=[dict(duration=49,log_weight=-3),
                                      dict(duration=119,log_weight=0),
                                      dict(duration=200,log_weight=1)]) for l in range(K)])],
        uniforms=[.4]*14)

def strict_object(pairs):
    a={}
    for k,v in pairs:
        need(k not in a,'duplicate JSON member')
        a[k]=v
    return a
def reject_constant(_):
    raise Invalid('nonfinite JSON constant')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    f=p.add_mutually_exclusive_group(required=True)
    f.add_argument('--demo',action='store_true');f.add_argument('--example',action='store_true')
    f.add_argument('--stdin',action='store_true')
    a=p.parse_args()
    try:
        if a.example:z=demo_request()
        elif a.demo:z=request(demo_request())
        else:
            raw=sys.stdin.buffer.read(MAX_INPUT+1)
            if len(raw)>MAX_INPUT:raise ResourceLimit('input cap')
            z=request(json.loads(raw,object_pairs_hook=strict_object,parse_constant=reject_constant))
        print(json.dumps(z,allow_nan=False,separators=(',',':')))
    except (ValueError,ResourceLimit,UnicodeError,RecursionError,OverflowError):
        print('{"status":"INVALID_OR_RESOURCE_LIMIT"}')
        return 2
    return 0
if __name__=='__main__':raise SystemExit(main())
