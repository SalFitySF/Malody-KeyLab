"""Anonymous local pressure envelope attribution; read-only 4K/6K geometry.
No score parsing, generation, training, source identity, or Dan calibration.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import sys

MAX_CLOCK=86_400_000_000
MAX_ROWS=20_000
MAX_WINDOWS=8
MAX_WINDOW=60_000_000
MAX_INPUT=8*1024*1024
METRICS=('total','hand','finger')
TIERS=('width_only','hold_fixed','intent_fixed','observed')
STAGE_NAMES=('width_grid','added_by_fixed_hold_geometry','added_by_explicit_locks',
             'remaining_lane_relaxation_gap')

class Invalid(ValueError):
    pass
class ResourceLimit(RuntimeError):
    pass

def need(ok,message):
    if not ok:raise Invalid(message)

def integer(x,a,b):
    return type(x) is int and a<=x<=b

def pc(x):
    return x.bit_count()

def groups(keys):
    left=(1<<(keys//2))-1
    all_lanes=(1<<keys)-1
    return ((all_lanes,), (left, all_lanes^left), tuple(1<<l for l in range(keys)))

def unions(group_masks):
    result=[0]
    for m in group_masks:
        result += [x|m for x in result]
    return tuple(result)

def parse_rows(rows,keys,duration):
    need(type(rows) is list and len(rows)<=MAX_ROWS,'rows')
    totalmask=(1<<keys)-1
    last_end=[-1]*keys
    last=-1
    out=[]
    for r in rows:
        need(type(r) is dict and set(r)<={'t','mask','ends','fixed'}
             and 't' in r and 'mask' in r,'row schema')
        t,m=r['t'],r['mask']
        need(integer(t,0,duration-1) and t>last,'head clock')
        need(integer(m,1,totalmask),'actual mask')
        last=t
        f=r.get('fixed',0)
        ends=r.get('ends',[None]*keys)
        need(integer(f,0,totalmask) and f&m==f,'explicit fixed tap mask')
        need(type(ends) is list and len(ends)==keys,'tail array')
        blocked=sum(1<<l for l in range(keys) if last_end[l]>=t)
        free=totalmask^blocked
        need(m&free==m,'occupied or exact-tail rehead')
        fixed_ln=0
        for l in range(keys):
            end=ends[l]
            b=1<<l
            if end is not None:
                need(m&b and integer(end,t+1,duration),'long note tail')
                fixed_ln|=b
            if m&b:
                last_end[l]=t if end is None else end
        out.append((t,m,free,fixed_ln,fixed_ln|f))
    return out

def contribution(width, free, fixed, subset_lane_masks):
    avail=free&~fixed
    rem=width-pc(fixed)
    need(rem>=0 and rem<=pc(avail),'fixed geometry inconsistent')
    return tuple(pc(fixed&S)+max(0,rem-pc(avail&~S)) for S in subset_lane_masks)

def local_bounds(subset_demands):
    """Exact isolated-window min/max of largest group head count.
    subset_demands[0] is zero; index by group subsets. Valid demands only.
    """
    n=len(subset_demands)-1
    need(n>0 and n&(n+1)==0,'subset shape')
    largest=0
    for S in range(1,n+1):
        k=pc(S)
        largest=max(largest,(subset_demands[S]+k-1)//k)
    total=subset_demands[n]
    ceiling=max(total-subset_demands[n^(1<<i)] for i in range(n.bit_length()))
    return largest,ceiling

def prepare(rows,keys):
    """Produce row contributions by metric, tier and subset; no source access."""
    a=(1<<keys)-1
    gg=groups(keys); U=[unions(g) for g in gg]
    out=[]
    for t,m,free,hold,lock in rows:
        w=pc(m)
        v=[]
        for g,S in zip(gg,U):
            v.append((contribution(w,a,0,S),
                      contribution(w,free,hold,S),
                      contribution(w,free,lock,S),
                      tuple(pc(m&x) for x in g)))
        out.append((t,tuple(v)))
    return out,U

def empty_state(U,gg):
    return tuple(([0]*len(S),[0]*len(S),[0]*len(S),[0]*len(g)) for S,g in zip(U,gg))

def add(state,vector,sign):
    for sv,v in zip(state,vector):
        for s,u in zip(sv,v):
            for i,x in enumerate(u):
                s[i]+=sign*x

def metric_vector(state):
    f=[];c=[]
    for p in state[:3]:
        a,b=local_bounds(p)
        f.append(a);c.append(b)
    obs=max(state[3])
    f.append(obs);c.append(obs)
    need(f[0]<=f[1]<=f[2]<=f[3]<=c[2]<=c[1]<=c[0],
         'inconsistent nested bounds')
    return f,c

def attr(values):
    need(len(values)==4 and all(x<=y for x,y in zip(values,values[1:])),
         'nonmonotone attribution')
    return dict(zip(STAGE_NAMES,[values[0],values[1]-values[0],
                                values[2]-values[1],values[3]-values[2]]))

def capdict(x):
    need(type(x) is dict and set(x)<=set(METRICS),'target metrics')
    need(all(integer(v,0,MAX_ROWS*6*1000) for v in x.values()),'target milliheads')
    return dict(x)

def parse_windows(windows,challenge):
    need(type(windows) is list and 0<len(windows)<=MAX_WINDOWS,'windows')
    out=[];prior=0
    for w in windows:
        need(type(w) is dict and set(w)<={'span_us','upper_mh','lower_peak_mh'}
             and 'span_us' in w,'window schema')
        span=w['span_us']
        need(integer(span,1,MAX_WINDOW) and span>prior,'unique ordered windows')
        prior=span
        high=capdict(w.get('upper_mh',{})); low=capdict(w.get('lower_peak_mh',{}))
        need(not low or challenge,'lower peak requires declared challenge region')
        need(all(k not in high or low[k]<=high[k] for k in low),'inconsistent band')
        out.append((span,high,low))
    return out

def region_sweep(pre,U,gg,start,end,W,high,low):
    """Right-continuous (u-W,u] windows; exact integral on [start,end)."""
    state=empty_state(U,gg)
    events=defaultdict(list)
    for t,v in pre:
        if t>=end or t+W<=start:
            continue
        if t<=start:
            add(state,v,1)
        else:
            events[t].append((1,v))
        if start<t+W<end:
            events[t+W].append((-1,v))
    observed={k:{'floor':[0]*4,'ceiling':[0]*4,'area':[0]*4} for k in METRICS}
    old=start
    def consume(dt):
        if dt==0:return
        for key,s in zip(METRICS,state):
            f,c=metric_vector(s)
            a=observed[key]
            for i in range(4):
                a['floor'][i]=max(a['floor'][i],f[i])
                a['ceiling'][i]=max(a['ceiling'][i],c[i])
                if key in high:
                    a['area'][i]+=max(0,1000*f[i]-high[key])*dt
    for t,updates in sorted(events.items()):
        consume(t-old)
        for sign,v in updates:
            add(state,v,sign)
        old=t
    consume(end-old)
    results={}
    for key,z in observed.items():
        f,c=z['floor'],z['ceiling']
        item={'max_of_isolated_window_minimum_heads':dict(zip(TIERS,f)),
              'max_of_isolated_window_maximum_heads':dict(zip(TIERS,c))}
        if key in high:
            p=high[key]
            peak=[max(0,1000*x-p) for x in f]
            area=z['area']
            item['upper_target_milliheads']=p
            item['peak_excess_milliheads']=dict(zip(TIERS,peak))
            item['peak_excess_nested_increment']=attr(peak)
            item['excess_integral_millihead_microseconds']=dict(zip(TIERS,area))
            item['excess_integral_nested_increment']=attr(area)
        if key in low:
            p=low[key]
            deficit=[max(0,p-1000*x) for x in c]
            item['lower_requested_peak_milliheads']=p
            item['peak_shortfall_milliheads']=dict(zip(TIERS,deficit))
            item['peak_shortfall_nested_increment']=attr(deficit)
        results[key]=item
    return {'span_us':W,'metrics':results}

def evaluate(*, keys, duration_us, rows, windows, start_us=0, end_us=None,
             challenge_region=False, work_limit=160_000_000):
    """Whole rows with caller-supplied target envelope; aggregate diagnosis only.
    Independent window capacities do not imply a shared feasible assignment.
    The upper deficit exposure uses integer exact durations; peak lower requests
    are permitted only for an explicitly declared challenge region.
    """
    need(type(keys) is int and keys in (4,6),'supported keys')
    need(integer(duration_us,1,MAX_CLOCK),'duration')
    if end_us is None:end_us=duration_us
    need(integer(start_us,0,duration_us-1) and integer(end_us,start_us+1,duration_us),'region')
    need(type(challenge_region) is bool and integer(work_limit,1,500_000_000),'options')
    w=parse_windows(windows,challenge_region)
    g=groups(keys)
    need(type(rows) is list and len(rows)<=MAX_ROWS,'rows')
    # Conservative deterministic operation proxy including every input event and
    # three subset scans/tier; not a runtime estimate. Fail instead of truncating.
    unit=sum(16*(1<<len(x))+4*len(x) for x in g)
    if (len(rows)+1)*len(w)*unit>work_limit:
        raise ResourceLimit('work budget')
    parsed=parse_rows(rows,keys,duration_us)
    pre,U=prepare(parsed,keys)
    return {'schema':'keylab-local-envelope-attribution-v1','keys':keys,
            'region_us':[start_us,end_us],
            'challenge_region':challenge_region,
            'clock':'trailing_open_left_closed_right_continuous_region_half_open',
            'strictly_diagnostic_no_chart_edits':True,
            'constraints':'times,widths,fixed_LN_lane_and_tail,explicit_fixed_taps; relaxed_other_pattern_and_transition_constraints',
            'joint_window_feasibility_certified':False,
            'window_results':[region_sweep(pre,U,g,start_us,end_us,W,high,low)
                              for W,high,low in w]}

def evaluate_decoded_rows(decoded_rows, *, keys, duration_us, windows,
                          fixed_masks=None, start_us=0, end_us=None,
                          challenge_region=False, work_limit=160_000_000):
    """Bridge already-decoded Row(t, cols, holds) objects. No file I/O.
    Caller must use one declared integer-us clock for all fields and the region;
    shifts from a chart adapter are not inferred or silently compensated.
    fixed_masks, if supplied, are explicit original-row-aligned intent locks.
    """
    need(type(keys) is int and keys in (4,6),'supported keys')
    need(type(decoded_rows) in (tuple,list) and len(decoded_rows)<=MAX_ROWS,
         'decoded rows')
    if fixed_masks is not None:
        need(type(fixed_masks) in (tuple,list) and len(fixed_masks)==len(decoded_rows),
             'fixed mask alignment')
    converted=[]
    for i,r in enumerate(decoded_rows):
        try:
            t,cols,holds=r.t,r.cols,r.holds
        except AttributeError as e:
            raise Invalid('decoded row fields') from e
        need(type(t) is int,'decoded integer clock')
        need(type(cols) in (tuple,list) and len(cols)>0 and
             all(integer(l,0,keys-1) for l in cols) and len(set(cols))==len(cols),
             'decoded lane set')
        need(type(holds) in (tuple,list) and len(holds)<=keys,'decoded holds')
        ends=[None]*keys
        for q in holds:
            need(type(q) in (tuple,list) and len(q)==2,'decoded hold pair')
            lane,end=q
            need(integer(lane,0,keys-1) and lane in cols and ends[lane] is None and type(end) is int,
                 'decoded hold lane and integer tail')
            ends[lane]=end
        converted.append({'t':t,'mask':sum(1<<l for l in cols),
                          'ends':ends,'fixed':0 if fixed_masks is None else fixed_masks[i]})
    return evaluate(keys=keys,duration_us=duration_us,rows=converted,windows=windows,
                    start_us=start_us,end_us=end_us,challenge_region=challenge_region,
                    work_limit=work_limit)

def request(q):
    need(type(q) is dict and set(q)<={'keys','duration_us','rows','windows',
              'start_us','end_us','challenge_region'}
         and {'keys','duration_us','rows','windows'}<=set(q),'request')
    return evaluate(**q)

def demo_request():
    return {'keys':4,'duration_us':500_000,
            'rows':[{'t':i*100_000,'mask':3} for i in range(4)],
            'windows':[{'span_us':250_000,'upper_mh':{'hand':3000,'finger':2000}}]}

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
    f.add_argument('--stdin',action='store_true')
    f.add_argument('--example',action='store_true')
    f.add_argument('--demo',action='store_true')
    a=p.parse_args()
    try:
        if a.example:z=demo_request()
        elif a.demo:z=request(demo_request())
        else:
            b=sys.stdin.buffer.read(MAX_INPUT+1)
            if len(b)>MAX_INPUT:raise ResourceLimit('input cap')
            z=request(json.loads(b,object_pairs_hook=strict_object,parse_constant=reject_constant))
        print(json.dumps(z,allow_nan=False,separators=(',',':')))
    except (ValueError,ResourceLimit,UnicodeError,RecursionError,OverflowError):
        print('{"status":"INVALID_OR_RESOURCE_LIMIT"}')
        return 2
    return 0

if __name__=='__main__':
    raise SystemExit(main())
