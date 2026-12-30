"""Exact anonymous 4K whole-phrase orientation joins; no chart rendering or edits."""
from __future__ import annotations
import argparse
import json
import sys

LANES = range(4)
EMPTY = -10**30
MAX_CLOCK = 86_400_000_000
MAX_ROWS = 20_000
MAX_PHRASES = 4_000
MAX_INPUT_BYTES = 8 * 1024 * 1024

class Invalid(ValueError):
    pass

class ResourceLimit(RuntimeError):
    pass

def need(condition, message):
    if not condition:
        raise Invalid(message)

def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi

def pop(x):
    return x.bit_count()

def mirror(mask):
    return ((mask & 1) << 3) | ((mask & 2) << 1) | ((mask & 4) >> 1) | ((mask & 8) >> 3)

def parse(phrases):
    need(type(phrases) is list and len(phrases) <= MAX_PHRASES, 'phrases')
    release = [EMPTY]*4
    prev = -1
    total_rows = 0
    left = 0
    result = []
    for p in phrases:
        need(type(p) is dict and set(p) <= {'rows','mirrorable','linked_to_previous'}
             and 'rows' in p and 'mirrorable' in p, 'phrase schema')
        need(type(p['mirrorable']) is bool, 'mirror permission')
        link = p.get('linked_to_previous', False)
        need(type(link) is bool and (not link or bool(result)), 'motif link')
        src = p['rows']
        need(type(src) is list and len(src) > 0, 'rows')
        total_rows += len(src)
        need(total_rows <= MAX_ROWS, 'row limit')
        rows = []
        has_ln = False
        for r in src:
            need(type(r) is dict and set(r) <= {'t','m','ends'}
                 and 't' in r and 'm' in r, 'row schema')
            t,mask=r['t'],r['m']
            need(integer(t,0,MAX_CLOCK) and t>prev, 'clock')
            need(integer(mask,1,15), 'mask')
            # Incoming LN overhang: legal mirrored taps would still alter the
            # held-hand relationship. Lock the entire intersecting phrase.
            if not rows and any(e>=t for e in release):
                has_ln=True
            prev = t
            ends=r.get('ends',[None]*4)
            need(type(ends) is list and len(ends)==4, 'ends')
            for lane in LANES:
                active = bool(mask & (1<<lane))
                end = ends[lane]
                if end is not None:
                    need(active and integer(end,t+1,MAX_CLOCK),'LN tail')
                    has_ln=True
                if active:
                    need(release[lane]<t, 'overlap/rehead at tail')
                    release[lane]=t if end is None else end
            left += pop(mask & 3)
            rows.append((t,mask,tuple(ends)))
        result.append((tuple(rows),p['mirrorable'] and not has_ln,link))
    # Entire consecutive linked motif family must agree. One nonmirrorable member
    # forces the entire linked family to identity; known from input, not a prior.
    groups=[]
    for j,(_,allowed,link) in enumerate(result):
        if not link:
            groups.append([j])
        else:
            groups[-1].append(j)
    for group in groups:
        if any(not result[i][1] for i in group):
            for i in group:
                r,_,link=result[i]
                result[i]=(r,False,link)
    return result,left,total_rows

class Work:
    def __init__(self, cap):
        self.cap=cap
        self.used=0
    def add(self,n=1):
        self.used+=n
        if self.used>self.cap:
            raise ResourceLimit('work cap')

def dominates(a,b):
    return all(x<=y for x,y in zip(a,b))

def insert(front,value,work):
    """Return exact nondominated list; equal labels are deduplicated."""
    keep=[]
    for old in front:
        work.add()
        if dominates(old,value):
            return front
        if not dominates(value,old):
            keep.append(old)
    return keep+[value]

def orient_step(rows, orientation, state, next_start, next_link, T, H,
                preserve_left, work):
    # state=(four last release clocks, prior-phrase head rows (t,left,right),
    #        previous orientation if relevant, left head count if constrained).
    release, history, _, total_left = state
    e=list(release)
    first=set()
    F=0
    G=0
    new=[]
    nleft=0
    for t,m,ends in rows:
        work.add()
        if orientation:
            m=mirror(m)
            # Reflection of LN heads forbidden by phrase policy.
        left,right=pop(m&3),pop(m&12)
        nleft += left
        for lane in LANES:
            if m & (1<<lane):
                if e[lane]>=t:
                    return None
                if lane not in first:
                    F+=max(0,T-(t-e[lane]))
                    first.add(lane)
                e[lane]=t if ends[lane] is None else ends[lane]
        # Only cross-phrase pairs. Prior rows carry their actual selected orientation.
        for old_t,old_left,old_right in history:
            work.add()
            gap=t-old_t
            if gap < H:
                G+=(H-gap)*(left*old_left+right*old_right)
        new.append((t,left,right))
    if next_start is None:
        key=((),(),None,total_left+nleft if preserve_left else 0)
    else:
        key=(
            tuple(EMPTY if x<=next_start-T else x for x in e),
            tuple(r for r in history+tuple(new) if r[0]>next_start-H),
            orientation if next_link else None,
            total_left+nleft if preserve_left else 0
        )
    return key,F,G

def options(allowed,linked,state):
    if linked:
        o=state[2]
        need(o in (0,1),'missing motif state')
        return (o,) if not o or allowed else ()
    return (0,1) if allowed else (0,)

def label_object(label):
    return dict(reflections=label[0],finger_join_deficit=label[1],hand_pair_join_potential=label[2])

def evaluate(phrases, *, T=100_000, H=250_000, max_reflections=4,
             preserve_left=False, label_limit=50_000, work_limit=10_000_000):
    """Return aggregate Pareto labels; clocks use a common nonnegative integer unit.
    Every budget counts whole reflected phrases, not moved heads.
    T/H: descriptive observation scales, not clearance or safety thresholds.
    preserve_left is optional baseline-global left head equality.
    Invalid or resource-limited input is rejected without a partial report.
    """
    need(integer(T,1,1_000_000) and integer(H,1,1_000_000),'thresholds')
    need(integer(max_reflections,0,64) and type(preserve_left) is bool,'options')
    need(integer(label_limit,1,200_000) and integer(work_limit,1,100_000_000),'resource caps')
    seq,original_left,nrows=parse(phrases)
    work=Work(work_limit)
    init=((EMPTY,)*4,(),None,0)

    def next_context(i):
        return (seq[i+1][0][0][0],seq[i+1][2]) if i+1<len(seq) else (None,False)

    def forward(which):
        state=init
        label=(0,0,0)
        for i,(rows,allowed,link) in enumerate(seq):
            nxt,nlink=next_context(i)
            best=None
            tried=(0,) if which=='baseline' else options(allowed,link,state)
            for o in tried:
                if label[0]+o>max_reflections:
                    continue
                ans=orient_step(rows,o,state,nxt,nlink,T,H,preserve_left,work)
                if ans is None:
                    continue
                dst,f,g=ans
                new=(label[0]+o,label[1]+f,label[2]+g)
                order=(new[1],new[2],new[0])
                if best is None or order<best[0]:
                    best=order,dst,new
            if best is None:
                return None
            _,state,label=best
        if preserve_left and state[3]!=original_left:
            return None
        return label
    baseline=forward('baseline')
    need(baseline is not None,'original geometry impossible')
    greedy=forward('greedy')
    dp={init:[(0,0,0)]}
    for i,(rows,allowed,link) in enumerate(seq):
        nxt,nlink=next_context(i)
        new_dp={}
        count=0
        for state,labels in dp.items():
            for o in options(allowed,link,state):
                ans=orient_step(rows,o,state,nxt,nlink,T,H,preserve_left,work)
                if ans is None:
                    continue
                dst,f,g=ans
                if preserve_left and dst[3]>original_left:
                    continue
                old_list=new_dp.get(dst,[])
                q=old_list
                for k,old_f,old_g in labels:
                    work.add()
                    if k+o<=max_reflections:
                        q=insert(q,(k+o,old_f+f,old_g+g),work)
                if q:
                    new_dp[dst]=q
                    count+=len(q)-len(old_list)
                    if count>label_limit:
                        raise ResourceLimit('label cap')
        need(bool(new_dp),'no feasible orientation')
        dp=new_dp
    pareto=[]
    for state,labels in dp.items():
        if preserve_left and state[3]!=original_left:
            continue
        for label in labels:
            pareto=insert(pareto,label,work)
    pareto.sort()
    need(bool(pareto) and baseline in pareto,'baseline invariant')
    all_best=[]
    for cap in range(max_reflections+1):
        vals=[p for p in pareto if p[0]<=cap]
        need(bool(vals),'budget invariant')
        all_best.append(dict(max_reflections=cap,
            minimum_finger_join_deficit=min(p[1] for p in vals),
            minimum_hand_pair_join_potential=min(p[2] for p in vals)))
    return dict(schema='keylab-4k-phrase-orientation-join-v1',
                T=T,H=H,phrase_count=len(seq),row_count=nrows,
                exact_original_left_head_count_required=preserve_left,
                baseline=label_object(baseline),
                greedy={'status':'INFEASIBLE'} if greedy is None else {'status':'FEASIBLE',**label_object(greedy)},
                pareto=[label_object(a) for a in pareto],
                componentwise_lower_envelope_not_joint=all_best,
                advisory_only=True, no_chart_changes=True)

def request(obj):
    need(type(obj) is dict and set(obj)<={'phrases','T','H','max_reflections','preserve_left'}
         and 'phrases' in obj, 'request')
    return evaluate(**obj)

def demo_request():
    return {'phrases':[
        {'mirrorable':False,'rows':[{'t':0,'m':3}]},
        {'mirrorable':True,'rows':[{'t':230_000,'m':3}]},
        {'mirrorable':False,'rows':[{'t':1_000_000,'m':3}]},
        {'mirrorable':True,'rows':[{'t':1_040_000,'m':3}]}
    ],'max_reflections':1}

def strict_object(pairs):
    out={}
    for key,value in pairs:
        need(key not in out,'duplicate JSON member')
        out[key]=value
    return out

def reject_constant(_code):
    raise Invalid('nonfinite JSON constant')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    flags=p.add_mutually_exclusive_group(required=True)
    flags.add_argument('--demo',action='store_true')
    flags.add_argument('--example',action='store_true')
    flags.add_argument('--stdin',action='store_true')
    a=p.parse_args()
    try:
        if a.example:
            out=demo_request()
        elif a.demo:
            out=request(demo_request())
        else:
            b=sys.stdin.buffer.read(MAX_INPUT_BYTES+1)
            if len(b)>MAX_INPUT_BYTES:
                raise ResourceLimit('input cap')
            out=request(json.loads(b,object_pairs_hook=strict_object,parse_constant=reject_constant))
        print(json.dumps(out,allow_nan=False,separators=(',',':')))
    except (ValueError,ResourceLimit,UnicodeError,RecursionError,OverflowError):
        print('{"status":"INVALID_OR_RESOURCE_LIMIT"}')
        return 2
    return 0

if __name__=='__main__':
    raise SystemExit(main())
