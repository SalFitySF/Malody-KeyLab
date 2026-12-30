"""Exact bounded finite-action 4K/6K block planner with persistent LN state.
Caller-provided selected clocks, widths and supported actions only; no chart I/O.
"""
from __future__ import annotations
import argparse
import json
import sys

MAX_CLOCK=86_400_000_000
MAX_ROWS=128
MAX_ACTIONS=128
MAX_WINDOWS=64
MAX_PREFIX=20_000
MAX_FUTURE=20_000
MAX_ID=1_000_000_000
MAX_COUNT=1_000_000
MAX_INPUT=8*1024*1024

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
def keys_ok(keys):
    need(type(keys) is int and keys in (4,6),'supported keys')

class Work:
    def __init__(self,cap):
        self.cap=cap;self.used=0
    def add(self,n=1):
        self.used+=n
        if self.used>self.cap:raise ResourceLimit('work cap')

def parse_windows(windows,keys,end_bound):
    need(type(windows) in (list,tuple) and len(windows)<=MAX_WINDOWS,'window count')
    result=[];seen=set()
    for q in windows:
        need(type(q) is dict and set(q)<={'id','start','end','lanes','min_heads','max_heads','relaxable'}
             and {'id','start','end','lanes'}<=set(q),'window schema')
        ident,lo,hi,mask=q['id'],q['start'],q['end'],q['lanes']
        need(integer(ident,0,MAX_ID) and ident not in seen,'window id')
        seen.add(ident)
        need(integer(lo,0,end_bound-1) and integer(hi,lo+1,end_bound),'window interval')
        need(integer(mask,1,(1<<keys)-1),'window lane subset')
        mn=q.get('min_heads');mx=q.get('max_heads')
        need(mn is not None or mx is not None,'explicit window bound')
        need(mn is None or integer(mn,0,MAX_COUNT),'min bound')
        need(mx is None or integer(mx,0,MAX_COUNT),'max bound')
        need(mn is None or mx is None or mn<=mx,'inconsistent window bound')
        relax=q.get('relaxable',False)
        need(type(relax) is bool,'explicit relaxation flag')
        result.append((ident,lo,hi,mask,mn,mx,relax))
    return tuple(result)

def parse_heads(heads,keys,t,duration):
    need(type(heads) in (list,tuple) and 0<len(heads)<=keys,'heads')
    ans=[];mask=0
    for h in heads:
        need(type(h) in (list,tuple) and len(h)==2,'head lane/duration')
        l,d=h
        need(integer(l,0,keys-1) and integer(d,0,duration-t),'supported head/tail')
        b=1<<l
        need(not mask&b,'duplicate row head')
        mask|=b;ans.append((l,d))
    return tuple(sorted(ans)),mask

def boundary_from_prefix(*,keys,duration,boundary,windows,prefix_rows):
    """Derive current committed state from the COMPLETE earlier emitted rows.
    Caller may separately provide a declared boundary state to plan(); helper
    never reads a chart file and cannot infer omitted earlier holds or heads.
    """
    keys_ok(keys)
    need(integer(duration,1,MAX_CLOCK) and integer(boundary,0,duration-1),'boundary clock')
    W=parse_windows(windows,keys,duration)
    need(type(prefix_rows) in (list,tuple) and len(prefix_rows)<=MAX_PREFIX,'prefix rows')
    ends=[None]*keys;counts=[0]*len(W);prior=-1
    for r in prefix_rows:
        need(type(r) is dict and set(r)=={'t','heads'},'prefix row schema')
        t=r['t']
        need(integer(t,prior+1,boundary-1),'ordered committed prefix clock')
        prior=t
        hs,mask=parse_heads(r['heads'],keys,t,duration)
        for l,d in hs:
            need(ends[l] is None or ends[l]<t,'committed overlap/exact-tail rehead')
            ends[l]=t+d if d else None
        for j,(_,lo,hi,subset,*_) in enumerate(W):
            if lo<=t<hi:counts[j]+=pc(mask&subset)
    return {'boundary':boundary,
            'ends':[e if e is not None and e>=boundary else None for e in ends],
            'window_ids':[x[0] for x in W],'window_counts':counts}

def parse_state(state,keys,duration,W):
    need(type(state) is dict and set(state)=={'boundary','ends','window_ids','window_counts'},'boundary state schema')
    b=state['boundary']
    need(integer(b,0,duration-1),'boundary clock')
    e=state['ends']
    need(type(e) in (tuple,list) and len(e)==keys and
         all(x is None or integer(x,b,duration) for x in e),'committed active ends')
    ids=state['window_ids'];c=state['window_counts']
    need(type(ids) in (list,tuple) and all(integer(x,0,MAX_ID) for x in ids) and
         list(ids)==[x[0] for x in W],'window count alignment')
    need(type(c) in (list,tuple) and len(c)==len(W) and all(integer(x,0,MAX_COUNT) for x in c),
         'committed window counts')
    need(all(not c[j] or W[j][1]<b for j in range(len(W))),'future window has committed heads')
    return b,tuple(e),tuple(c)

def parse_rows(rows,keys,boundary,horizon,duration):
    need(type(rows) in (list,tuple) and len(rows)<=MAX_ROWS,'segment rows')
    result=[];prev=boundary-1
    for r in rows:
        need(type(r) is dict and set(r)<={'t','width','actions','preferred_id','locked_id'}
             and {'t','width','actions'}<=set(r),'segment row schema')
        t,w=r['t'],r['width']
        need(integer(t,prev+1,horizon-1) and integer(w,1,keys),'fixed time/width')
        prev=t
        act=r['actions']
        need(type(act) in (list,tuple) and len(act)<=MAX_ACTIONS,'action count')
        all_actions={};pre=r.get('preferred_id');lock=r.get('locked_id')
        for a in act:
            need(type(a) is dict and set(a)<={'id','heads','cost'} and {'id','heads'}<=set(a),'action schema')
            ident=a['id'];cost=a.get('cost',0)
            need(integer(ident,0,MAX_ID) and ident not in all_actions and integer(cost,0,MAX_COUNT),'action id/cost')
            h,mask=parse_heads(a['heads'],keys,t,duration)
            need(len(h)==w,'mixed width is not an allowed action')
            all_actions[ident]=(ident,h,mask,cost)
        need(pre is None or integer(pre,0,MAX_ID) and pre in all_actions,'preferred id')
        need(lock is None or integer(lock,0,MAX_ID) and lock in all_actions,'hard locked id')
        chosen=[all_actions[lock]] if lock is not None else sorted(all_actions.values())
        result.append((t,w,tuple(chosen),pre))
    return tuple(result)

def parse_future(future,keys,horizon,duration):
    need(type(future) in (list,tuple) and len(future)<=MAX_FUTURE,'external future width grid')
    out=[];prior=horizon-1
    for r in future:
        need(type(r) is dict and set(r)=={'t','width'},'future row schema')
        t,w=r['t'],r['width']
        need(integer(t,prior+1,duration-1) and integer(w,1,keys),'ordered future width forecast')
        prior=t;out.append((t,w))
    return tuple(out)

def violation(count,W):
    _,_,_,_,mn,mx,_=W
    return (max(0,mn-count) if mn is not None else 0,
            max(0,count-mx) if mx is not None else 0)

def close_before(counts,until,slack,W,allow,budget,work):
    """Close exact half-open windows before the next head time. Open counts are
    sufficient history. Closed slack is additive and irreversible."""
    out=list(counts)
    open_excess=0
    for j,w in enumerate(W):
        work.add()
        x=out[j]
        if x==-1:continue
        if w[2]<=until:
            v=sum(violation(x,w))
            if v and not (allow and w[6]):return None
            slack+=v
            out[j]=-1
        else:
            mx=w[5]
            if mx is not None and x>mx:
                if not (allow and w[6]):return None
                open_excess+=x-mx
        if slack+open_excess>budget:return None
    return tuple(out),slack

def expired(ends,t):
    return tuple(e if e is not None and e>=t else None for e in ends)

def has_capacity(ends,rows,keys,work):
    for t,w in rows:
        work.add(keys)
        if sum(x is not None and x>=t for x in ends)+w>keys:return False
    return True

def apply_action(e,a,t):
    _,heads,_,_=a
    z=list(e)
    for l,d in heads:
        if z[l] is not None and z[l]>=t:return None
        z[l]=t+d if d else None
    return z

def replay_witness(label,rows,W,boundary,initial_ends,initial_counts,horizon,keys,future,budget,allow):
    """Independent straightforward witness recheck, not a DP recurrence."""
    slack,changed,cost,path=label
    need(len(path)==len(rows),'witness rows')
    ends=list(initial_ends);counts=list(initial_counts);C=0;P=0;H=0
    for chosen,(t,width,acts,pref) in zip(path,rows):
        options={a[0]:a for a in acts}
        need(chosen in options,'witness supported action')
        a=options[chosen];hs=a[1]
        need(len(hs)==width,'witness fixed width')
        H+=width;C+=a[3];P+=int(pref is not None and chosen!=pref)
        for l,d in hs:
            need(ends[l] is None or ends[l]<t,'witness exact occupancy')
            ends[l]=None if d==0 else t+d
        for j,(_,lo,hi,mask,*_) in enumerate(W):
            if lo<=t<hi:counts[j]+=sum(1 for l,_ in hs if mask&(1<<l))
    for t,w in future:
        need(sum(e is not None and e>=t for e in ends)+w<=keys,'witness external width')
    v=[];S=0
    for j,w in enumerate(W):
        small,big=violation(counts[j],w)
        need(not (small or big) or allow and w[6],'witness protected window')
        S+=small+big
        v.append({'id':w[0],'head_count':counts[j],'minimum_shortfall':small,
                  'maximum_excess':big,'explicit_relaxable':w[6]})
    need(S<=budget and (S,P,C)==(slack,changed,cost),'witness exact objective')
    return {'action_ids':list(path),'fixed_rows':len(rows),'fixed_heads':H,
            'changed_preferred_rows':P,'proposal_cost':C,'constraint_slack_units':S,
            'window_counts':v,
            'carry':{'boundary':horizon,'active_ends':list(expired(ends,horizon))}}

def solve(rows,W,boundary,initial_ends,initial_counts,horizon,keys,future,budget,allow,state_limit,work_limit):
    work=Work(work_limit)
    try:
        if not has_capacity(initial_ends,[(r[0],r[1]) for r in rows]+list(future),keys,work):
            return {'status':'PREFIX_CAPACITY_CONFLICT','witness':None}
        first=rows[0][0] if rows else horizon
        first_counts=close_before(initial_counts,first,0,W,allow,budget,work)
        if first_counts is None:
            return {'status':'COMMITTED_CONSTRAINT_CONFLICT','witness':None}
        c,s=first_counts
        dp={(expired(initial_ends,first),c):(s,0,0,())}
        for i,(t,width,actions,pref) in enumerate(rows):
            after=rows[i+1][0] if i+1<len(rows) else horizon
            new={}
            for (e,c),lab in dp.items():
                for a in actions:
                    work.add(1+keys+len(W))
                    z=apply_action(e,a,t)
                    if z is None:continue
                    d=list(c)
                    for j,w in enumerate(W):
                        if d[j]!=-1 and w[1]<=t<w[2]:
                            d[j]+=pc(a[2]&w[3])
                    closed=close_before(d,after,lab[0],W,allow,budget,work)
                    if closed is None:continue
                    d,slack=closed
                    key=(expired(z,after),d)
                    label=(slack,lab[1]+int(pref is not None and a[0]!=pref),
                           lab[2]+a[3],lab[3]+(a[0],))
                    if key not in new or label<new[key]:
                        new[key]=label
                        if len(new)>state_limit:raise ResourceLimit('state cap')
            if not new:
                return {'status':'NO_JOINT_FIXED_WIDTH_WITNESS','first_empty_row_ordinal':i,'witness':None}
            dp=new
        best=None
        for (e,c),label in dp.items():
            need(all(v==-1 for v in c),'windows not closed at horizon')
            if has_capacity(e,future,keys,work) and (best is None or label<best):
                best=label
        if best is None:
            return {'status':'NO_EXTERNAL_WIDTH_COMPATIBLE_WITNESS','witness':None}
        w=replay_witness(best,rows,W,boundary,initial_ends,initial_counts,horizon,keys,future,budget,allow)
        return {'status':'PROPOSAL_ONLY_EXACT' if allow else 'EXACT','witness':w}
    except ResourceLimit:
        return {'status':'RESOURCE_LIMIT','witness':None}

def plan(*,keys,duration,horizon_end,state,rows,windows,external_future=(),
         relaxation_budget=0,state_limit=25_000,work_limit=5_000_000):
    """Exact over supplied finite action support, not model distribution.
    Caller must supply explicit one-width-per-row and no omitted segment rows.
    A relaxation proposal never marks original intent fulfilled or commits it.
    """
    keys_ok(keys)
    need(integer(duration,1,MAX_CLOCK) and integer(horizon_end,1,duration),'horizon')
    W=parse_windows(windows,keys,horizon_end)
    b,e,c=parse_state(state,keys,duration,W)
    need(b<horizon_end,'positive horizon')
    seq=parse_rows(rows,keys,b,horizon_end,duration)
    future=parse_future(external_future,keys,horizon_end,duration)
    need(integer(relaxation_budget,0,MAX_COUNT) and integer(state_limit,1,100_000) and
         integer(work_limit,1,50_000_000),'resource/relaxation options')
    original=solve(seq,W,b,e,c,horizon_end,keys,future,0,False,state_limit,work_limit)
    alternative=None
    if original['status'] not in ('EXACT','RESOURCE_LIMIT','PREFIX_CAPACITY_CONFLICT') and relaxation_budget and any(w[6] for w in W):
        alternative=solve(seq,W,b,e,c,horizon_end,keys,future,relaxation_budget,True,state_limit,work_limit)
    return {'schema':'keylab-persistent-intent-block-v1','keys':keys,
            'original_command_met':original['status']=='EXACT','original':original,
            'explicit_replan_budget':relaxation_budget,'replan_proposal':alternative,
            'no_automatic_commit':True,'fixed_grid_widths_unchanged':True,
            'scope':'finite_explicit_actions_and_committed_state_not_model_probability',
            'quality_or_Dan_certified':False}

def request(obj):
    required={'keys','duration','horizon_end','state','rows','windows'}
    need(type(obj) is dict and required<=set(obj)<=required|{'external_future','relaxation_budget'},'request')
    return plan(**obj)

def demo_request():
    keys=4;D=1000
    W=[{'id':0,'start':90,'end':110,'lanes':3,'min_heads':2,'relaxable':True},
       {'id':1,'start':190,'end':210,'lanes':12,'min_heads':2,'relaxable':True}]
    first={'t':0,'width':1,'actions':[{'id':0,'heads':[[0,800]]},{'id':1,'heads':[[2,800]]}],
           'preferred_id':0}
    actions=[{'id':i,'heads':[[l,0] for l in range(4) if i&(1<<l)]}
             for i in range(1,16) if pc(i)==2]
    rows=[first,{'t':100,'width':2,'actions':actions,'preferred_id':3},
                {'t':200,'width':2,'actions':actions,'preferred_id':12}]
    state=boundary_from_prefix(keys=keys,duration=D,boundary=0,windows=W,prefix_rows=[])
    return dict(keys=keys,duration=D,horizon_end=300,state=state,rows=rows,windows=W,relaxation_budget=1)

def strict_object(pairs):
    a={}
    for k,v in pairs:
        need(k not in a,'duplicate JSON member')
        a[k]=v
    return a
def reject_constant(_):raise Invalid('nonfinite JSON constant')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    f=p.add_mutually_exclusive_group(required=True)
    f.add_argument('--demo',action='store_true');f.add_argument('--example',action='store_true')
    f.add_argument('--stdin',action='store_true');a=p.parse_args()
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
