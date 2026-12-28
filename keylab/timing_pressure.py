"""v2 opt-in pressure and timing diagnostics. Synthetic demos; standard library.
Only the 4K row/cue types and basic invariant checks from the frozen v1 are reused.
No chart export, model changes, audio playback, external requests or corpus scans.
"""
from __future__ import annotations
import argparse, bisect, importlib.util, itertools, json, math, sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path

sys.dont_write_bytecode=True
from . import pressure_controller as v1
Row,Cue,Invalid=v1.Row,v1.Cue,v1.Invalid
class Unsupported(ValueError):
    """Outside this adapter's studied Malody subset; not a failed chart."""

US=1_000_000
GAP_LABELS=('<50ms','50-<75ms','75-<100ms','100-<140ms','140-<180ms','>=180ms')
GAP_EDGES=(50000,75000,100000,140000,180000)
WINDOWS=(250000,500000,1000000,2000000,3000000,5000000)

def number(v,name):
    try:ok=type(v) in (int,float) and math.isfinite(v)
    except OverflowError:raise Unsupported('numeric value outside representable diagnostic range')
    if not ok:raise Invalid('bad numeric '+name)
    return F(str(v))

def beat(v):
    if not isinstance(v,list) or len(v)!=3 or any(type(n) is not int for n in v):raise Invalid('malformed beat')
    b,x,y=v
    if b<0 or y<=0 or not 0<=x<y:raise Invalid('invalid beat fraction')
    return F(b*y+x,y)

class Tempo:
    """Piecewise-exact clock, derived from an independent piecewise-clock implementation.
    Clock starts at beat 0 with explicit BPM; stops, warps, scroll SV and non-BPM events
    are unsupported rather than silently treated as BPM. No fixed absolute BPM assumption.
    """
    def __init__(self,nodes):
        if not isinstance(nodes,list) or not nodes:raise Invalid('missing tempo map')
        if any(not isinstance(n,dict) for n in nodes):raise Invalid('bad timing node')
        if any(set(n)!={'beat','bpm'} for n in nodes):raise Unsupported('not a plain BPM node')
        pairs=[(beat(q['beat']),number(q['bpm'],'BPM')) for q in nodes]
        if any(v<=0 for t,v in pairs):raise Invalid('nonpositive BPM')
        if pairs[0][0]!=0 or any(a[0]>=b[0] for a,b in itertools.pairwise(pairs)):
            raise Invalid('missing initial tempo or unsorted/duplicate BPM node')
        self.starts,self.bpms=zip(*pairs)
        self.us=[F(0)]
        for i in range(1,len(pairs)):
            self.us.append(self.us[-1]+(self.starts[i]-self.starts[i-1])*60*US/self.bpms[i-1])
    def time(self,q):
        i=bisect.bisect_right(self.starts,q)-1
        if i<0:raise Invalid('before first tempo')
        return self.us[i]+(q-self.starts[i])*60*US/self.bpms[i]

@dataclass(frozen=True)
class Chart:
    rows:tuple
    time_shift_us:int # local row time = audio-relative time + shift
    bpm_changes:int
    bpm_min:float
    bpm_max:float
    audio_zero_chartclock_us:float
    preaudio_heads:int
    input_format:str='plain MC key 4K with one BGM'
    def audio_us(self,local_t):
        return local_t-self.time_shift_us

def parse_mc(mc):
    """Recognizes only mode 0/4K with one backing event and plain tempo nodes.
    Format support != validity: an unsupported construct is not diagnosed invalid.
    Exact beat math avoids double-rounding accumulating across tempo changes.
    Clock convention checked by #19 (audio zero at BGM event time + offset);
    other clients/offset conventions need independent validation.
    """
    try:
        meta=mc['meta']
        column=meta['mode_ext']['column']
        if type(column) is not int or column!=4 or type(meta['mode']) is not int or meta['mode']!=0:
            raise Unsupported('only 4K Key mode is studied')
        clock=Tempo(mc['time'])
        ns=mc['note']
        if not isinstance(ns,list) or any(not isinstance(x,dict) for x in ns):raise Invalid('invalid note objects')
        backing=[x for x in ns if 'column' not in x]
        if len(backing)!=1:raise Unsupported('expected one plain BGM event')
        bg=backing[0]
        if not isinstance(bg.get('sound'),str) or not bg['sound'] or type(bg.get('type')) is not int or bg.get('type')!=1:raise Unsupported('unsupported non-column event')
        ao=clock.time(beat(bg['beat']))+number(bg.get('offset',0),'offset ms')*1000
        events=[]
        projection={}
        def at(b):
            exact=clock.time(beat(b))-ao; u=round(exact)
            if u in projection and projection[u]!=exact:
                raise Unsupported('distinct times collide at microsecond precision: not a proven duplicate')
            projection[u]=exact
            return u
        for n in ns:
            if n is bg:continue
            if set(n)-{'beat','column','endbeat','sound','vol','type','volume'}:
                raise Unsupported('unrecognized per-head attributes')
            # Additional nonordinary key event types may alter gameplay mechanics.
            if 'type' in n and (type(n['type']) is not int or n['type']!=0):raise Unsupported('nonordinary column event type')
            c=n['column']
            if type(c) is not int or not 0<=c<4:raise Invalid('column out of range')
            t=at(n['beat']);e=at(n['endbeat']) if 'endbeat' in n else None
            if e is not None and e<=t:raise Invalid('zero/negative long-note duration')
            events.append((t,c,e))
    except KeyError as e:raise Invalid('missing required field: '+str(e)) from e
    except TypeError as e:raise Invalid('malformed chart structure') from e
    if not events:raise Invalid('no playable heads')
    shift=max(0,-min(x[0] for x in events))
    rows={}
    for t,c,e in events:
        cols,holds=rows.setdefault(t+shift,([],[]))
        cols.append(c)
        if e is not None:holds.append((c,e+shift))
    rs=tuple(Row(t,tuple(sorted(cols)),tuple(sorted(holds))) for t,(cols,holds) in sorted(rows.items()))
    v1.valid(rs)
    return Chart(rs,shift,len(clock.bpms)-1,float(min(clock.bpms)),float(max(clock.bpms)),float(ao),sum(t<0 for t,c,e in events))

def ordered_windows(ts,w):
    """Exact peak in half-open rolling windows [x,x+w) using event-aligned starts."""
    return max((bisect.bisect_left(ts,t+w)-i for i,t in enumerate(ts)),default=0)

def nonrolling(ts,w):
    bins=Counter(t//w for t in ts)
    return max(bins.values(),default=0)

def buckets(xs):
    result=dict.fromkeys(GAP_LABELS,0)
    for x in xs:result[GAP_LABELS[bisect.bisect_right(GAP_EDGES,x)]]+=1
    return result

def gap_value(xs):
    if not xs:return dict(n=0,min_ms=None,mean_ms=None,pairs=buckets([]))
    return dict(n=len(xs),min_ms=round(min(xs)/1000,6),mean_ms=round(sum(xs)/(1000*len(xs)),6),pairs=buckets(xs))

def stats(rows):
    """No thresholds reject/remove a legal tap. Only observational window counts.
    Fixed lane halves are transparent proxies; not actual individual fingering.
    """
    ties=v1.valid(rows)
    lane=[[] for _ in range(4)]; held=[None for _ in range(4)]; lnc=[[] for _ in range(4)]
    samehand_press_while_partner=[[] for _ in range(2)]
    both_hands_work_while_holding=[[] for _ in range(2)]
    release_gaps=[[],[]];tailmate=[0,0]
    for r in rows:
        for c in r.cols:
            s=c//2;mate=c^1
            lane[c].append(r.t)
            # Note on held partner; not merely a same-row pair of LN heads.
            if held[mate] is not None and held[mate]>r.t:samehand_press_while_partner[s].append(r.t)
            if any(held[j] is not None and held[j]>r.t for j in range(2*(1-s),2*(1-s)+2)):
                both_hands_work_while_holding[s].append(r.t)
            if held[c] is not None:
                release_gaps[s].append(r.t-held[c]);held[c]=None
        for c,e in r.holds:
            held[c]=e
            lnc[c].append((r.t,e))
    for c in range(4):
        for t,e in lnc[c]:
            other=lane[c^1]
            # Include exact release coupled to mate; count holds with such a near release press, once each.
            if bisect.bisect_right(other,e+50000)>bisect.bisect_left(other,e-50000):tailmate[c//2]+=1
    pairs=[list(b-a for a,b in itertools.pairwise(l)) for l in lane]
    history=[sorted(lane[2*h]+lane[2*h+1]) for h in range(2)]
    def hand(h):
        ts=history[h];g=pairs[2*h]+pairs[2*h+1]
        hold_d=sum(e-t for j in (2*h,2*h+1) for t,e in lnc[j])
        busy_hits=samehand_press_while_partner[h]
        return dict(heads=len(ts),same_lane_gaps=gap_value(g),
            peak_heads_rolling={str(w//1000):ordered_windows(ts,w) for w in WINDOWS},
            aligned_1s_peak_heads=nonrolling(ts,US),holding_partner_press_count=len(busy_hits),
            rolling_peaks_of_press_while_partner_held={str(w//1000):ordered_windows(busy_hits,w) for w in WINDOWS},
            opposite_hand_held_while_press_count=len(both_hands_work_while_holding[h]),
            total_finger_held_ms=round(hold_d/1000,6),
            samehand_hold_release_near_partner_head_50ms=tailmate[h],
            release_to_same_lane_head_gaps=gap_value(release_gaps[h]))
    heads=sorted(history[0]+history[1])
    return dict(hard_valid=True,advisory_only=True,
        rows=len(rows),heads=len(heads),LN_heads=sum(map(len,lnc)),all_same_lane_gaps=gap_value(list(itertools.chain.from_iterable(pairs))),
        rolling_heads_both_hands={str(w//1000):ordered_windows(heads,w) for w in WINDOWS},
        exact_release_restrike_review=ties,hand=dict(left=hand(0),right=hand(1)))

def mirror(rows):
    return tuple(Row(r.t,tuple(sorted(3-c for c in r.cols)),tuple(sorted((3-c,e) for c,e in r.holds))) for r in rows)

def mirror_cues(cues):
    return tuple(Cue(q.lo,q.hi,q.kind,1-q.hand,q.anchors,q.evidence,q.strength) for q in cues)

def closeness(delta):
    # Graded, uncalibrated aesthetic preference for recurring rhythmic motion,
    # not a legal interval, mandatory playing speed, or difficulty threshold.
    if delta is None:return 0.
    x=delta/1000.
    return max(0.,1.-abs(x-105.)/150.) if x>0 else 0.

def propose(rows,cues=()):
    """Separate opt-in lane proposal; deterministic and equivariant under mirror.
    Explicit cue required. Existing taps, hold tracks/tail, width and non-anchor
    rows are invariant; no caps or symmetry enforcement. No claim it is playable.
    """
    rows=tuple(rows);cues=tuple(cues)
    v1.valid(rows);v1.check_cues(rows,cues)
    owners={t:q for q in cues for t in q.anchors}; counts={}
    last=[None]*4;until=[-1]*4;done=[]
    for r in rows:
        q=owners.get(r.t);chosen=r.cols
        if q:
            i=counts.get(q,0);counts[q]=i+1
            legal=[c for c in range(4) if until[c]<=r.t]
            fixed={c for c,e in r.holds}
            # Direction-normalized lane index: cue hand becomes canonical left.
            # A left/right mirror of BOTH input and cue yields a mirror of the output.
            # Ordinary input is not forced to have equal/symmetric hands.
            def norm(c):return c if q.hand==0 else 3-c
            side=lambda c:norm(c)<2
            pivot=(i//2)%2
            def key(comb):
                cs=set(comb)
                preferred=sum(side(c) for c in comb)
                anchored=sum(norm(c)==pivot for c in comb)
                repeated=sum(closeness(r.t-last[c] if last[c] is not None else None) for c in sorted(comb,key=norm))
                preserve=.35*len(cs&set(r.cols))
                if q.kind=='one_hand':intent=1.8*preferred+.3*anchored
                elif q.kind=='burst':intent=.40*preferred+.80*anchored+.90*repeated
                else:intent=.90*preferred+.85*anchored+.30*repeated
                return (round(preserve+q.strength*intent,7),cs==set(r.cols),tuple(-u for u in sorted(map(norm,comb))))
            options=[comb for comb in itertools.combinations(legal,len(r.cols)) if fixed<=set(comb)]
            if not options:raise Invalid('no structurally legal mask')
            chosen=max(options,key=key)
        done.append(Row(r.t,chosen,r.holds))
        for c in chosen:last[c]=r.t
        for c,e in r.holds:until[c]=e
    out=tuple(done)
    v1.valid(out)
    if len(out)!=len(rows) or any(a.t!=b.t or len(a.cols)!=len(b.cols) or a.holds!=b.holds or (a.t not in owners and a!=b) for a,b in zip(rows,out)):
        raise AssertionError('proposal violated input preservation')
    return out

def synthetic_chart():
    # Explicit nonmusical data for tests. 120 BPM until beat2, then 180.
    return {'meta':{'mode':0,'mode_ext':{'column':4}},
            'time':[{'beat':[0,0,1],'bpm':120},{'beat':[2,0,1],'bpm':180}],
            'note':[{'type':1,'sound':'fixture-no-audio','beat':[0,0,1],'offset':0},
                    {'beat':[1,3,4],'column':0,'endbeat':[2,3,4]},
                    *[{'beat':[b,n,d],'column':1} for b,n,d in [(1,9,10),(1,19,20),(2,3,20),(2,3,10),(2,3,5),(2,3,4)]],
                    {'beat':[3,0,1],'column':2}]}

def timed_report(c):
    return {'timeline':{'BPM_changes':c.bpm_changes,'BPM_range':[c.bpm_min,c.bpm_max],
                        'shift_us':c.time_shift_us,'audio_zero_chartclock_us':c.audio_zero_chartclock_us,
                        'preaudio_heads_review':c.preaudio_heads},
            'metrics':stats(c.rows),
            'scope':'explicit 4K plain BPM; aggregate diagnostics only; no difficulty or handfeel certification'}
def demo():
    c=parse_mc(synthetic_chart())
    # Existing arbitrary timestamp test straddles an aligned-second boundary.
    rs=tuple(Row(t,(0 if i%2 else 2,)) for i,t in enumerate(range(750000,1250000,50000)))
    q=Cue(rs[0].t,rs[-1].t+1,'one_hand',0,frozenset(r.t for r in rs),'synthetic short rhythmic request')
    alt=propose(rs,(q,));m=propose(mirror(rs),mirror_cues((q,)))
    return {'fixture':'abstract timing only; no song/audio','timeline':timed_report(c),
          'cross_second_before':stats(rs),'cross_second_after':stats(alt),
          'mirror_test_equal':m==mirror(alt),'no_added_or_deleted_rows':len(rs)==len(alt)}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--demo',action='store_true')
    mode.add_argument('--stdin',action='store_true',help='read one explicitly supplied MC JSON from stdin, print aggregate only')
    args=p.parse_args()
    try: result=demo() if args.demo else timed_report(parse_mc(json.load(sys.stdin)))
    except Unsupported as e:
        print(json.dumps(dict(status='unsupported',message=str(e))));return 3
    except (Invalid,json.JSONDecodeError) as e:
        print(json.dumps(dict(status='invalid',message=str(e))));return 2
    print(json.dumps(result,ensure_ascii=True,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
