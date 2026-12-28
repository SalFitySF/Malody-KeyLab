"""4K pressure-controller experiment, not a default generator or a chart exporter.
A phrase curator supplies an existing timed row/width sequence and musical cues;
this reranks only legal *lanes* on cited rows. Units: integer microseconds.
Uses no networks, models, audio, or third-party packages. Python >=3.10.
"""
from __future__ import annotations
import argparse, bisect, itertools, json, math, statistics, zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

@dataclass(frozen=True)
class Row:
    t: int
    cols: tuple
    holds: tuple = ()   # (lane, end in usec); fixed even in experimental arrangements

@dataclass(frozen=True)
class Cue:
    lo: int
    hi: int
    kind: str          # 'one_hand', 'burst', 'stamina'
    hand: int          # 0=left, 1=right; an authored request, not inferred from tempo
    anchors: frozenset # existing rows in this half-open region with evidence
    evidence: str      # identifies the audible source / arrangement reason
    strength: float = 1.0

class Invalid(ValueError): pass

def valid(rows, bpm=158, keys=4):
    if keys != 4: raise Invalid("4K pilot only; never touches 6K")
    if type(bpm) not in (int,float) or not math.isfinite(bpm) or bpm <= 0: raise Invalid("invalid tempo")
    active=[-1]*keys; prev=-1; release_ties=0
    for row in rows:
        if type(row.t) is not int or row.t<=prev or row.t<0: raise Invalid("negative, duplicate or out-of-order row time")
        prev=row.t
        if (not row.cols or any(type(c) is not int or not 0<=c<keys for c in row.cols) or
            len(row.cols)!=len(set(row.cols))): raise Invalid("invalid or duplicate lane/head")
        hc=set()
        for c,e in row.holds:
            if type(c) is not int or c not in row.cols or c in hc or type(e) is not int or e<=row.t: raise Invalid("invalid LN head/tail")
            hc.add(c)
        for c in row.cols:
            if active[c]>row.t: raise Invalid("head inside held lane")
            if active[c]==row.t: release_ties+=1
        for c,e in row.holds: active[c]=e
    if not rows: raise Invalid("empty chart")
    return release_ties  # exact-tail restrikes: interoperability REVIEW, not blanket deletion

def check_cues(rows,cues):
    times={r.t for r in rows}; previous_end=-1
    for cue in cues:
        if (type(cue.lo) is not int or type(cue.hi) is not int or cue.lo<0 or cue.lo>=cue.hi or
            cue.lo<previous_end or cue.kind not in ('one_hand','burst','stamina') or cue.hand not in (0,1)
            or type(cue.strength) not in (int,float) or not math.isfinite(cue.strength) or not 0<cue.strength<=1
            or not isinstance(cue.evidence,str) or not cue.evidence.strip() or not cue.anchors
            or any(t not in times or not cue.lo<=t<cue.hi for t in cue.anchors)):
            raise Invalid("unanchored, invalid or overlapping phrase cue; keep reference unchanged")
        previous_end=cue.hi

def arrange(rows, cues=(), bpm=158):
    """Opt-in shadow arrangement. Without cues, identical. Never inserts/deletes/moves
    heads, changes row width, edits or omits a hold, or promotes itself to default.
    Selection never sees target Dan or BPM when scoring legal masks."""
    valid(rows,bpm); check_cues(rows,cues)
    by_t={t:q for q in cues for t in q.anchors}
    until=[-1]*4; done=[]; last=[None]*4; ncue={}
    for r in rows:
        hold={c for c,e in r.holds}; legal=[c for c in range(4) if until[c]<=r.t]
        q=by_t.get(r.t)
        if not q: cols=r.cols
        else:
            idx=ncue.get(q,0); ncue[q]=idx+1; side={2*q.hand,2*q.hand+1}
            # A light prior keeps familiar flow; ratios below are artistic proposal weights,
            # never hard maxima. Twin-finger lead/answer or an optional local pulse,
            # not a global forced style or a uniform pair of repeated keys.
            pivot=2*q.hand+(idx//2)%2
            def score(combo):
                cs=set(combo); side_count=len(cs & side)
                baseline=len(cs & set(r.cols))*.35
                recent={c for c in range(4) if last[c] is not None and 0<r.t-last[c]<=155000}
                if q.kind=='one_hand':
                    intent=1.8*side_count+.3*(pivot in cs)
                elif q.kind=='burst':
                    intent=.8*(pivot in cs)+.9*len(cs & recent)+.40*side_count
                else: # stamina: keep load on the phrase's chosen hand but trade lead in cells
                    intent=.90*side_count+.85*(pivot in cs)+.30*len(cs & recent)
                return (round(baseline+q.strength*intent,7),cs==set(r.cols),tuple(-x for x in combo))
            opts=[cs for cs in itertools.combinations(legal,len(r.cols)) if hold.issubset(cs)]
            if not opts: raise Invalid("internal: no legal placement for anchored row")
            cols=max(opts,key=score)
        done.append(Row(r.t,tuple(cols),r.holds))
        for c in cols: last[c]=r.t
        for c,e in r.holds: until[c]=e
    valid(done,bpm)
    return done

def peak(ts,span):
    return max((bisect.bisect_left(ts,t+span)-i for i,t in enumerate(ts)),default=0)*1_000_000/span

def profile(rows,bpm=158):
    ties=valid(rows,bpm)
    ts=[r.t for r in rows for _ in r.cols]; hands=[[] for _ in range(2)]; lane=[[] for _ in range(4)]
    for r in rows:
        for c in r.cols: hands[c//2].append(r.t); lane[c].append(r.t)
    pairs=[b-a for l in lane for a,b in zip(l,l[1:])]
    released=[-1]*4; rg=[]
    for r in rows:
        for c in r.cols:
            if released[c]>=0: rg.append(r.t-released[c]); released[c]=-1
        for c,tail in r.holds: released[c]=tail
    win=[bisect.bisect_left(ts,p+1_000_000)-bisect.bisect_left(ts,p) for p in range(ts[0],ts[-1]-1_000_000+1,250000)]
    longest=max((sum(1 for _ in g)*.25 for yes,g in itertools.groupby(v>=16 for v in win) if yes),default=0)
    return dict(rows=len(rows),heads=len(ts),density_head_span=round(len(ts)*1_000_000/(ts[-1]-ts[0]),3) if ts[-1]>ts[0] else None,
                peak_2s=peak(ts,2_000_000),peak_5s=peak(ts,5_000_000),peak_hand_1s=max(peak(h,1_000_000) for h in hands),
                sustained_16_run_s=longest,min_same_lane_ms=round(min(pairs)/1000,3) if pairs else None,
                pairs_under_180ms=sum(x<180000 for x in pairs),exact_release_review=ties,
                post_LN_gaps_under_90ms=sum(x<90000 for x in rg),min_release_to_head_ms=round(min(rg)/1000,3) if rg else None,
                triple_or_wider_row_fraction=round(sum(len(r.cols)>=3 for r in rows)/len(rows),4))
