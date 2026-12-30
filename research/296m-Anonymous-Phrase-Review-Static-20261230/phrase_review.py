"""Advisory phrase review for anonymous integer-ms candidate sequences.

No audio, author reference, model, lane arrangement, chart I/O, or editing.
An observed-support bit is caller-supplied positive evidence only. False is
UNKNOWN, not a negative label or proof of absent musical sound.
"""
from __future__ import annotations
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Policy:
    # Review heuristics, not difficulty targets or legal chart thresholds.
    rapid_min_ms: int = 20
    rapid_max_ms: int = 180
    chain_min_points: int = 4
    chain_min_selected: int = 3
    isolated_gap_ms: int = 300
    isolation_context_ms: int = 1800
    density_window_ms: int = 1000
    density_step_ms: int = 500
    min_density_count_change: int = 4
    min_window_positive: int = 4
    max_candidates: int = 1_000_000
    max_review_boundaries: int = 20_000


def require(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def checked_policy(p: Policy):
    require(isinstance(p, Policy) and all(type(v) is int and v > 0 for v in vars(p).values()),
            "positive integer review configuration")
    require(p.rapid_min_ms <= p.rapid_max_ms and p.chain_min_points >= 4
            and p.chain_min_selected >= 3 and p.chain_min_selected <= p.chain_min_points
            and p.isolation_context_ms >= p.isolated_gap_ms,
            "conservative chain and isolation context")


def in_spans(spans, starts, lo, hi):
    """Whether the half-open [lo,hi) overlaps any nonoverlapping sorted span."""
    i = bisect_right(starts, lo)-1
    return bool((i >= 0 and spans[i][1] > lo)
                or (i+1 < len(spans) and spans[i+1][0] < hi))


def review_phrase(times_ms: Iterable[int], selected: Iterable[bool],
                  observed_support: Iterable[bool], start_ms: int, end_ms: int,
                  *, cuts_ms: Iterable[int] = (), protected_spans: Iterable[tuple[int,int]] = (),
                  policy: Policy = Policy()):
    """Return review-only flags, never a new candidate mask or a chart.

    Candidate IDs are ordinals of the original strictly increasing time vector.
    Selection and support are aligned Boolean masks. A support bit denotes
    *positive observed candidate evidence*, not an exact physical attack/voice
    label. Unconfirmed points may be legitimate. No reference chart is involved.
    Caller-supplied section/tempo cuts break all comparisons. Protected half-open
    spans, e.g. an intentional burst, recovery, held interval or accent, keep
    relevant observations in context_only instead of labeling them risks.
    """
    checked_policy(policy)
    t, sel, pos = tuple(times_ms), tuple(selected), tuple(observed_support)
    cuts = tuple(cuts_ms); spans = tuple(tuple(x)for x in protected_spans)
    require(type(start_ms) is type(end_ms) is int and start_ms < end_ms,
            "explicit integer half-open review interval")
    require(len(t)==len(sel)==len(pos)<=policy.max_candidates,
            "aligned original masks and candidate resource bound")
    require(all(type(x) is int and start_ms<=x<end_ms for x in t)
            and all(a<b for a,b in zip(t,t[1:])), "strict original integer candidate clock")
    require(all(type(x) is bool for x in sel+pos), "explicit Boolean masks only")
    require(all(type(x) is int and start_ms<x<end_ms for x in cuts)
            and all(a<b for a,b in zip(cuts,cuts[1:])), "strict interior section/tempo cuts")
    require(all(len(x)==2 and all(type(z) is int for z in x)
                and start_ms<=x[0]<x[1]<=end_ms for x in spans)
            and all(a[1]<=b[0]for a,b in zip(spans,spans[1:])), "strict protected half-open spans")
    starts = tuple(x[0]for x in spans)
    sections=(start_ms,*cuts,end_ms)
    p=policy
    boundary_count=sum(max(0,(b-a-2*p.density_window_ms)//p.density_step_ms+1)
                       if b-a>=2*p.density_window_ms else 0 for a,b in zip(sections,sections[1:]))
    require(boundary_count<=p.max_review_boundaries, "complete density review resource bound")
    selected_ids=tuple(i for i,x in enumerate(sel)if x)
    positive_ids=tuple(i for i,x in enumerate(pos)if x)
    supported_selected_ids=tuple(i for i in selected_ids if pos[i])
    st=tuple(t[i] for i in selected_ids)
    pt=tuple(t[i] for i in positive_ids)
    ct=tuple(t[i] for i in supported_selected_ids)
    flags=[];context=[];stats={"density_boundaries":0,"density_steps_with_insufficient_support":0,
                              "isolation_with_insufficient_context":0,
                              "positive_runs_considered":0}
    def put(kind,lo,hi,detail,reason=None):
        r=dict(kind=kind,span_ms=[lo,hi],evidence=detail,
               review_only=True,no_edit=True)
        if in_spans(spans,starts,lo,hi):
            r["context_reason"]="caller_protected_span";context.append(r)
        elif reason:
            r["context_reason"]=reason;context.append(r)
        else:flags.append(r)

    def count(v,lo,hi):
        return bisect_left(v,hi)-bisect_left(v,lo)

    # 1. Observed candidate chain (NOT invented rhythmic-grid hits).
    # Break at uncovered candidate evidence, a close ambiguity (<rapid_min),
    # a real long gap, and caller cuts. A whole selected rapid chain is not a risk.
    for a,b in zip(sections,sections[1:]):
        lo,hi=bisect_left(t,a),bisect_left(t,b)
        def check_run(left,right):
            if right-left<p.chain_min_points:return
            stats["positive_runs_considered"]+=1
            kept=sum(sel[left:right])
            if kept<p.chain_min_selected or kept*2<right-left:return
            i=left
            while i<right:
                if sel[i]:i+=1;continue
                j=i+1
                while j<right and not sel[j]:j+=1
                # Interior only, immediate observed supported anchors. Don't
                # extrapolate after last selected or invent an unobserved slot.
                if i>left and j<right and sel[i-1] and sel[j]:
                    put("interior_supported_candidate_gap",t[i-1],t[j]+1,
                        dict(unselected_candidate_ids=list(range(i,j)),
                             left_selected_candidate_id=i-1,right_selected_candidate_id=j,
                             observed_chain_points=right-left,selected_chain_points=kept,
                             gap_count=j-i,
                             positive_support_is_not_physical_attack_identity=True))
                i=j
        i=lo
        while i<hi:
            if not pos[i]:i+=1;continue
            j=i+1
            while j<hi and pos[j] and p.rapid_min_ms<=t[j]-t[j-1]<=p.rapid_max_ms:j+=1
            check_run(i,j)
            i=j

        # 2. An isolated selected row can be an authentic accent. Only an
        # unconfirmed isolated row with real observed surrounding context
        # gets an UNKNOWN review flag; a supported accent is context, not risk.
        x,y=bisect_left(st,a),bisect_left(st,b)
        for j in range(x+1,y-1):
            i=selected_ids[j];time=t[i]
            before,after=time-st[j-1],st[j+1]-time
            if min(before,after)<p.isolated_gap_ms:continue
            detail=dict(candidate_id=i,previous_selected_gap_ms=before,
                        next_selected_gap_ms=after,positive_support=pos[i])
            lo=max(a,time-p.isolation_context_ms);hi=min(b,time+p.isolation_context_ms+1)
            # Never assign lack of source evidence as a reason to remove a note.
            # Full context on both sides with two selected rows and >=1 positive
            # selected neighbor on each side; section edges and long lone rests
            # are undersupported rather than automatic anomalies.
            full=time-p.isolation_context_ms>=a and time+p.isolation_context_ms<b
            lc,rc=count(st,lo,time),count(st,time+1,hi)
            lp,rp=count(ct,lo,time),count(ct,time+1,hi)
            detail.update(left_context_selected=lc,right_context_selected=rc,
                          left_context_positive_selected=lp,right_context_positive_selected=rp)
            if pos[i]:
                put("isolated_selected_row",time,time+1,detail,"positive_supported_accent")
            elif full and min(lc,rc)>=2 and min(lp,rp)>=1:
                put("unconfirmed_isolated_selected_row",time,time+1,detail)
            else:
                stats["isolation_with_insufficient_context"]+=1

        # 3. Local *row selection* density, not head density or difficulty.
        # Equal, complete half-open windows within one section. A raw density
        # change is not a risk. Need stable positive support on both sides AND
        # a large discontinuity in coverage of those observed positive candidates.
        w=p.density_window_ms
        for q in range(a+w,b-w+1,p.density_step_ms):
            stats["density_boundaries"]+=1
            s0,s1=count(st,q-w,q),count(st,q,q+w)
            if abs(s1-s0)<p.min_density_count_change or max(s0,s1)<2*min(s0,s1):
                continue
            p0,p1=count(pt,q-w,q),count(pt,q,q+w)
            c0,c1=count(ct,q-w,q),count(ct,q,q+w)
            detail=dict(boundary_ms=q,left_window_ms=[q-w,q],right_window_ms=[q,q+w],
                        selected_rows=[s0,s1],positive_candidates=[p0,p1],
                        selected_positive_candidates=[c0,c1],
                        covered_positive_fractions=[[c0,p0],[c1,p1]],
                        direction=("increase"if s1>s0 else "decrease"))
            if min(p0,p1)<p.min_window_positive:
                # Rest-to-burst or burst-to-rest may legitimately have zero
                # support on one side. Do not turn this into a negative label.
                stats["density_steps_with_insufficient_support"]+=1
                put("row_density_transition",q-w,q+w,detail,"insufficient_observed_support")
                continue
            stable=2*max(p0,p1)<=3*min(p0,p1)
            # Compare fractions exactly as integers: >= half coverage swing,
            # same direction as the selection step. No floating point score.
            delta=c1*p0-c0*p1
            coverage_step=2*abs(delta)>=p0*p1 and delta*(s1-s0)>0
            if stable and coverage_step:
                put("row_density_coverage_step",q-w,q+w,detail)
            else:
                put("row_density_transition",q-w,q+w,detail,
                    "support_changes_or_coverage_step_not_established")

    # Reports only; explicitly distinguish risks from contextual observations.
    flags.sort(key=lambda f:(f["span_ms"],f["kind"]))
    context.sort(key=lambda f:(f["span_ms"],f["kind"]))
    return dict(review_only=True,no_added_deleted_or_moved_candidates=True,
                no_author_reference_or_source_identification=True,
                original_candidates=len(t),original_selected_rows=len(selected_ids),
                observed_positive_candidates=len(positive_ids),
                unconfirmed_selected_rows=len(selected_ids)-len(supported_selected_ids),
                sections=len(sections)-1,flags=flags,context_only=context,
                counters=stats,
                limitations=["Unconfirmed means UNKNOWN, not absent music.",
                             "No inference of missing candidates outside the supplied pool.",
                             "Row density is not head density, hand pressure or Dan difficulty.",
                             "Review flags are not physical onset labels or instructions to edit."])
