"""Read-only, caller-explicit editorial choices on anonymous candidate times.

No audio, labels, model, chart parsing or lane arrangement. The three plans
are illustrative alternatives, not a selection policy or a difficulty scale.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import json
from pathlib import Path
import sys

# Reuse the existing bounded anonymous JSON reader and advisory phrase review.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent /
                       "297s-Anonymous-Review-Sidecar-20261230"))
from review_cli import (MAX_INPUT_BYTES, MAX_CANDIDATES, MAX_CONTEXT_ITEMS,
                        Policy, read_request, review_phrase,
                        validate as validate_review, SCHEMA as REVIEW_SCHEMA)
from phrase_review import in_spans

SCHEMA = "keylab-phrase-intent-v1"
REPORT = "keylab-phrase-intent-report-v1"
INTENTS = ("backbone", "natural", "full")
REQUIRED = frozenset(("schema", "clock", "keys", "start_ms", "end_ms",
                      "intent", "times_ms", "selected", "observed_support",
                      "must_keep", "optional", "cuts_ms", "protected_spans",
                      "rest_spans", "focus_spans", "boundary_guard_ms",
                      "competition_gap_ms"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def span_list(value, start, end):
    require(type(value) is list and len(value) <= MAX_CONTEXT_ITEMS,
            "bounded context spans")
    require(all(type(x) is list and len(x) == 2 and
                all(type(y) is int for y in x) and start <= x[0] < x[1] <= end
                for x in value), "explicit integer half-open spans")
    require(all(x[1] <= y[0] for x, y in zip(value, value[1:])),
            "ordered nonoverlapping spans within each list")
    return tuple(tuple(x) for x in value)


def merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return tuple(out)


def close(t, sorted_times, gap):
    """A candidate is too close only if distance is strictly < caller gap."""
    j = bisect_left(sorted_times, t)
    return ((j < len(sorted_times) and sorted_times[j] - t < gap) or
            (j > 0 and t - sorted_times[j-1] < gap))


def report(obj):
    require(type(obj) is dict and set(obj) == REQUIRED and
            obj["schema"] == SCHEMA and obj["intent"] in INTENTS,
            "exact intent request and explicit intent")
    # Use the existing sidecar to check common schema and resource limits.
    review_obj = {k: obj[k] for k in ("clock", "keys", "start_ms", "end_ms",
                  "times_ms", "selected", "observed_support", "cuts_ms",
                  "protected_spans")}
    review_obj["schema"] = REVIEW_SCHEMA
    start, end = validate_review(review_obj)
    t, sel, pos = (tuple(obj[k]) for k in
                   ("times_ms", "selected", "observed_support"))
    require(all(type(x) is int and start <= x < end for x in t) and
            all(a < b for a, b in zip(t, t[1:])), "exact candidate clock")
    require(all(type(x) is bool for x in sel + pos), "Boolean selection and support")
    for k in ("must_keep", "optional"):
        require(type(obj[k]) is list and len(obj[k]) == len(t) and
                all(type(x) is bool for x in obj[k]), "explicit aligned Boolean permissions")
    req, opt = tuple(obj["must_keep"]), tuple(obj["optional"])
    require(all(not r or (s and not o) for r, s, o in zip(req, sel, opt)),
            "required backbone must be original and cannot also be optional")
    cuts = tuple(obj["cuts_ms"])
    require(all(type(x) is int and start < x < end for x in cuts) and
            all(a < b for a, b in zip(cuts, cuts[1:])), "ordered interior cuts")
    protect = span_list(obj["protected_spans"], start, end)
    rest = span_list(obj["rest_spans"], start, end)
    guard, gap = obj["boundary_guard_ms"], obj["competition_gap_ms"]
    require(type(guard) is int and 0 <= guard <= 1000 and
            type(gap) is int and 0 <= gap <= 1000,
            "caller boundary/competition distances, bounded to 1000ms")
    # Positive time support does not override explicitly intentional rest.
    rest_starts = tuple(x[0] for x in rest)
    require(not any(s and in_spans(rest, rest_starts, x, x+1)
                    for x, s in zip(t, sel)), "original selection contradicts explicit rest")
    focus = obj["focus_spans"]
    require(type(focus) is list and len(focus) <= MAX_CONTEXT_ITEMS,
            "bounded focus spans")
    focus_by_kind = {k: [] for k in ("weak", "fast", "boundary")}
    for f in focus:
        require(type(f) is dict and set(f) == {"kind", "span_ms"} and
                type(f["kind"]) is str and f["kind"] in focus_by_kind,
                "explicit caller focus kind, not inferred physical label")
        focus_by_kind[f["kind"]].append(f["span_ms"])
    for v in focus_by_kind.values():
        span_list(v, start, end)
    # Lock all selected AND unselected states in protection/rest and guard
    # regions. The integer guard is inclusive around each supplied boundary.
    boundaries = (start, *cuts, end)
    edges = tuple((max(start, q-guard), min(end, q+guard+1))
                  for q in boundaries)
    locked = merge((*protect, *rest, *(s for s in edges if s[0] < s[1])))
    locked_starts = tuple(x[0] for x in locked)
    # Do not borrow a backbone from across an explicit protected/rest section.
    # Segments here are caller cuts plus hard lock edges, not learned phrases.
    breaks = tuple(sorted(set(boundaries).union(
        q for span in locked for q in span)))
    anchor_segments = {bisect_right(breaks, x)-1
                       for x, r in zip(t, req)
                       if r and not in_spans(locked, locked_starts, x, x+1)}
    original = tuple(i for i, s in enumerate(sel) if s)
    original_times = tuple(t[i] for i in original)
    remove, add_candidates = [], []
    blocked = Counter()
    for i, x in enumerate(t):
        if not opt[i]:
            continue
        if in_spans(locked, locked_starts, x, x+1):
            blocked["locked_or_intentional_rest"] += 1
        elif not pos[i]:
            blocked["unknown_support_no_change"] += 1
        elif sel[i]:
            if bisect_right(breaks, x)-1 not in anchor_segments:
                blocked["no_explicit_backbone_in_same_unlocked_segment"] += 1
                continue
            # An optional selected row beside another selected row within the
            # caller ambiguity distance is not independently editable here.
            j = bisect_left(original_times, x)
            near = ((j > 0 and x-original_times[j-1] < gap) or
                    (j+1 < len(original_times) and original_times[j+1]-x < gap))
            if near:
                blocked["original_near_competition"] += 1
            else:
                remove.append(i)
        elif close(x, original_times, gap):
            blocked["near_original_selection"] += 1
        else:
            add_candidates.append(i)
    # No arbitrary choice between competing optional additions. Keep all of
    # these alternatives out of the full example rather than pick a time.
    add = []
    for j, i in enumerate(add_candidates):
        x = t[i]
        if ((j > 0 and x-t[add_candidates[j-1]] < gap) or
            (j+1 < len(add_candidates) and t[add_candidates[j+1]]-x < gap)):
            blocked["competing_supported_additions"] += 1
        else:
            add.append(i)
    rem, plus = set(remove), set(add)
    ids = {"backbone": tuple(i for i in original if i not in rem),
           "natural": original,
           "full": tuple(i for i in range(len(t)) if sel[i] or i in plus)}
    for q in ids.values():
        chosen = set(q)
        require(all(i in chosen for i, r in enumerate(req) if r),
                "backbone preservation")
    policy = Policy(max_candidates=MAX_CANDIDATES)
    plans = {}
    for name, q in ids.items():
        chosen = set(q)
        mask = tuple(i in chosen for i in range(len(t)))
        # Advisory review of each independent example, not editing or
        # ranking. Merge protection and rest/edge locks for context.
        review = review_phrase(t, mask, pos, start, end, cuts_ms=cuts,
                               protected_spans=locked, policy=policy)
        plans[name] = {
            "candidate_ids": list(q), "times_ms": [t[i] for i in q],
            "row_count": len(q), "removed_original_ids": list(remove) if name=="backbone" else [],
            "added_supported_ids": list(add) if name=="full" else [],
            "phrase_review": review,
            "pressure_status": "requires_separate_explicit_lane_geometry_review",
            "not_a_difficulty_or_playability_estimate": True}
    # Focus entries describe actual available choices only. An empty zone is
    # not a deficit; the caller can protect weak/fast sections explicitly.
    rm_t, ad_t = tuple(t[i] for i in remove), tuple(t[i] for i in add)
    focus_options = []
    for f in focus:
        a, b = f["span_ms"]
        nrm = bisect_left(rm_t, b)-bisect_left(rm_t, a)
        nad = bisect_left(ad_t, b)-bisect_left(ad_t, a)
        if nrm or nad:
            focus_options.append({"kind": f["kind"], "span_ms": [a,b],
                                  "optional_removals": nrm, "optional_additions": nad,
                                  "caller_context_only": True})
    return {"schema": REPORT, "status": "proposal_report_only",
            "requested_intent": obj["intent"], "clock": obj["clock"],
            "keys": obj["keys"], "start_ms": start, "end_ms": end,
            "plans": plans, "focus_choices": focus_options,
            "choice_space": {"possible_removals": len(remove),
                             "possible_additions": len(add),
                             "no_variation_available": not (remove or add),
                             "blocked_optional_counts": dict(sorted(blocked.items()))},
            "no_clock_shift_no_new_candidate_time_no_mutation_or_deployment": True,
            "limitations": [
                "Natural is the original selection exactly; variants are optional illustrations, not recommendations.",
                "Only caller-permitted positive observations may change. UNKNOWN is not absence or an error; preserve existing UNKNOWN.",
                "Backbone requires explicit original anchors in the same unlocked segment; no automatic musical importance score.",
                "Explicit rests, protection and section boundary guards preserve original choices. Near competition is an unresolved editorial constraint, not a universal rhythm rule.",
                "Full includes only supported noncompeting permitted additions; does not fill a quota or extrapolate.",
                "Focus spans are caller context, not source labels. Empty choice space is legitimate.",
                "Rows are not key count, motor pressure, playability or difficulty. Review each realized 4K/6K geometry separately.",
                "No author reference, lane layout, audio, model, training, chart material or automatic output."]}


def example():
    # Arbitrary nonmusic integer fixtures.
    return {"schema": SCHEMA, "clock": "audio_relative_integer_ms", "keys": 4,
            "start_ms": 0, "end_ms": 1000, "intent": "natural",
            "times_ms": [100,200,300,400,500,600,700,800,950],
            "selected": [True,False,True,False,True,False,False,False,True],
            "observed_support": [True,True,True,True,False,False,True,True,True],
            "must_keep": [True,False,False,False,False,False,False,False,True],
            "optional": [False,True,True,True,True,True,True,True,False],
            "cuts_ms": [], "protected_spans": [[680,720]], "rest_spans": [[790,900]],
            "focus_spans": [{"kind":"weak","span_ms":[150,450]},
                            {"kind":"fast","span_ms":[680,900]}],
            "boundary_guard_ms": 20, "competition_gap_ms": 30}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--stdin", action="store_true", help="one bounded anonymous JSON request")
    m.add_argument("--example", action="store_true", help="emit a synthetic request")
    m.add_argument("--demo", action="store_true", help="show synthetic choices")
    args = p.parse_args(argv)
    try:
        result = (example() if args.example else report(example()) if args.demo
                  else report(read_request(sys.stdin.buffer.read(MAX_INPUT_BYTES+1))))
        print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
        return 0
    except (ValueError, TypeError, OverflowError, RecursionError, KeyError):
        print(json.dumps({"schema": REPORT, "status": "invalid_request",
                          "message": "Check explicit schema, bounds, permissions and contexts."}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
