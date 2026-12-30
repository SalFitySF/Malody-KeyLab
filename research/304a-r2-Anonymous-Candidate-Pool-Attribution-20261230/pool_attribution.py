"""Anonymous, read-only P0/P1 candidate-pool attribution. Python standard library."""
from bisect import bisect_left
from collections import Counter, defaultdict
import argparse
import hashlib
import json
import re
import sys

SCHEMA = "keylab-pool-attribution-v1"
REPORT = "keylab-pool-attribution-report-v2"
CLOCK = "audio_relative_integer_us"
MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 40_000
MAX_CONTEXT = 8_000
MAX_ARMS = 4
MAX_DURATION = 24 * 3600 * 1_000_000
MAX_WORK = 12_000_000
TOKEN = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")


class Invalid(ValueError):
    """Stable caller-facing error code; does not echo input text."""


def require(ok, code):
    if not ok:
        raise Invalid(code)


def integer(v, lo, hi):
    return type(v) is int and lo <= v <= hi


def token(v):
    return type(v) is str and TOKEN.fullmatch(v) is not None


def fields(o, expected):
    return type(o) is dict and set(o) == set(expected)


def list_limit(v, limit):
    return type(v) is list and len(v) <= limit


def checked_rows(rows, start, end, candidate):
    require(list_limit(rows, MAX_ROWS), "ROWS_LIMIT")
    out = []
    seen = set()
    for r in rows:
        allowed = {"id", "t_us"}
        if candidate:
            allowed.add("features")
        require(type(r) is dict and {"id", "t_us"} <= set(r) <= allowed, "ROW_FIELDS")
        i, t = r["id"], r["t_us"]
        require(token(i), "EVENT_ID")
        require(i not in seen, "DUPLICATE_ID")
        require(integer(t, start, end - 1), "TIME_OUT_OF_BOUNDS")
        seen.add(i)
        rec = {"id": i, "t_us": t}
        if "features" in r:
            f = r["features"]
            ranges = {"confidence_ppm": (0, 1_000_000), "tonal_ppm": (0, 1_000_000),
                      "percussive_ppm": (0, 1_000_000), "rms_mdbfs": (-150_000, 10_000),
                      "rms_rise_mdb": (-150_000, 150_000)}
            require(type(f) is dict and set(f) <= set(ranges) | {"dynamics"}, "FEATURE_FIELDS")
            for k, v in f.items():
                if k == "dynamics":
                    require(type(v) is str and v in ("NORMAL", "FADE_IN_PROTECTED", "UNKNOWN"),
                            "DYNAMICS")
                else:
                    require(integer(v, *ranges[k]), "FEATURE_VALUE")
            rec["features"] = dict(f)
        out.append(rec)
    return sorted(out, key=lambda r: (r["t_us"], r["id"]))


def pool_digest(clock, start, end, rows):
    """SHA-256 over validated semantic records, insensitive to transport order."""
    require(clock == CLOCK and integer(start, 0, MAX_DURATION - 1)
            and integer(end, start + 1, MAX_DURATION), "CLOCK_OR_BOUNDS")
    canonical = {"schema": SCHEMA, "clock": clock, "start_us": start, "end_us": end,
                 "rows": checked_rows(rows, start, end, True)}
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=True,
                     allow_nan=False, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def pairs(pairs_):
    d = {}
    for k, v in pairs_:
        require(k not in d, "DUPLICATE_JSON_KEY")
        d[k] = v
    return d


def reject_constant(_):
    raise Invalid("NONFINITE_JSON")


def read_request(raw):
    require(len(raw) <= MAX_BYTES, "INPUT_LIMIT")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                      parse_constant=reject_constant)


def validate(obj, *, allow_missing_digest=False):
    required = {"schema", "clock", "start_us", "end_us", "pool", "reference_basis",
                "tolerance_us", "references", "anchors", "chains", "negative_spans", "arms"}
    require(fields(obj, required) and obj["schema"] == SCHEMA and obj["clock"] == CLOCK,
            "SCHEMA")
    start, end, tol = obj["start_us"], obj["end_us"], obj["tolerance_us"]
    require(integer(start, 0, MAX_DURATION - 1) and integer(end, start + 1, MAX_DURATION)
            and integer(tol, 0, 1_000_000), "CLOCK_OR_BOUNDS")
    require(type(obj["reference_basis"]) is str and obj["reference_basis"] in
            ("physical_synthetic", "anonymized_author", "anonymous_review"), "REFERENCE_BASIS")
    pool = obj["pool"]
    require(fields(pool, ("sha256", "rows")), "POOL_FIELDS")
    prow = checked_rows(pool["rows"], start, end, True)
    digest = pool_digest(CLOCK, start, end, prow)
    if not allow_missing_digest:
        require(type(pool["sha256"]) is str and HASH.fullmatch(pool["sha256"]) is not None
                and digest == pool["sha256"], "POOL_HASH_MISMATCH")
    else:
        require(pool["sha256"] is None and not obj["arms"], "FREEZE_ONLY_WITHOUT_ARMS")
    refs = checked_rows(obj["references"], start, end, False)
    by_ref = {r["id"]: r["t_us"] for r in refs}
    require(len({r["t_us"] for r in refs}) == len(refs), "REFERENCE_DUPLICATE_TIME")
    require(list_limit(obj["anchors"], MAX_CONTEXT)
            and all(token(i) and i in by_ref for i in obj["anchors"])
            and len(set(obj["anchors"])) == len(obj["anchors"]), "ANCHORS")
    require(list_limit(obj["chains"], MAX_CONTEXT), "CHAINS_LIMIT")
    groups = {"__anchors__": frozenset(obj["anchors"])}
    chain_seen = set()
    for c in obj["chains"]:
        require(fields(c, ("id", "reference_ids")) and token(c["id"])
                and c["id"] != "__anchors__" and c["id"] not in groups, "CHAIN_FIELDS")
        q = c["reference_ids"]
        require(list_limit(q, MAX_ROWS) and len(q) >= 2 and
                all(token(i) and i in by_ref for i in q) and
                all(by_ref[a] < by_ref[b] for a, b in zip(q, q[1:])) and
                not chain_seen.intersection(q), "CHAIN_REFERENCES")
        chain_seen.update(q)
        groups[c["id"]] = frozenset(q)
    neg = obj["negative_spans"]
    require(list_limit(neg, MAX_CONTEXT), "NEGATIVE_LIMIT")
    neg_rows = []
    rt = [r["t_us"] for r in refs]
    for n in neg:
        require(fields(n, ("start_us", "end_us", "kind")) and
                type(n["kind"]) is str and n["kind"] in ("verified_tail_noise", "verified_no_target"),
                "NEGATIVE_FIELDS")
        a, b = n["start_us"], n["end_us"]
        require(integer(a, start, end - 1) and integer(b, a + 1, end), "NEGATIVE_BOUNDS")
        j = bisect_left(rt, a - tol)
        require(j == len(rt) or rt[j] >= b + tol, "NEGATIVE_POSITIVE_CONFLICT")
        neg_rows.append((a, b, n["kind"]))
    neg_rows.sort()
    require(all(a[1] <= b[0] for a, b in zip(neg_rows, neg_rows[1:])), "NEGATIVE_OVERLAP")
    require(list_limit(obj["arms"], MAX_ARMS), "ARM_LIMIT")
    seen = set()
    by_id = {r["id"]: r for r in prow}
    arms = []
    for a in obj["arms"]:
        require(fields(a, ("id", "pool_sha256", "budget", "min_spacing_us", "selected")) and
                token(a["id"]) and a["id"] not in seen, "ARM_FIELDS")
        seen.add(a["id"])
        require(a["pool_sha256"] == digest, "ARM_HASH_MISMATCH")
        budget, gap = a["budget"], a["min_spacing_us"]
        require(budget is None or integer(budget, 0, MAX_ROWS), "BUDGET")
        require(integer(gap, 0, 1_000_000), "SPACING")
        chosen = checked_rows(a["selected"], start, end, False)
        require(budget is None or len(chosen) <= budget, "BUDGET_EXCEEDED")
        for r in chosen:
            require(r["id"] in by_id, "SELECTED_OUTSIDE_POOL")
            require(r["t_us"] == by_id[r["id"]]["t_us"], "SELECTED_TIME_DRIFT")
        require(all(b["t_us"] - a["t_us"] >= max(1, gap)
                    for a, b in zip(chosen, chosen[1:])), "SELECTED_COLLISION")
        arms.append((a["id"], budget, gap, chosen))
    return digest, prow, refs, groups, neg_rows, arms, tol


def components(p, r, tol):
    """Over-connected blocks of the merged timeline; cannot cut a valid edge."""
    markers = sorted([(t, 0, i) for i, t in enumerate(p)] +
                     [(t, 1, j) for j, t in enumerate(r)])
    cp, cr = [], []
    last = None
    for t, typ, q in markers:
        if last is not None and t - last > tol:
            yield cp, cr
            cp, cr = [], []
        (cp if typ == 0 else cr).append(q)
        last = t
    if cp or cr:
        yield cp, cr


def dp_counts(p, r, tol, with_error=False):
    """Global chronological maximum-cardinality DP and optional minimum L1 error."""
    n, m = len(p), len(r)
    a = [[0] * (m + 1) for _ in range(n + 1)]
    err = [0] * (m + 1)
    for i in range(1, n + 1):
        nxt = [0] * (m + 1)
        for j in range(1, m + 1):
            options = [(a[i-1][j], err[j]), (a[i][j-1], nxt[j-1])]
            dist = abs(p[i-1] - r[j-1])
            if dist <= tol:
                options.append((a[i-1][j-1] + 1, err[j-1] + dist))
            count, error = max(options, key=lambda z: (z[0], -z[1]))
            a[i][j] = count
            if with_error:
                nxt[j] = error
        err = nxt
    return a, err[-1]


def subset_bounds(p, r, tol, a, member):
    """Min/max covered members over ALL maximum-cardinality assignments."""
    m = len(r)
    lo, hi = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, len(p) + 1):
        nl, nh = [0] * (m + 1), [0] * (m + 1)
        for j in range(1, m + 1):
            best = a[i][j]
            opts = []
            if a[i-1][j] == best:
                opts.append((lo[j], hi[j]))
            if a[i][j-1] == best:
                opts.append((nl[j-1], nh[j-1]))
            if abs(p[i-1] - r[j-1]) <= tol and a[i-1][j-1] + 1 == best:
                add = int(member[j-1])
                opts.append((lo[j-1] + add, hi[j-1] + add))
            nl[j] = min(x[0] for x in opts)
            nh[j] = max(x[1] for x in opts)
        lo, hi = nl, nh
    return lo[-1], hi[-1]


class Work:
    def __init__(self):
        self.used = 0

    def take(self, n):
        self.used += n
        require(self.used <= MAX_WORK, "MATCH_WORK_LIMIT")


def stage(rows, refs, groups, neg, tol, work):
    p, r = [v["t_us"] for v in rows], [v["t_us"] for v in refs]
    reverse_groups = defaultdict(list)
    for key, ids in groups.items():
        for refid in ids:
            reverse_groups[refid].append(key)
    rstate = ["unavailable"] * len(r)
    pstate = ["unavailable"] * len(p)
    bounds = {key: [0, 0] for key in groups}
    total = error = 0
    for pi, ri in components(p, r, tol):
        if not pi or not ri:
            continue
        pc, rc = [p[i] for i in pi], [r[j] for j in ri]
        n, m = len(pc), len(rc)
        masks = defaultdict(set)
        for j, ri_ in enumerate(ri):
            for key in reverse_groups[refs[ri_]["id"]]:
                masks[key].add(j)
        cells = (n + 1) * (m + 1)
        # Both DP tables, per-vertex possibility/unmatched checks, and groups.
        work.take(cells * (5 + len(masks)))
        pre, minerr = dp_counts(pc, rc, tol, True)
        rev, _ = dp_counts(pc[::-1], rc[::-1], tol)
        k = pre[n][m]
        total += k
        error += minerr
        # A vertex belongs to some maximum matching iff there is a matching
        # edge with an optimal prefix and suffix. Unmatched uses a split cut.
        for j in range(m):
            possible = any(abs(pc[i] - rc[j]) <= tol and
                           pre[i][j] + 1 + rev[n-i-1][m-j-1] == k for i in range(n))
            omitted = any(pre[i][j] + rev[n-i][m-j-1] == k for i in range(n+1))
            rstate[ri[j]] = "ambiguous" if possible and omitted else (
                "guaranteed" if possible else "unavailable")
        for i in range(n):
            possible = any(abs(pc[i] - rc[j]) <= tol and
                           pre[i][j] + 1 + rev[n-i-1][m-j-1] == k for j in range(m))
            omitted = any(pre[i][j] + rev[n-i-1][m-j] == k for j in range(m+1))
            pstate[pi[i]] = "ambiguous" if possible and omitted else (
                "guaranteed" if possible else "unavailable")
        for key, idx in masks.items():
            lo, hi = subset_bounds(pc, rc, tol, pre, [j in idx for j in range(m)])
            bounds[key][0] += lo
            bounds[key][1] += hi
    gstats = {}
    for key, ids in groups.items():
        lo, hi = bounds[key]
        gstats[key] = {"reference_count": len(ids), "matched_lower": lo, "matched_upper": hi,
                       "guaranteed_complete": bool(ids) and lo == len(ids),
                       "possible_complete": bool(ids) and hi == len(ids)}
    negcount, abstain = Counter(), Counter()
    spans = [a for a, _, _ in neg]
    for t, status in zip(p, pstate):
        j = bisect_left(spans, t + 1) - 1
        if j >= 0 and t < neg[j][1]:
            negcount[neg[j][2]] += 1
        elif status != "guaranteed":
            abstain[status] += 1
    chains = [g for key, g in gstats.items() if key != "__anchors__"]
    report = {"candidate_count": len(p), "reference_count": len(r), "max_1to1_hits": total,
              "unmatched_reference_count": len(r) - total,
              "reference_recall": total / len(r) if len(r) else None,
              "minimum_total_abs_lag_us_among_max_matches": error,
              "ref_match_status": dict(Counter(rstate)),
              "candidate_match_status": dict(Counter(pstate)),
              "verified_negative_events": {kind: negcount[kind] for kind in
                                           ("verified_tail_noise", "verified_no_target")},
              "non_guaranteed_candidates_without_verified_negative_evidence": {
                  "unavailable": abstain["unavailable"], "ambiguous": abstain["ambiguous"]},
              "anchor_bounds": gstats["__anchors__"],
              "chain_bounds": {key: g for key, g in gstats.items() if key != "__anchors__"},
              "chains": {"total": len(chains),
                         "guaranteed_complete_lower_bound": sum(g["guaranteed_complete"] for g in chains),
                         "individually_possible_complete_upper_bound": sum(g["possible_complete"] for g in chains),
                         "joint_sharp_bounds_not_claimed": True}}
    return report, rstate


def feasible_hits(pool, refs, tolerance, budget, gap):
    """Exact maximum feasible hit count for validated, sorted rows (not min-lag)."""
    i = j = hits = 0
    last_time = None
    spacing = max(1, gap)
    while i < len(pool) and j < len(refs) and (budget is None or hits < budget):
        t = pool[i]["t_us"]
        r = refs[j]["t_us"]
        if (last_time is not None and t - last_time < spacing) or t < r - tolerance:
            i += 1
        elif r < t - tolerance:
            j += 1
        else:
            last_time = t
            hits += 1
            i += 1
            j += 1
    return hits


def audit(obj):
    digest, pool, refs, groups, neg, arms, tol = validate(obj)
    work = Work()
    ps, pv = stage(pool, refs, groups, neg, tol, work)
    all_arms = {}
    near = {}
    for name, budget, gap, selected in arms:
        ss, sv = stage(selected, refs, groups, neg, tol, work)
        raw, hits = ps["max_1to1_hits"], ss["max_1to1_hits"]
        feasible = feasible_hits(pool, refs, tol, budget, gap)
        require(raw >= feasible >= hits, "INTERNAL_FEASIBLE_INVARIANT")
        attr = {}
        for v, pstat, sstat in zip(refs, pv, sv):
            if pstat == "unavailable":
                cause = "p0_unavailable"
            elif sstat == "guaranteed":
                cause = "p1_guaranteed_matched"
            elif pstat == "guaranteed" and sstat == "unavailable":
                cause = "raw_guaranteed_selected_unavailable"
            else:
                cause = "identity_ambiguous"
            attr[v["id"]] = {"p0": pstat, "p1": sstat, "attribution": cause}
        g = max(1, gap)
        near[name] = sum(b["t_us"] - a["t_us"] < g for a, b in zip(pool, pool[1:]))
        all_arms[name] = {"budget": budget, "min_spacing_us": gap, "metrics": ss,
                          "selected_count": len(selected),
                          "raw_pool_hits": raw, "feasible_pool_hits": feasible,
                          "selected_hits": hits,
                          "raw_minus_selected": raw - hits,
                          "unavoidable_constraint_loss": raw - feasible,
                          "avoidable_reference_count_loss": feasible - hits,
                          "selected_over_raw": hits / raw if raw else None,
                          "selected_over_feasible": hits / feasible if feasible else None,
                          "per_reference": attr,
                          "attribution_counts": dict(Counter(x["attribution"] for x in attr.values()))}
    matched_conditions = len(arms) >= 2 and len({(b, g) for _, b, g, _ in arms}) == 1
    return {"schema": REPORT, "status": "review_only",
            "pool_sha256": digest, "reference_basis": obj["reference_basis"], "clock": CLOCK,
            "tolerance_us": tol, "p0": ps, "arms": all_arms,
            "same_declared_budget_and_spacing": matched_conditions,
            "same_actual_selected_count": len(arms) >= 2 and len({len(s) for _, _, _, s in arms}) == 1,
            "pool_adjacent_collision_pairs_by_arm_spacing": near,
            "limitations": ["Supplied positives are a reference timeline, not necessarily all desired onsets.",
                            "Assignment bounds range over all maximum-cardinality matches; lag metric uses minimal L1 tie-break.",
                            "Pool and selection use the same immutable ID/time pairs; identity ambiguity is explicit.",
                            "raw-feasible is unavoidable under the declared cap and spacing; feasible-selected concerns reference count only.",
                            "These two count losses have no per-reference attribution and do not measure musicality.",
                            "Equal declared caps and spacing do not guarantee equal actual selected counts.",
                            "Only explicitly verified negative spans count as negatives; other non-guaranteed candidates are unknown.",
                            "No inferred musical source labels, difficulty estimate, media I/O, or promotion."]}


def example():
    rows = [{"id": "c" + str(i), "t_us": t} for i, t in
            enumerate([100_000, 200_000, 300_000, 400_000, 450_000, 700_000, 900_000])]
    sha = pool_digest(CLOCK, 0, 1_000_000, rows)
    q = {"schema": SCHEMA, "clock": CLOCK, "start_us": 0, "end_us": 1_000_000,
         "pool": {"sha256": sha, "rows": rows}, "reference_basis": "physical_synthetic",
         "tolerance_us": 20_000,
         "references": [{"id": "r" + str(i), "t_us": t} for i, t in
                        enumerate([100_000, 200_000, 300_000, 400_000, 600_000])],
         "anchors": ["r0", "r4"], "chains": [{"id": "chain1", "reference_ids": ["r1", "r2", "r3"]}],
         "negative_spans": [{"start_us": 880_000, "end_us": 950_000, "kind": "verified_tail_noise"}],
         "arms": [{"id": "a", "pool_sha256": sha, "budget": 4, "min_spacing_us": 20_000,
                   "selected": [rows[i] for i in [0, 1, 3, 6]]},
                  {"id": "b", "pool_sha256": sha, "budget": 4, "min_spacing_us": 20_000,
                   "selected": rows[:4]}]}
    return q


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stdin", action="store_true", help="audit one bounded anonymous JSON request")
    mode.add_argument("--freeze", action="store_true", help="request with null pool.sha256 and no arms; returns digest")
    mode.add_argument("--example", action="store_true", help="emit abstract demonstration request")
    mode.add_argument("--demo", action="store_true", help="review abstract demonstration")
    args = p.parse_args(argv)
    try:
        if args.example:
            result = example()
        elif args.demo:
            result = audit(example())
        else:
            obj = read_request(sys.stdin.buffer.read(MAX_BYTES + 1))
            if args.freeze:
                digest, *_ = validate(obj, allow_missing_digest=True)
                result = {"schema": REPORT, "status": "pool_frozen_digest", "pool_sha256": digest}
            else:
                result = audit(obj)
        print(json.dumps(result, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=2))
        return 0
    except Invalid as e:
        print(json.dumps({"schema": REPORT, "status": "invalid", "code": str(e)}))
        return 2
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        print(json.dumps({"schema": REPORT, "status": "invalid", "code": "MALFORMED_REQUEST"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
