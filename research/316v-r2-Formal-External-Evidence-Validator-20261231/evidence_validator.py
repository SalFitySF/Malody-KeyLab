"""316v: generic external-candidate evidence validation (standard library only).

No audio, model execution, external retrieval, or identity attestation. Trust pins are
caller-owned, outside the submitted envelope. Strict consistency is not security isolation.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = "keylab-formal-external-evidence-v1"
REPORT = "keylab-formal-external-evidence-report-v1"
POLICY = "strict_event_intent_v1"
MAX_ROWS = 40_000
MAX_BYTES = 8 * 1024 * 1024
MAX_ARMS = 4
MAX_NS = 24 * 3600 * 1_000_000_000
MAX_LEGACY_US = 24 * 3600 * 1_000_000
HASH = re.compile(r"[a-f0-9]{64}\Z")
TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
EVENT_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
HARD = {"TRUNCATION_ARTIFACT", "ABSTAIN"}
VALIDITY = HARD | {"VALID_ONSET", "UNCERTAIN_EVENT", "LOW_CONFIDENCE_CANDIDATE"}
ROLES = {"UNKNOWN", "TONAL_MELODY", "PERCUSSIVE_DRUM", "REARTICULATION",
         "VOCAL_LIKE_CANDIDATE", "OTHER_ACOUSTIC"}
CERTAINTY = {"OBSERVED_ACOUSTIC", "SOURCE_UNCERTAIN", "SOURCE_ABSTAIN"}
INTENTS = {"natural", "backbone", "expanded", "voice_focus"}
REF_ROLES = {"REQUIRED_PHYSICAL_EVENT", "REQUIRED_REFERENCE_EVENT", "OPTIONAL_EXPRESSION"}


class Invalid(ValueError):
    """Stable error code without echoing untrusted payload."""


def need(ok, code):
    if not ok:
        raise Invalid(code)


def integer(v, lo, hi):
    return type(v) is int and lo <= v <= hi


def token(v):
    return type(v) is str and TOKEN.fullmatch(v) is not None


def hash64(v):
    return type(v) is str and HASH.fullmatch(v) is not None


def obj_fields(o, names, code):
    need(type(o) is dict and set(o) == set(names), code)


def bounded_list(v, limit, code):
    need(type(v) is list and len(v) <= limit, code)


def canonical_bytes(o):
    try:
        return json.dumps(o, sort_keys=True, ensure_ascii=True, allow_nan=False,
                          separators=(",", ":")).encode("ascii")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise Invalid("NONCANONICAL_JSON") from exc


def digest(o):
    return hashlib.sha256(canonical_bytes(o)).hexdigest()


def _dupes(pairs):
    d = {}
    for k, v in pairs:
        need(k not in d, "DUPLICATE_JSON_KEY")
        d[k] = v
    return d


def _constant(_):
    raise Invalid("NONFINITE_JSON")


def read_json(raw):
    need(type(raw) is bytes and len(raw) <= MAX_BYTES, "INPUT_LIMIT")
    try:
        o = json.loads(raw.decode("utf-8"), object_pairs_hook=_dupes,
                       parse_constant=_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, Invalid):
            raise
        raise Invalid("INVALID_JSON") from exc
    return o


def us_of_ns(t):
    """Nearest integer microsecond, half-up, on nonnegative audio-relative ns."""
    return (t + 500) // 1000


def clock_checked(c):
    obj_fields(c, ("basis", "start_us", "end_us", "start_ns", "end_ns", "rounding"), "CLOCK_FIELDS")
    need(c["basis"] == "audio_relative_integer_us" and c["rounding"] == "NS_TO_US_HALF_UP",
         "CLOCK_FORMAT")
    need(type(c["start_us"]) is int and c["start_us"] == 0 and
         type(c["start_ns"]) is int and c["start_ns"] == 0 and
         integer(c["end_ns"], 1, MAX_NS) and
         type(c["end_us"]) is int and c["end_us"] == us_of_ns(c["end_ns"] - 1) + 1,
         "CLOCK_BOUNDS")
    # Preserve the public integer-us geometry domain; do not truncate the exact clock.
    need(c["end_us"] <= MAX_LEGACY_US, "LEGACY_CLOCK_DURATION_LIMIT")
    return dict(c)


def point(r, c, fields, code):
    obj_fields(r, fields, code)
    need(type(r["id"]) is str and EVENT_TOKEN.fullmatch(r["id"]) is not None, "EVENT_ID")
    need(integer(r["t_ns"], 0, c["end_ns"] - 1) and
         integer(r["t_us"], 0, c["end_us"] - 1), "EVENT_BOUNDS")
    need(r["t_us"] == us_of_ns(r["t_ns"]), "DUAL_CLOCK_MISMATCH")
    return dict(r)


POINT_FIELDS = ("id", "t_us", "t_ns")
ROW_FIELDS = POINT_FIELDS + ("confidence_ppm", "event_validity", "source_role", "source_certainty")


def checked_points(rows, c, kind):
    bounded_list(rows, MAX_ROWS, "ROW_LIMIT")
    seen = set()
    out = []
    for r in rows:
        fields = (ROW_FIELDS if kind == "candidate" else POINT_FIELDS + ("role",)
                  if kind == "reference" else POINT_FIELDS)
        x = point(r, c, fields, "ROW_FIELDS")
        need(x["id"] not in seen, "DUPLICATE_ID")
        seen.add(x["id"])
        if kind == "candidate":
            need(integer(x["confidence_ppm"], 0, 1_000_000), "CONFIDENCE")
            need(type(x["event_validity"]) is str and x["event_validity"] in VALIDITY,
                 "EVENT_VALIDITY")
            need(type(x["source_role"]) is str and x["source_role"] in ROLES, "SOURCE_ROLE")
            need(type(x["source_certainty"]) is str and x["source_certainty"] in CERTAINTY,
                 "SOURCE_CERTAINTY")
        if kind == "reference":
            need(type(x["role"]) is str and x["role"] in REF_ROLES, "REFERENCE_ROLE")
        out.append(x)
    out.sort(key=lambda x: (x["t_ns"], x["id"]))
    if kind == "reference":
        need(len({r["t_ns"] for r in out}) == len(out), "DUPLICATE_REFERENCE_TIME")
    return out


def geometric_rows(rows):
    return sorted([{"id": r["id"], "t_us": r["t_us"],
                    "features": {"confidence_ppm": r["confidence_ppm"]}} for r in rows],
                  key=lambda r: (r["t_us"], r["id"]))


def geometric_digest(clock, rows):
    """Public 304a-r2 compatible geometry, intentionally not evidence identity."""
    return digest({"schema": "keylab-pool-attribution-v1",
                   "clock": clock["basis"], "start_us": clock["start_us"],
                   "end_us": clock["end_us"], "rows": geometric_rows(rows)})


def producer_checked(p):
    obj_fields(p, ("id", "version", "code_sha256", "weights_sha256"), "PRODUCER_FIELDS")
    need(token(p["id"]) and token(p["version"]), "PRODUCER_ID_VERSION")
    need(hash64(p["code_sha256"]) and hash64(p["weights_sha256"]), "PRODUCER_COMPONENT_DIGEST")
    return dict(p)


def raw_capture_digest(clock, producer, raw_rows, source_key):
    return digest({"clock": clock, "producer": producer, "stage": "pre_nms",
                   "count": len(raw_rows), "rows": raw_rows, "source_key": source_key})


def checked_raw(raw, c, p):
    obj_fields(raw, ("state", "count", "rows", "source_key", "capture_sha256"), "RAW_FIELDS")
    state = raw["state"]
    need(state in ("OBSERVED", "NOT_OBSERVABLE"), "RAW_STATE")
    cnt = raw["count"]
    need(cnt is None or integer(cnt, 0, MAX_ROWS), "RAW_COUNT")
    if state == "NOT_OBSERVABLE":
        need(raw["rows"] is None and raw["source_key"] is None and raw["capture_sha256"] is None,
             "UNOBSERVED_RAW_CONTRADICTION")
        return dict(raw)
    rows = checked_points(raw["rows"], c, "candidate")
    need(cnt == len(rows) and type(cnt) is int, "RAW_COUNT_MISMATCH")
    src = raw["source_key"]
    obj_fields(src, ("kind", "artifact_id", "producer_id"), "RAW_SOURCE_FIELDS")
    need(src["kind"] == "COMPLETE_PRE_NMS_EXPORT" and token(src["artifact_id"]) and
         src["producer_id"] == p["id"], "RAW_SOURCE_ID")
    need(hash64(raw["capture_sha256"]) and
         raw["capture_sha256"] == raw_capture_digest(c, p, rows, src), "RAW_CAPTURE_DIGEST")
    return {"state": state, "count": cnt, "rows": rows, "source_key": dict(src),
            "capture_sha256": raw["capture_sha256"]}


def migrations_checked(migrations, raw, export):
    bounded_list(migrations, MAX_ROWS, "MIGRATION_LIMIT")
    if raw["state"] != "OBSERVED":
        need(not migrations, "MIGRATION_SOURCE_NOT_OBSERVABLE")
        return [], False
    rm = {r["id"]: r for r in raw["rows"]}
    um = {r["id"]: r for r in export}
    changed = {i for i, r in um.items() if rm.get(i) != r}
    seen, used = set(), set()
    out = []
    for m in migrations:
        obj_fields(m, ("kind", "source_id", "source_t_ns", "target_id", "target_t_ns"),
                   "MIGRATION_FIELDS")
        target, source = m["target_id"], m["source_id"]
        need(token(target) and target in changed and target not in seen, "MIGRATION_TARGET")
        need(type(m["target_t_ns"]) is int and m["target_t_ns"] == um[target]["t_ns"],
             "MIGRATION_TARGET_CLOCK")
        seen.add(target)
        kind = m["kind"]
        if kind == "NEW_POINT":
            need(source is None and m["source_t_ns"] is None and target not in rm, "NEW_POINT_SOURCE")
        elif kind in ("RELOCALIZED", "RECLASSIFIED"):
            need(token(source) and source in rm and source not in used, "MIGRATION_SOURCE")
            need(type(m["source_t_ns"]) is int and m["source_t_ns"] == rm[source]["t_ns"],
                 "MIGRATION_SOURCE_CLOCK")
            used.add(source)
            need(source not in um or um[source] != rm[source], "MIGRATION_SOURCE_RETAINED")
            if kind == "RECLASSIFIED":
                need(source == target and rm[source]["t_ns"] == um[target]["t_ns"],
                     "RECLASSIFICATION_CLOCK")
            else:
                need(source != target or rm[source]["t_ns"] != um[target]["t_ns"],
                     "RELOCALIZATION_NO_CHANGE")
        else:
            raise Invalid("MIGRATION_KIND")
        out.append(dict(m))
    need(seen == changed, "EXPORT_NOT_EXACT_RAW_SUBSET")
    return sorted(out, key=lambda r: r["target_id"]), not changed


def semantic_payload(c, p, raw, export, migrations):
    return {"schema": SCHEMA, "clock": c, "producer": p, "raw": raw,
            "export": {"stage": "POST_NMS_EXPORT", "count": len(export), "rows": export},
            "migrations": migrations}


def snapshot_digest(c, p, raw, export, migrations, canonical_sha, producer_sha):
    return digest({"semantic": semantic_payload(c, p, raw, export, migrations),
                   "canonical_pool_sha256": canonical_sha, "producer_pool_sha256": producer_sha,
                   "eligibility_policy": POLICY})


def eligible(row, intent):
    return row["event_validity"] == "VALID_ONSET" or (
        intent == "expanded" and row["event_validity"] == "UNCERTAIN_EVENT")


def dual_gap(a, b, gap_us, gap_ns):
    return b["t_us"] - a["t_us"] >= max(1, gap_us) and b["t_ns"] - a["t_ns"] >= max(1, gap_ns)


ARM_FIELDS = ("id", "intent", "mode", "budget", "min_spacing_us", "min_spacing_ns",
              "pool_sha256", "snapshot_sha256", "selected")


def checked_arms(arms, c, export, canonical, snapshot):
    bounded_list(arms, MAX_ARMS, "ARM_LIMIT")
    seen = set()
    by_id = {r["id"]: r for r in export}
    out = []
    for a in arms:
        obj_fields(a, ARM_FIELDS, "ARM_FIELDS")
        need(token(a["id"]) and a["id"] not in seen, "ARM_ID")
        seen.add(a["id"])
        need(type(a["intent"]) is str and a["intent"] in INTENTS, "ARM_INTENT")
        mode, budget = a["mode"], a["budget"]
        need(mode in ("NATURAL", "UPPER_CAP", "DIAGNOSTIC_QUOTA"), "ARM_MODE")
        need((mode == "NATURAL" and budget is None) or
             (mode != "NATURAL" and integer(budget, 0, MAX_ROWS)), "BUDGET")
        need(integer(a["min_spacing_us"], 0, 1_000_000) and
             integer(a["min_spacing_ns"], 0, 1_000_000_000), "SPACING")
        need(a["pool_sha256"] == canonical and a["snapshot_sha256"] == snapshot, "ARM_PIN_MISMATCH")
        sel = checked_points(a["selected"], c, "selected")
        need(budget is None or len(sel) <= budget, "BUDGET_EXCEEDED")
        for s in sel:
            q = by_id.get(s["id"])
            need(q is not None, "SELECTED_OUTSIDE_EXPORT")
            need((s["t_ns"], s["t_us"]) == (q["t_ns"], q["t_us"]), "SELECTED_CLOCK_DRIFT")
            need(eligible(q, a["intent"]), "SELECTED_INELIGIBLE")
        need(all(dual_gap(i, j, a["min_spacing_us"], a["min_spacing_ns"])
                 for i, j in zip(sel, sel[1:])), "SELECTED_DUAL_CLOCK_COLLISION")
        out.append({**a, "selected": sel})
    return sorted(out, key=lambda a: a["id"])


def match_count(pool, refs, tolerance_ns, *, cap=None, gap_us=0, gap_ns=0, enforce_gap=False):
    """Earliest feasible chronological one-to-one cardinality maximum.

    Sorted monotone exact clocks and symmetric fixed tolerance make earliest
    candidate/ref matching dominant; earlier selected rows never reduce later feasibility.
    """
    i = j = k = 0
    last = None
    while i < len(pool) and j < len(refs) and (cap is None or k < cap):
        p, r = pool[i], refs[j]
        if enforce_gap and last is not None and not dual_gap(last, p, gap_us, gap_ns):
            i += 1
        elif p["t_ns"] < r["t_ns"] - tolerance_ns:
            i += 1
        elif r["t_ns"] < p["t_ns"] - tolerance_ns:
            j += 1
        else:
            k += 1
            last = p
            i += 1
            j += 1
    return k


def eval_plan_hash(snapshot_sha, references_sha, basis, tolerance_us, negative_spans, arms):
    return digest({"snapshot_sha256": snapshot_sha, "references_sha256": references_sha,
                   "reference_basis": basis, "tolerance_us": tolerance_us,
                   "negative_spans": negative_spans,
                   "arms": [{k: a[k] for k in ARM_FIELDS if k != "selected"} for a in arms]})


def checked_eval(e, c, snapshot, arms):
    if e is None:
        return None
    obj_fields(e, ("reference_basis", "tolerance_us", "references", "negative_spans",
                   "references_sha256", "plan_sha256"), "EVALUATION_FIELDS")
    need(e["reference_basis"] in ("physical_synthetic", "anonymized_author", "anonymous_review"),
         "REFERENCE_BASIS")
    need(integer(e["tolerance_us"], 0, 1_000_000), "TOLERANCE")
    refs = checked_points(e["references"], c, "reference")
    required_role = "REQUIRED_PHYSICAL_EVENT" if e["reference_basis"] == "physical_synthetic" else "REQUIRED_REFERENCE_EVENT"
    need(all(r["role"] in (required_role, "OPTIONAL_EXPRESSION") for r in refs), "REFERENCE_ROLE_BASIS")
    need(hash64(e["references_sha256"]) and e["references_sha256"] ==
         digest({"clock": c, "references": refs}), "REFERENCE_DIGEST")
    bounded_list(e["negative_spans"], 8_000, "NEGATIVE_LIMIT")
    neg = []
    for z in e["negative_spans"]:
        obj_fields(z, ("start_ns", "end_ns", "kind"), "NEGATIVE_FIELDS")
        need(integer(z["start_ns"], 0, c["end_ns"] - 1) and
             integer(z["end_ns"], z["start_ns"] + 1, c["end_ns"]) and
             z["kind"] in ("verified_no_target", "verified_tail_noise"), "NEGATIVE_BOUNDS")
        neg.append(dict(z))
    neg.sort(key=lambda z: z["start_ns"])
    need(all(a["end_ns"] <= b["start_ns"] for a, b in zip(neg, neg[1:])), "NEGATIVE_OVERLAP")
    # Sweep rather than quadratic pairwise tests. Negative interval is half-open.
    ri = 0
    tol = e["tolerance_us"] * 1000
    for z in neg:
        while ri < len(refs) and refs[ri]["t_ns"] < z["start_ns"] - tol:
            ri += 1
        need(ri == len(refs) or refs[ri]["t_ns"] >= z["end_ns"] + tol,
             "NEGATIVE_REFERENCE_CONFLICT")
    ph = eval_plan_hash(snapshot, e["references_sha256"], e["reference_basis"],
                        e["tolerance_us"], neg, arms)
    need(hash64(e["plan_sha256"]) and e["plan_sha256"] == ph, "EVALUATION_PLAN_DIGEST")
    return {**e, "references": refs, "negative_spans": neg}


@dataclass(frozen=True)
class ValidatedSnapshot:
    """Immutable detached canonical bytes, not a mutable view of caller's records."""
    payload: bytes
    comparable_raw: bool
    canonical_pool_sha256: str
    producer_pool_sha256: str
    snapshot_sha256: str
    arms_result_sha256: str
    bundle_sha256: str

    def detached(self):
        return read_json(self.payload)


def validate_l1(o):
    need(len(canonical_bytes(o)) <= MAX_BYTES, "INPUT_LIMIT")
    obj_fields(o, ("schema", "clock", "producer", "raw", "export", "migrations",
                   "eligibility_policy", "claims", "arms", "evaluation"), "ENVELOPE_FIELDS")
    need(o["schema"] == SCHEMA and o["eligibility_policy"] == POLICY, "ENVELOPE_SCHEMA_POLICY")
    c, p = clock_checked(o["clock"]), producer_checked(o["producer"])
    raw = checked_raw(o["raw"], c, p)
    u = o["export"]
    obj_fields(u, ("stage", "count", "rows", "canonical_rows", "pool_sha256",
                   "producer_pool_sha256"), "EXPORT_FIELDS")
    need(u["stage"] == "POST_NMS_EXPORT", "EXPORT_STAGE")
    export = checked_points(u["rows"], c, "candidate")
    need(type(u["count"]) is int and u["count"] == len(export), "EXPORT_COUNT")
    if raw["state"] == "NOT_OBSERVABLE" and raw["count"] is not None:
        need(raw["count"] >= len(export), "RAW_COUNT_SMALLER_THAN_EXPORT")
    migrations, comparable = migrations_checked(o["migrations"], raw, export)
    gr = geometric_rows(export)
    # canonical_bytes comparison (not Python ==) prevents bool/int equivalence.
    bounded_list(u["canonical_rows"], MAX_ROWS, "CANONICAL_ROWS_LIMIT")
    try:
        canonical_claim = sorted(u["canonical_rows"], key=lambda r: (r["t_us"], r["id"]))
    except (TypeError, KeyError, AttributeError) as exc:
        raise Invalid("REDUNDANT_CANONICAL_ROWS") from exc
    need(canonical_bytes(canonical_claim) == canonical_bytes(gr), "REDUNDANT_CANONICAL_ROWS")
    gc = geometric_digest(c, export)
    pc = digest(semantic_payload(c, p, raw, export, migrations))
    sh = snapshot_digest(c, p, raw, export, migrations, gc, pc)
    claims = o["claims"]
    obj_fields(claims, ("canonical_pool_sha256", "producer_pool_sha256", "snapshot_sha256"),
               "CLAIMS_FIELDS")
    need(hash64(u["pool_sha256"]) and u["pool_sha256"] == claims["canonical_pool_sha256"] == gc,
         "CANONICAL_ALIAS_MISMATCH")
    need(hash64(u["producer_pool_sha256"]) and u["producer_pool_sha256"] ==
         claims["producer_pool_sha256"] == pc, "PRODUCER_ALIAS_MISMATCH")
    need(hash64(claims["snapshot_sha256"]) and claims["snapshot_sha256"] == sh, "SNAPSHOT_DIGEST")
    arms = checked_arms(o["arms"], c, export, gc, sh)
    ev = checked_eval(o["evaluation"], c, sh, arms)
    norm = {"schema": SCHEMA, "clock": c, "producer": p, "raw": raw,
            "export": {"stage": "POST_NMS_EXPORT", "count": len(export), "rows": export,
                       "canonical_rows": gr, "pool_sha256": gc, "producer_pool_sha256": pc},
            "migrations": migrations, "eligibility_policy": POLICY, "claims": dict(claims),
            "arms": arms, "evaluation": ev}
    return ValidatedSnapshot(canonical_bytes(norm), comparable, gc, pc, sh, digest(arms), digest(norm))


def trust_l2(snapshot, registry):
    """Registry belongs to caller, never to envelope. Pins prove matching, not signer identity."""
    if registry is None:
        return "UNVERIFIED_PRODUCER", "CALLER_REGISTRY_NOT_SUPPLIED"
    need(type(registry) is dict, "REGISTRY_SCHEMA")
    p = snapshot.detached()["producer"]
    expected = registry.get(p["id"])
    if expected is None:
        return "UNVERIFIED_PRODUCER", "PRODUCER_NOT_IN_CALLER_REGISTRY"
    obj_fields(expected, ("producer", "canonical_pool_sha256", "producer_pool_sha256",
                          "snapshot_sha256"), "REGISTRY_PIN_FIELDS")
    producer_checked(expected["producer"])
    need(all(hash64(expected[k]) for k in
             ("canonical_pool_sha256", "producer_pool_sha256", "snapshot_sha256")),
         "REGISTRY_PIN_DIGEST")
    if (canonical_bytes(expected["producer"]) != canonical_bytes(p) or
        expected["canonical_pool_sha256"] != snapshot.canonical_pool_sha256 or
        expected["producer_pool_sha256"] != snapshot.producer_pool_sha256 or
        expected["snapshot_sha256"] != snapshot.snapshot_sha256):
        return "FAIL", "CALLER_PIN_MISMATCH"
    return "PASS", "MATCHED_CALLER_SUPPLIED_PINS_NOT_SIGNATURE_ATTESTATION"


def _negative_hits(chosen, neg):
    hits = {"verified_no_target": 0, "verified_tail_noise": 0}
    j = 0
    for r in chosen:
        while j < len(neg) and neg[j]["end_ns"] <= r["t_ns"]:
            j += 1
        if j < len(neg) and neg[j]["start_ns"] <= r["t_ns"] < neg[j]["end_ns"]:
            hits[neg[j]["kind"]] += 1
    return hits


def _metrics(snapshot, *, raw_trusted):
    d = snapshot.detached()
    ev = d["evaluation"]
    if ev is None:
        return None
    u, raw = d["export"]["rows"], d["raw"]
    tol = ev["tolerance_us"] * 1000
    nonhard = [r for r in u if r["event_validity"] not in HARD]
    all_arms = {}
    for a in d["arms"]:
        e = [r for r in u if eligible(r, a["intent"])]
        s = a["selected"]
        role_metrics = {}
        for role in sorted(REF_ROLES):
            refs = [r for r in ev["references"] if r["role"] == role]
            P = (match_count(raw["rows"], refs, tol) if raw_trusted and snapshot.comparable_raw else None)
            U, NH, E = [match_count(z, refs, tol) for z in (u, nonhard, e)]
            K = match_count(e, refs, tol, cap=a["budget"], gap_us=a["min_spacing_us"],
                            gap_ns=a["min_spacing_ns"], enforce_gap=True)
            S = match_count(s, refs, tol)
            need((P is None or P >= U) and U >= NH >= E >= K >= S >= 0, "NONMONOTONE_ATTRIBUTION")
            losses = {"pre_nms_to_export": None if P is None else P-U,
                      "hard_invalid_exclusion": U-NH, "intent_exclusion": NH-E,
                      "dual_gap_budget": E-K, "selection": K-S}
            need(all(v is None or v >= 0 for v in losses.values()), "NEGATIVE_LOSS")
            need(sum(v for v in losses.values() if v is not None) ==
                 ((P if P is not None else U)-S), "CONSERVATION_FAILURE")
            role_metrics[role] = {"reference_count": len(refs), "M_P": P, "M_U": U,
                                  "M_nonhard": NH, "M_E": E, "K_E": K, "M_S": S,
                                  "losses": losses}
        all_arms[a["id"]] = {"roles_separately_not_additive": role_metrics,
                             "selected_count": len(s), "eligible_count": len(e),
                             "negative_hits_in_declared_spans": _negative_hits(s, ev["negative_spans"]),
                             "diagnostic_only": a["mode"] == "DIAGNOSTIC_QUOTA"}
    return all_arms


def inspect(o, trusted_registry=None, trusted_evaluation=None):
    """Stable report. No level's PASS grants deployment, legal or empirical approval."""
    levels = {"L0": "PASS", "L1": "NOT_OBSERVABLE", "L2": "UNVERIFIED_PRODUCER",
              "L3": "NOT_OBSERVABLE"}
    out = {"schema": REPORT, "levels": levels, "status": "NOT_OBSERVABLE"}
    try:
        snapshot = validate_l1(o)
        levels["L1"] = "PASS"
    except Invalid as exc:
        levels["L1"] = "FAIL"
        return {**out, "status": "FAIL", "reason": str(exc)}
    d = snapshot.detached()
    out.update({"canonical_pool_sha256": snapshot.canonical_pool_sha256,
                "producer_pool_sha256": snapshot.producer_pool_sha256,
                "snapshot_sha256": snapshot.snapshot_sha256,
                "arms_result_sha256": snapshot.arms_result_sha256,
                "bundle_sha256": snapshot.bundle_sha256,
                "raw_relationship_L1": ("PASS" if snapshot.comparable_raw else "NOT_OBSERVABLE"),
                "raw_to_export": "NOT_OBSERVABLE",
                "raw_reason": ("SOURCE_NOT_PINNED_BY_CALLER" if snapshot.comparable_raw else
                               "MIGRATIONS_NOT_COMPARABLE" if d["migrations"] else
                               "COMPLETE_PRE_NMS_NOT_SUPPLIED"),
                "migration_count": len(d["migrations"])})
    try:
        levels["L2"], msg = trust_l2(snapshot, trusted_registry)
        out["producer_reason"] = msg
        out["raw_provenance"] = (levels["L2"] if d["raw"]["state"] == "OBSERVED" else "NOT_OBSERVABLE")
        if snapshot.comparable_raw and levels["L2"] == "PASS":
            out["raw_to_export"] = "PASS"
            out["raw_reason"] = "PINNED_EXACT_SAME_CLOCK_RAW_SUBSET"
        out["metrics"] = _metrics(snapshot, raw_trusted=levels["L2"] == "PASS")
        ev = d["evaluation"]
        if levels["L2"] == "FAIL":
            out["status"] = "FAIL"
        elif levels["L2"] != "PASS":
            levels["L3"] = "UNVERIFIED_PRODUCER"
            out["status"] = "UNVERIFIED_PRODUCER"
        elif ev is None or trusted_evaluation is None or not snapshot.comparable_raw or not d["arms"] or (not ev["references"] and not ev["negative_spans"]) or any(
                a["mode"] == "DIAGNOSTIC_QUOTA" for a in d["arms"]):
            levels["L3"] = "NOT_OBSERVABLE"
            out["status"] = "NOT_OBSERVABLE"
        else:
            obj_fields(trusted_evaluation, ("plan_sha256", "references_sha256"), "EVAL_PIN_FIELDS")
            need(all(hash64(trusted_evaluation[k]) for k in trusted_evaluation), "EVAL_PIN_DIGEST")
            if (trusted_evaluation["plan_sha256"] != ev["plan_sha256"] or
                    trusted_evaluation["references_sha256"] != ev["references_sha256"]):
                levels["L3"] = "FAIL"
                out["status"] = "FAIL"
            else:
                levels["L3"] = "PASS"
                out["status"] = "PASS"
        out["metrics_scope"] = ("L3_PINNED_SUPPLIED_EVALUATION" if levels["L3"] == "PASS" else
                                "L2_PINNED_DIAGNOSTIC_ONLY" if levels["L2"] == "PASS" else
                                "L1_SELF_ASSERTED_DIAGNOSTIC_ONLY")
        out["limitations"] = ("PASS only validates supplied evidence/pins and cardinality mathematics; "
                              "no signer/actual source files/holdout independence/musicity verified. "
                              "Required and optional reference metrics are separate, never additive.")
        return out
    except Invalid as exc:
        # Structural calculations can never be silently clamped or accepted.
        if levels["L2"] == "PASS":
            levels["L3"] = "FAIL"
        else:
            levels["L2"] = "FAIL"
        return {**out, "status": "FAIL", "reason": str(exc)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-registry", type=Path,
                        help="Separate caller-owned JSON producer registry; never the submitted envelope")
    parser.add_argument("--trusted-evaluation", type=Path, help="Separate pre-frozen evaluation pins")
    args = parser.parse_args(argv)
    try:
        req = read_json(sys.stdin.buffer.read(MAX_BYTES + 1))
        def local(path):
            if path is None:
                return None
            with path.open("rb") as f:
                return read_json(f.read(MAX_BYTES + 1))
        out = inspect(req, local(args.trusted_registry), local(args.trusted_evaluation))
    except (Invalid, OSError) as exc:
        out = {"schema": REPORT, "levels": {"L0": "FAIL"}, "status": "FAIL",
               "reason": str(exc) if isinstance(exc, Invalid) else "CALLER_FILE_IO"}
    print(json.dumps(out, sort_keys=True, ensure_ascii=True, allow_nan=False))
    return 2 if out["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
