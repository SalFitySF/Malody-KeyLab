"""Anonymous candidate review sidecar. Standard library, no media or chart I/O."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

# Fixed local sibling module, not a caller-supplied path or plugin.
# Works in both the research layout and a private same-sibling workspace.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent /
                      "296m-Anonymous-Phrase-Review-Static-20261230"))
from phrase_review import Policy, review_phrase  # noqa: E402

SCHEMA = "keylab-candidate-review-v1"
REPORT_SCHEMA = "keylab-candidate-review-report-v1"
MAX_INPUT_BYTES = 8 * 1024 * 1024
MAX_CANDIDATES = 100_000
MAX_CONTEXT_ITEMS = 20_000
MAX_TIME_MS = 24 * 60 * 60 * 1000
REQUIRED = frozenset(("schema", "clock", "keys", "start_ms", "end_ms",
                      "times_ms", "selected", "observed_support", "cuts_ms",
                      "protected_spans"))
OPTIONAL = frozenset(("geometry4k",))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict_pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate JSON object key")
        out[k] = v
    return out


def reject_constant(_):
    raise ValueError("nonfinite JSON number")


def read_request(raw):
    require(len(raw) <= MAX_INPUT_BYTES, "input byte limit")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=strict_pairs,
                      parse_constant=reject_constant)


def validate(obj):
    require(type(obj) is dict and REQUIRED <= set(obj) <= REQUIRED | OPTIONAL,
            "exact request fields")
    require(obj["schema"] == SCHEMA and obj["clock"] == "audio_relative_integer_ms",
            "explicit request schema and clock")
    require(type(obj["keys"]) is int and obj["keys"] in (4, 6),
            "keys must be integer 4 or 6")
    a, b = obj["start_ms"], obj["end_ms"]
    require(type(a) is type(b) is int and 0 <= a < b <= MAX_TIME_MS,
            "review span must be nonnegative integer milliseconds within 24h")
    for k in ("times_ms", "selected", "observed_support", "cuts_ms", "protected_spans"):
        require(type(obj[k]) is list, "candidate/context fields must be JSON arrays")
    require(len(obj["times_ms"]) == len(obj["selected"]) ==
            len(obj["observed_support"]) <= MAX_CANDIDATES, "aligned candidate limit")
    require(len(obj["cuts_ms"]) <= MAX_CONTEXT_ITEMS and
            len(obj["protected_spans"]) <= MAX_CONTEXT_ITEMS, "context array limit")
    require(all(type(s) is list and len(s) == 2 for s in obj["protected_spans"]),
            "protected spans must be two-element JSON arrays")
    require("geometry4k" not in obj or obj["keys"] == 4,
            "lane geometry is only supported for 4K")
    return a, b


def pressure_report(obj, times, selected, end):
    """Explicit optional geometry only; no chart parser or lane proposer."""
    if "geometry4k" not in obj:
        return {"status": "not_requested", "reason": "explicit_4k_geometry_not_supplied"}
    g = obj["geometry4k"]
    require(type(g) is list, "geometry4k must be an array")
    ids = [i for i, x in enumerate(selected) if x]
    require(len(g) == len(ids), "geometry must contain exactly every selected candidate")
    # Resolve the already available, trusted pressure package. The normal
    # public repository layout needs no install; other layouts may install
    # the package or supply a conventional Python import path.
    repo = Path(__file__).resolve().parents[2]
    if (repo / "keylab" / "timing_pressure.py").is_file():
        sys.path.insert(0, str(repo))
    try:
        from keylab import timing_pressure
    except ImportError as exc:
        raise ValueError("optional 4K pressure package unavailable") from exc
    rows = []
    for row, i in zip(g, ids):
        require(type(row) is dict and set(row) == {"candidate_id", "cols", "holds"},
                "exact geometry row fields")
        require(type(row["candidate_id"]) is int and row["candidate_id"] == i,
                "geometry must follow original selected candidate ordinals")
        cols, holds = row["cols"], row["holds"]
        require(type(cols) is list and 1 <= len(cols) <= 4 and
                all(type(c) is int and 0 <= c < 4 for c in cols) and
                len(cols) == len(set(cols)), "explicit unique 4K column indices")
        require(type(holds) is list and len(holds) <= len(cols), "explicit hold tails")
        h = []
        for item in holds:
            require(type(item) is list and len(item) == 2, "hold is [column,end_ms]")
            c, tail = item
            require(type(c) is int and c in cols and type(tail) is int and
                    times[i] < tail <= end, "hold head and absolute millisecond tail")
            h.append((c, tail * 1000))
        require(len(h) == len(set(c for c, _ in h)), "duplicate hold column")
        # Immutable copies; integer ms converted exactly to microseconds.
        rows.append(timing_pressure.Row(times[i] * 1000, tuple(cols), tuple(h)))
    if not rows:
        return {"status": "not_applicable", "reason": "empty_selection"}
    # Existing stats validates overlap/geometry, but never performs arrange().
    metrics = timing_pressure.stats(tuple(rows))
    return {"status": "observed_4k_geometry_only", "review_only": True,
            "units": "head_counts_and_milliseconds",
            "no_playability_or_difficulty_certification": True, "metrics": metrics}


def review(obj):
    a, b = validate(obj)
    policy = Policy(max_candidates=MAX_CANDIDATES)
    phrase = review_phrase(obj["times_ms"], obj["selected"], obj["observed_support"], a, b,
                           cuts_ms=obj["cuts_ms"], protected_spans=obj["protected_spans"],
                           policy=policy)
    pressure = pressure_report(obj, obj["times_ms"], obj["selected"], b)
    return {"schema": REPORT_SCHEMA, "status": "review_only", "clock": obj["clock"],
            "keys": obj["keys"], "start_ms": a, "end_ms": b,
            "thresholds": asdict(policy), "phrase": phrase, "pressure4k": pressure,
            "no_added_deleted_moved_or_rearranged_rows": True,
            "no_audio_or_chart_parser_or_model": True,
            "limitations": [
                "Candidate IDs are original zero-based ordinals, not new times.",
                "Positive support is supplied evidence, not a physical source label.",
                "False observed_support means UNKNOWN, not an error or silence.",
                "Provide tempo/section cuts and intentional burst/rest/hold protections.",
                "Thresholds are advisory review heuristics, not difficulty or deletion rules.",
                "Optional 4K pressure is an observational lane-half proxy, not handfeel.",
                "No speculation about unprovided candidates or source identity."]}


def example():
    # Abstract integer test points only; no musical material.
    return {"schema": SCHEMA, "clock": "audio_relative_integer_ms", "keys": 4,
            "start_ms": 0, "end_ms": 5000,
            "times_ms": [100, 200, 300, 400, 500, 2500, 2600, 2700, 2800, 2900],
            "selected": [True, True, False, True, True, True, True, False, True, True],
            "observed_support": [True] * 10, "cuts_ms": [2000],
            "protected_spans": [[2400, 3000]]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--stdin", action="store_true", help="one bounded anonymous JSON request")
    m.add_argument("--example", action="store_true", help="emit a nonmusic request example")
    m.add_argument("--demo", action="store_true", help="review the nonmusic request example")
    args = p.parse_args(argv)
    try:
        if args.example:
            result = example()
        elif args.demo:
            result = review(example())
        else:
            result = review(read_request(sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)))
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
        return 0
    except (ValueError, TypeError, OverflowError, RecursionError):
        # Do not reflect caller strings or source content in error output.
        print(json.dumps({"schema": REPORT_SCHEMA, "status": "invalid_request",
                          "message": "Check exact JSON schema, clocks, bounds and geometry."}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
