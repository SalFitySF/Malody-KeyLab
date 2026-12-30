"""Synthetic/nonmusic contract and assignment oracle tests."""
import copy
import random
import subprocess
import sys
import unittest

from pool_attribution import audit, example, pool_digest, CLOCK, Invalid, stage, Work, read_request


def request(p, r, selected=(), *, tol=10, gap=0, budget=None):
    rows = [{"id": f"c{i}", "t_us": t} for i, t in enumerate(p)]
    sha = pool_digest(CLOCK, 0, 1000, rows)
    return {"schema": "keylab-pool-attribution-v1", "clock": CLOCK, "start_us": 0, "end_us": 1000,
            "pool": {"sha256": sha, "rows": rows}, "reference_basis": "physical_synthetic",
            "tolerance_us": tol, "references": [{"id": f"r{i}", "t_us": t} for i, t in enumerate(r)],
            "anchors": [], "chains": [], "negative_spans": [],
            "arms": [{"id": "x", "pool_sha256": sha, "budget": budget, "min_spacing_us": gap,
                      "selected": [copy.deepcopy(rows[i]) for i in selected]}]}


def refreeze(q):
    h = pool_digest(q["clock"], q["start_us"], q["end_us"], q["pool"]["rows"])
    q["pool"]["sha256"] = h
    for a in q["arms"]:
        a["pool_sha256"] = h


def oracle(p, r, tol):
    """Enumerate all bipartite matchings, including crossing assignments; no shared DP."""
    best = -1
    sols = []
    def rec(i, pairs, used):
        nonlocal best, sols
        if i == len(p):
            if len(pairs) > best:
                best, sols = len(pairs), [tuple(pairs)]
            elif len(pairs) == best:
                sols.append(tuple(pairs))
            return
        rec(i+1, pairs, used)
        for j, rt in enumerate(r):
            if j not in used and abs(p[i] - rt) <= tol:
                rec(i+1, pairs + [(i, j)], used | {j})
    rec(0, [], set())
    return best, sols


class Contract(unittest.TestCase):
    def test_demo_and_abstention(self):
        z = audit(example())
        self.assertEqual(z["p0"]["max_1to1_hits"], 4)
        self.assertEqual(z["arms"]["a"]["metrics"]["max_1to1_hits"], 3)
        self.assertEqual(z["arms"]["a"]["selected_over_raw"], .75)
        self.assertEqual(z["arms"]["a"]["per_reference"]["r2"]["attribution"], "raw_guaranteed_selected_unavailable")
        self.assertEqual(z["arms"]["a"]["per_reference"]["r4"]["attribution"], "p0_unavailable")
        self.assertEqual(z["arms"]["a"]["metrics"]["verified_negative_events"]["verified_tail_noise"], 1)
        self.assertEqual(z["p0"]["non_guaranteed_candidates_without_verified_negative_evidence"]["unavailable"], 2)
        self.assertFalse(z["arms"]["a"]["metrics"]["chain_bounds"]["chain1"]["possible_complete"])
        self.assertTrue(z["arms"]["b"]["metrics"]["chain_bounds"]["chain1"]["guaranteed_complete"])
        self.assertTrue(z["same_declared_budget_and_spacing"])

    def test_simultaneous_alternatives_do_not_imply_selector_loss(self):
        q = request([101, 101], [100, 102], [0], tol=2)
        a = audit(q)["arms"]["x"]
        self.assertEqual((a["raw_pool_hits"], a["feasible_pool_hits"], a["selected_hits"]), (2, 1, 1))
        self.assertEqual((a["unavoidable_constraint_loss"], a["avoidable_reference_count_loss"]), (1, 0))
        self.assertEqual((a["selected_over_raw"], a["selected_over_feasible"]), (.5, 1))
        self.assertNotIn("p1_guaranteed_lost", a["attribution_counts"])

    def test_both_losses_and_per_reference_limitation(self):
        q = request([101, 101, 300], [100, 102, 300], [2], tol=2)
        a = audit(q)["arms"]["x"]
        self.assertEqual((a["raw_pool_hits"], a["feasible_pool_hits"], a["selected_hits"]), (3, 2, 1))
        self.assertEqual((a["raw_minus_selected"], a["unavoidable_constraint_loss"],
                          a["avoidable_reference_count_loss"]), (2, 1, 1))
        for name in ("r0", "r1"):
            self.assertEqual(a["per_reference"][name]["attribution"], "raw_guaranteed_selected_unavailable")

    def test_boundaries_caps_and_order(self):
        for p, r, gap, budget, tol, expected in (
                ([], [], 9, None, 0, 0), ([], [20], 0, 1, 0, 0),
                ([20], [], 0, 1, 0, 0), ([20], [20], 0, 0, 0, 0),
                ([40, 30, 20], [42, 18, 32], 10, None, 2, 3),
                ([40, 30, 20], [42, 18, 32], 10, 2, 2, 2),
                ([40, 30, 20], [42, 18, 32], 11, None, 2, 2),
                ([10, 11], [10, 11], 0, None, 0, 2)):
            q = request(p, r, gap=gap, budget=budget, tol=tol)
            arm = audit(q)["arms"]["x"]
            self.assertEqual(arm["feasible_pool_hits"], expected)
            self.assertEqual(arm["selected_over_feasible"], 0 if expected else None)
            q["pool"]["rows"].reverse()
            q["references"].reverse()
            self.assertEqual(arm, audit(q)["arms"]["x"])

    def test_equal_caps_not_equal_realized_count(self):
        for budget in (None, 2):
            q = request([20, 30], [20, 30], [0], budget=budget)
            b = copy.deepcopy(q["arms"][0])
            b["id"] = "y"
            b["selected"].append({"id": "c1", "t_us": 30})
            q["arms"].append(b)
            result = audit(q)
            self.assertTrue(result["same_declared_budget_and_spacing"])
            self.assertFalse(result["same_actual_selected_count"])
            self.assertEqual((result["arms"]["x"]["selected_count"], result["arms"]["y"]["selected_count"]), (1, 2))
            self.assertEqual(result["arms"]["x"]["avoidable_reference_count_loss"], 1)
            q["arms"][0]["selected"] = b["selected"][:]
            self.assertTrue(audit(q)["same_actual_selected_count"])

    def test_feasible_vs_exhaustive_legal_subsets_and_unordered_assignments(self):
        from itertools import combinations, combinations_with_replacement, permutations
        from pool_attribution import feasible_hits
        times = range(4)
        count = 0
        for n in range(4):
            for pt in combinations_with_replacement(times, n):
                candidates = [{"t_us": t} for t in pt]
                for m in range(4):
                    for rt in combinations(times, m):
                        refs = [{"t_us": t} for t in rt]
                        for tol in (0, 1, 2):
                            for gap in (0, 1, 2, 3):
                                # All subsets and injective assignments (including crossings);
                                # mathematical legality is tested independently from the scan.
                                legal = [0]
                                for k in range(1, min(n, m) + 1):
                                    for chosen in combinations(pt, k):
                                        if any(b == a or b-a < gap for a, b in combinations(chosen, 2)):
                                            continue
                                        if any(all(abs(t-r) <= tol for t, r in zip(chosen, perm))
                                               for perm in permutations(rt, k)):
                                            legal.append(k)
                                for budget in (None, 0, 1, 2):
                                    best = max(k for k in legal if budget is None or k <= budget)
                                    got = feasible_hits(candidates, refs, tol, budget, gap)
                                    self.assertEqual(got, best, (pt, rt, tol, gap, budget))
                                    count += 1
        self.assertEqual(count, 25200)

    def test_order_independence(self):
        q = example()
        z = audit(q)
        q["pool"]["rows"].reverse()
        q["references"].reverse()
        for a in q["arms"]:
            a["selected"].reverse()
        self.assertEqual(z, audit(q))

    def test_pool_integrity_and_features(self):
        q = request([100], [100], [0])
        q["pool"]["rows"][0]["t_us"] += 1
        with self.assertRaisesRegex(Invalid, "POOL_HASH_MISMATCH"):
            audit(q)
        refreeze(q)
        with self.assertRaisesRegex(Invalid, "SELECTED_TIME_DRIFT"):
            audit(q)
        q = request([100], [100], [0])
        q["pool"]["rows"][0]["features"] = {"confidence_ppm": 150000}
        with self.assertRaisesRegex(Invalid, "POOL_HASH_MISMATCH"):
            audit(q)
        refreeze(q)
        audit(q)
        q["pool"]["rows"][0]["features"]["confidence_ppm"] -= 1
        with self.assertRaisesRegex(Invalid, "POOL_HASH_MISMATCH"):
            audit(q)

    def test_outside_pool(self):
        q = request([100], [100], [0])
        q["arms"][0]["selected"][0]["id"] = "unknown"
        with self.assertRaisesRegex(Invalid, "SELECTED_OUTSIDE_POOL"):
            audit(q)

    def test_duplicate_ids_and_time_bounds(self):
        q = request([100, 200], [100], [0, 1])
        q["pool"]["rows"][1]["id"] = "c0"
        with self.assertRaisesRegex(Invalid, "DUPLICATE_ID"):
            audit(q)
        q = request([100, 200], [100], [0, 1])
        q["arms"][0]["selected"][1] = copy.deepcopy(q["arms"][0]["selected"][0])
        with self.assertRaisesRegex(Invalid, "DUPLICATE_ID"):
            audit(q)
        q = request([100, 200], [100], [0, 1])
        q["pool"]["rows"][0]["t_us"] = 1000
        with self.assertRaisesRegex(Invalid, "TIME_OUT_OF_BOUNDS"):
            audit(q)

    def test_budget_zero_and_negative(self):
        q = request([100], [100], [], budget=0)
        self.assertEqual(audit(q)["arms"]["x"]["metrics"]["candidate_count"], 0)
        q["arms"][0]["selected"] = copy.deepcopy(q["pool"]["rows"])
        with self.assertRaisesRegex(Invalid, "BUDGET_EXCEEDED"):
            audit(q)
        q["arms"][0]["budget"] = -1
        with self.assertRaisesRegex(Invalid, "BUDGET"):
            audit(q)

    def test_pool_competition_selection_collision(self):
        q = request([100, 100, 105, 120], [100], [0, 3], gap=20)
        self.assertEqual(audit(q)["pool_adjacent_collision_pairs_by_arm_spacing"]["x"], 3)
        q["arms"][0]["selected"] = q["pool"]["rows"][:2]
        with self.assertRaisesRegex(Invalid, "SELECTED_COLLISION"):
            audit(q)
        q["arms"][0]["min_spacing_us"] = 0
        with self.assertRaisesRegex(Invalid, "SELECTED_COLLISION"):
            audit(q)

    def test_assignment_ambiguity(self):
        # One proposal can match either reference. A single point is never counted twice.
        q = request([100], [90, 110], [0], tol=20)
        q["anchors"] = ["r0"]
        q["chains"] = [{"id": "x", "reference_ids": ["r0", "r1"]}]
        z = audit(q)
        self.assertEqual(z["p0"]["max_1to1_hits"], 1)
        self.assertEqual(z["p0"]["ref_match_status"], {"ambiguous": 2})
        self.assertEqual(z["p0"]["anchor_bounds"]["matched_lower"], 0)
        self.assertEqual(z["p0"]["anchor_bounds"]["matched_upper"], 1)
        self.assertEqual(z["p0"]["chain_bounds"]["x"]["matched_lower"], 1)
        self.assertFalse(z["p0"]["chain_bounds"]["x"]["possible_complete"])
        self.assertEqual(z["arms"]["x"]["selected_over_raw"], 1.)
        self.assertTrue(all(v["attribution"] == "identity_ambiguous"
                            for v in z["arms"]["x"]["per_reference"].values()))
        # Selection drops one candidate and can shift the matched reference.
        q = request([90, 100], [90, 110], [1], tol=10)
        z = audit(q)
        self.assertEqual(z["p0"]["max_1to1_hits"], 2)
        self.assertEqual(z["arms"]["x"]["raw_minus_selected"], 1)
        self.assertEqual(z["arms"]["x"]["attribution_counts"], {"identity_ambiguous": 2})

    def test_negative_conflict_and_unknown(self):
        q = request([10, 100, 200, 300], [100], [0, 1, 2, 3])
        q["negative_spans"] = [{"start_us": 190, "end_us": 210, "kind": "verified_tail_noise"}]
        z = audit(q)["p0"]
        self.assertEqual(z["verified_negative_events"]["verified_tail_noise"], 1)
        self.assertEqual(z["non_guaranteed_candidates_without_verified_negative_evidence"]["unavailable"], 2)
        q["negative_spans"][0]["start_us"] = 109
        with self.assertRaisesRegex(Invalid, "NEGATIVE_POSITIVE_CONFLICT"):
            audit(q)

    def test_no_reference_abstains(self):
        q = request([100], [], [0])
        z = audit(q)
        self.assertIsNone(z["p0"]["reference_recall"])
        self.assertIsNone(z["arms"]["x"]["selected_over_raw"])

    def test_schema_and_no_unsafe_echo(self):
        with self.assertRaisesRegex(Invalid, "DUPLICATE_JSON_KEY"):
            read_request(b'{"id": 1, "id": 2}')
        with self.assertRaisesRegex(Invalid, "NONFINITE_JSON"):
            read_request(b'{"t": NaN}')
        q = request([100], [100], [0])
        q["arms"][0]["pool_sha256"] = "0"*64
        with self.assertRaisesRegex(Invalid, "ARM_HASH_MISMATCH"):
            audit(q)
        q = request([100], [100], [0])
        q["references"][0]["t_us"] = True
        with self.assertRaisesRegex(Invalid, "TIME_OUT_OF_BOUNDS"):
            audit(q)

    def test_cli(self):
        import json
        path = __import__("pathlib").Path(__file__).with_name("pool_attribution.py")
        cmd = [sys.executable, "-B", str(path)]
        raw = subprocess.check_output(cmd + ["--example"])
        out = subprocess.run(cmd + ["--stdin"], input=raw, stdout=subprocess.PIPE, check=True)
        self.assertEqual(json.loads(out.stdout), audit(json.loads(raw)))
        z = json.loads(raw); z["pool"]["sha256"] = None; z["arms"] = []
        out = subprocess.run(cmd + ["--freeze"], input=json.dumps(z).encode(), stdout=subprocess.PIPE, check=True)
        self.assertEqual(json.loads(out.stdout)["pool_sha256"], json.loads(raw)["pool"]["sha256"])
        z["arms"] = [1]
        out = subprocess.run(cmd + ["--freeze"], input=json.dumps(z).encode(), stdout=subprocess.PIPE)
        self.assertEqual(out.returncode, 2)
        self.assertEqual(json.loads(out.stdout)["code"], "FREEZE_ONLY_WITHOUT_ARMS")

    def test_independent_random_bruteforce(self):
        rng = random.Random(736294)
        for _ in range(350):
            p = sorted(rng.randrange(30, 80, 5) for _ in range(rng.randrange(0, 6)))
            r = sorted(rng.sample(range(30, 80, 5), rng.randrange(0, 6)))
            tol = rng.choice((0, 5, 10, 15))
            rows = [{"id": f"p{i}", "t_us": t} for i, t in enumerate(p)]
            refs = [{"id": f"r{i}", "t_us": t} for i, t in enumerate(r)]
            chosen = set(rng.sample(range(len(r)), rng.randrange(len(r)+1)))
            groups = {"__anchors__": frozenset(f"r{i}" for i in chosen)}
            k, solutions = oracle(p, r, tol)
            got, states = stage(rows, refs, groups, [], tol, Work())
            self.assertEqual(got["max_1to1_hits"], k)
            self.assertEqual(got["minimum_total_abs_lag_us_among_max_matches"],
                             min(sum(abs(p[i] - r[j]) for i, j in s) for s in solutions))
            possible = []
            for j in range(len(r)):
                v = [any(x[1] == j for x in s) for s in solutions]
                possible.append("guaranteed" if all(v) else "ambiguous" if any(v) else "unavailable")
            self.assertEqual(possible, states)
            counts = [sum(j in chosen for _, j in s) for s in solutions]
            self.assertEqual((got["anchor_bounds"]["matched_lower"], got["anchor_bounds"]["matched_upper"]),
                             (min(counts), max(counts)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
