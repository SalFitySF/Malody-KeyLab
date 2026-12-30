"""Synthetic contracts for the anonymous review sidecar."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

import review_cli as r


class Contract(unittest.TestCase):
    def test_review_preserves_input_and_protects(self):
        x = r.example()
        frozen = copy.deepcopy(x)
        y = r.review(x)
        self.assertEqual(x, frozen)
        self.assertEqual(y["phrase"]["flags"][0]["evidence"]["unselected_candidate_ids"], [2])
        self.assertEqual([z["evidence"]["unselected_candidate_ids"] for z in y["phrase"]["context_only"] if z["kind"] == "interior_supported_candidate_gap"], [[7]])
        self.assertTrue(y["no_added_deleted_moved_or_rearranged_rows"])
        self.assertEqual(y["pressure4k"]["status"], "not_requested")

    def test_unknown_and_complete_dense(self):
        x = r.example()
        x["observed_support"] = [False] * len(x["times_ms"])
        self.assertEqual(r.review(x)["phrase"]["flags"], [])
        x["observed_support"] = x["selected"] = [True] * len(x["times_ms"])
        self.assertEqual(r.review(x)["phrase"]["flags"], [])

    def test_sections_do_not_bridge(self):
        x = r.example()
        x["cuts_ms"] = [300, 2000, 2700]
        self.assertEqual(r.review(x)["phrase"]["flags"], [])

    def test_empty_and_6k(self):
        x = r.example()
        x["keys"] = 6
        x["times_ms"] = x["selected"] = x["observed_support"] = []
        self.assertEqual(r.review(x)["phrase"]["original_candidates"], 0)
        x["geometry4k"] = []
        with self.assertRaises(ValueError):
            r.review(x)

    def test_strict_request(self):
        for field, bad in (("schema", "other"), ("clock", "guessed"),
                           ("keys", True), ("start_ms", -1), ("end_ms", 86400001),
                           ("times_ms", [1, 1]), ("selected", [1] * 10),
                           ("observed_support", [0] * 10), ("protected_spans", [None])):
            x = r.example()
            x[field] = bad
            with self.subTest(field=field), self.assertRaises((ValueError, TypeError)):
                r.review(x)
        x = r.example()
        x["song"] = "must not collect arbitrary metadata"
        with self.assertRaises(ValueError):
            r.review(x)
        with self.assertRaises(ValueError):
            r.read_request(b'{"a":1,"a":2}')
        with self.assertRaises(ValueError):
            r.read_request(b'{"a":NaN}')
        with self.assertRaises(ValueError):
            r.read_request(b' ' * (r.MAX_INPUT_BYTES + 1))

    def geometry(self):
        x = r.example()
        x["geometry4k"] = [{"candidate_id": i, "cols": [i % 4], "holds": []}
                           for i, yes in enumerate(x["selected"]) if yes]
        return x

    def test_explicit_pressure(self):
        x = self.geometry()
        x["geometry4k"][0]["holds"] = [[0, 400]]
        frozen = copy.deepcopy(x)
        result = r.review(x)
        self.assertEqual(x, frozen)
        self.assertEqual(result["pressure4k"]["metrics"]["heads"], 8)
        self.assertEqual(result["pressure4k"]["metrics"]["LN_heads"], 1)
        self.assertEqual(result["pressure4k"]["metrics"]["exact_release_restrike_review"], 0)
        self.assertTrue(result["pressure4k"]["no_playability_or_difficulty_certification"])

    def test_pressure_rejects_misalignment_overlap(self):
        x = self.geometry()
        x["geometry4k"][0]["candidate_id"] = 2
        with self.assertRaises(ValueError):
            r.review(x)
        x = self.geometry()
        x["geometry4k"][0]["holds"] = [[0, 501]]
        with self.assertRaises(ValueError):
            r.review(x)
        x = self.geometry()
        x["geometry4k"][0]["cols"] = [0, 0]
        with self.assertRaises(ValueError):
            r.review(x)

    def test_pressure_empty_selection(self):
        x = r.example()
        x["selected"] = [False] * 10
        x["geometry4k"] = []
        self.assertEqual(r.review(x)["pressure4k"]["status"], "not_applicable")

    def test_entry_point(self):
        script = str(Path(r.__file__).resolve())
        def run(*args, data=None):
            return subprocess.run([sys.executable, "-B", script, *args], input=data,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        req = run("--example")
        self.assertEqual(req.returncode, 0)
        self.assertEqual(json.loads(req.stdout), r.example())
        report = run("--stdin", data=req.stdout)
        self.assertEqual(report.returncode, 0)
        self.assertEqual(json.loads(report.stdout), r.review(r.example()))
        self.assertEqual(json.loads(run("--demo").stdout), json.loads(report.stdout))
        invalid = run("--stdin", data=b'{"secret":"not echoed","secret":0}')
        self.assertEqual(invalid.returncode, 2)
        self.assertNotIn(b"not echoed", invalid.stdout)
        req = json.dumps(self.geometry()).encode()
        out = run("--stdin", data=req)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout)["pressure4k"]["metrics"]["heads"], 8)


if __name__ == "__main__":
    unittest.main()
