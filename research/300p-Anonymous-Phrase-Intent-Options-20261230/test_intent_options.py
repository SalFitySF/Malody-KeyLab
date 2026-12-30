"""Synthetic-only editorial option contracts; no musical material."""
from copy import deepcopy
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import unittest

from intent_options import SCHEMA, example, report

def request(t, selected=(), supported=(), required=(), optional=(), **kwargs):
    sets = [set(q) for q in (selected, supported, required, optional)]
    return dict(schema=SCHEMA, clock="audio_relative_integer_ms", keys=6,
                start_ms=0, end_ms=max(t, default=0)+1000, intent="natural",
                times_ms=list(t), **dict(zip(("selected","observed_support",
                "must_keep","optional"), [[i in q for i in range(len(t))]
                 for q in sets])), cuts_ms=[], protected_spans=[], rest_spans=[],
                focus_spans=[], boundary_guard_ms=0, competition_gap_ms=0) | kwargs

def choices(q):
    return {k:v["candidate_ids"] for k,v in report(q)["plans"].items()}

class IntentContracts(unittest.TestCase):
    def test_demo_exact_nested_variants_no_mutation(self):
        q=example();before=deepcopy(q); z=report(q)
        self.assertEqual(z["requested_intent"],"natural")
        self.assertEqual(choices(q),{"backbone":[0,4,8],
                                     "natural":[0,2,4,8],
                                     "full":[0,1,2,3,4,8]})
        self.assertEqual(q,before)
        self.assertEqual(z["focus_choices"],[dict(kind="weak",span_ms=[150,450],
                              optional_removals=1,optional_additions=2,caller_context_only=True)])
        self.assertTrue(z["plans"]["full"]["not_a_difficulty_or_playability_estimate"])
        self.assertEqual(z["plans"]["full"]["phrase_review"]["original_selected_rows"],6)

    def test_same_proposals_for_each_requested_intent(self):
        q=example();base=choices(q)
        for intent in ("backbone","natural","full"):
            q["intent"]=intent
            self.assertEqual(report(q)["requested_intent"],intent)
            self.assertEqual(choices(q),base)

    def test_unknown_original_and_unknown_optional(self):
        q=request([100,200,300,400],selected=[0,1],supported=[2],required=[0],
                  optional=[1,2,3])
        self.assertEqual(choices(q),{"backbone":[0,1],"natural":[0,1],"full":[0,1,2]})
        self.assertEqual(report(q)["choice_space"]["blocked_optional_counts"],
                         {"unknown_support_no_change":2})

    def test_protected_and_rest_both_states(self):
        q=request([100,200,300,400,500,600],selected=[0,1,5],supported=range(6),
                  required=[0,5],optional=[1,2,3,4],protected_spans=[[190,301]],
                  rest_spans=[[400,500]])
        z=choices(q)
        self.assertEqual(z["backbone"],[0,1,5])
        self.assertEqual(z["full"],[0,1,4,5])  # rest end is half-open
        q["selected"][3]=True
        with self.assertRaises(ValueError):report(q)

    def test_cuts_guards_and_no_borrowed_backbone(self):
        t=[100,200,490,500,510,520,700,800]
        q=request(t,selected=[0,1,6],supported=range(8),required=[0],
                  optional=[1,2,3,4,5,6,7],cuts_ms=[500],boundary_guard_ms=10)
        z=choices(q)
        self.assertEqual(z["backbone"],[0,6])
        self.assertEqual(z["full"],[0,1,5,6,7])
        self.assertEqual(report(q)["choice_space"]["blocked_optional_counts"],
                         {"locked_or_intentional_rest":3,
                          "no_explicit_backbone_in_same_unlocked_segment":1})

    def test_protection_edges_do_not_lend_anchor(self):
        q=request([100,200,300,400,500],selected=[0,2,4],supported=range(5),
                  required=[0],optional=[1,2,3,4],protected_spans=[[190,210]])
        self.assertEqual(choices(q)["backbone"],[0,2,4])

    def test_distinct_gap_and_competition_abstain_both(self):
        q=request([100,115,140,200,215,245,300],selected=[0,6],supported=range(7),
                  required=[0,6],optional=[1,2,3,4,5],competition_gap_ms=30)
        z=choices(q)
        self.assertEqual(z["full"],[0,2,5,6])  # 30 exactly is not a conflict
        self.assertEqual(report(q)["choice_space"]["blocked_optional_counts"],
                         {"competing_supported_additions":2,"near_original_selection":1})

    def test_near_original_optional_is_not_removed(self):
        q=request([100,120,200,220,300],selected=[0,1,2,3,4],supported=range(5),
                  required=[0,4],optional=[1,2,3],competition_gap_ms=30)
        self.assertEqual(choices(q)["backbone"],[0,1,2,3,4])

    def test_fast_protected_no_advisory_choice_no_false_negative(self):
        t=[100,140,180,220,260,500,800]
        q=request(t,selected=range(7),supported=range(7),required=[5,6],
                  optional=range(5),competition_gap_ms=80,
                  protected_spans=[[80,300]],focus_spans=[dict(kind="fast",span_ms=[80,300])])
        r=report(q)
        self.assertTrue(r["choice_space"]["no_variation_available"])
        self.assertEqual(r["focus_choices"],[])
        self.assertEqual(r["plans"]["backbone"]["candidate_ids"],list(range(7)))

    def test_no_blind_fill_from_empty_or_unknown(self):
        q=request([100,200,300],supported=[0,2],optional=[0,1,2],
                  rest_spans=[[250,350]])
        self.assertEqual(choices(q),{"backbone":[],"natural":[],"full":[0]})
        self.assertTrue(report(request([]))["choice_space"]["no_variation_available"])

    def test_schema_and_conflicts_rejected(self):
        bad=[]
        for k,v in (("intent","hard"),("keys",5),("times_ms",[2]*9),
                    ("must_keep",[True]*9),("optional",[1]*9),
                    ("competition_gap_ms",True),("boundary_guard_ms",-1),
                    ("protected_spans",[[200,300],[250,400]]),
                    ("focus_spans",[dict(kind="vocals",span_ms=[200,300])]),
                    ("focus_spans",[dict(kind="weak",span_ms=[300,400]),
                                    dict(kind="weak",span_ms=[350,500])]),
                    ("rest_spans",[[99,101]])):
            q=example();q[k]=v;bad.append(q)
        q=example();q["audio_path"]="opaque";bad.append(q)
        q=example();q["times_ms"][-1]=q["end_ms"];bad.append(q)
        for q in bad:
            with self.subTest(q=q):
                with self.assertRaises(ValueError):report(q)

    def test_randomized_bruteforce_choice_contract(self):
        rng=Random(300)
        for _ in range(600):
            n=rng.randrange(0,24)
            t=sorted(rng.sample(range(1,999),n));sel={i for i in range(n) if rng.randrange(2)}
            pos={i for i in range(n) if rng.randrange(2)}
            req={i for i in sel if rng.randrange(3)==0}
            opt={i for i in range(n) if i not in req and rng.randrange(2)}
            cut=rng.choice([300,500,700]);g=rng.choice([0,10,50]);h=rng.choice([0,20,60])
            locks=[[400,450]]
            q=request(t,sel,pos,req,opt,end_ms=1000,cuts_ms=[cut],
                      boundary_guard_ms=h,competition_gap_ms=g,protected_spans=locks)
            before=deepcopy(q);z=report(q);self.assertEqual(q,before)
            # Independent direct O(N^2) calculation, no imported bisection logic.
            def locked(x):
                return any(abs(x-y)<=h for y in (0,cut,1000)) or 400<=x<450
            edges={0,cut,1000,400,450}
            for y in (0,cut,1000):
                edges.update((max(0,y-h),min(1000,y+h+1)))
            def segment(x):
                # Raw edges inside merged locks cannot separate any unlocked point.
                return sum(v<=x for v in edges)
            anchored={segment(t[i]) for i in req if not locked(t[i])}
            rm={i for i in sel&opt&pos if not locked(t[i]) and segment(t[i]) in anchored
                and not any(j!=i and abs(t[i]-t[j])<g for j in sel)}
            candidate={i for i in (opt&pos)-sel if not locked(t[i])
                       and not any(abs(t[i]-t[j])<g for j in sel)}
            ad={i for i in candidate if not any(j!=i and abs(t[i]-t[j])<g for j in candidate)}
            p=z["plans"]
            self.assertEqual(p["backbone"]["candidate_ids"],sorted(sel-rm))
            self.assertEqual(p["natural"]["candidate_ids"],sorted(sel))
            self.assertEqual(p["full"]["candidate_ids"],sorted(sel|ad))
            self.assertEqual(z["choice_space"]["possible_removals"],len(rm))
            self.assertEqual(z["choice_space"]["possible_additions"],len(ad))
            for name, expected in (("backbone",sel-rm),("natural",sel),("full",sel|ad)):
                self.assertEqual(p[name]["times_ms"],[t[i] for i in sorted(expected)])
                self.assertTrue(req<=expected)
                self.assertTrue((expected-sel)<=pos)
                self.assertTrue(all((i in expected)==(i in sel) for i in range(n) if locked(t[i])))

    def test_actual_stdin_demo_and_generic_error(self):
        f=Path(__file__).with_name("intent_options.py")
        def cli(mode, raw=b""):
            return subprocess.run([sys.executable,"-B",str(f),mode],input=raw,
                                  capture_output=True,check=False,timeout=20)
        e=cli("--example"); self.assertEqual(e.returncode,0)
        r=cli("--stdin",e.stdout); d=cli("--demo")
        self.assertEqual(r.returncode,d.returncode,0)
        self.assertEqual(json.loads(r.stdout),json.loads(d.stdout))
        for raw in (b'{"schema":"private-value","schema":"x"}',
                    b'{"schema":"private-value","x":NaN}',b'[]'):
            bad=cli("--stdin",raw);self.assertEqual(bad.returncode,2)
            self.assertEqual(json.loads(bad.stdout)["status"],"invalid_request")
            self.assertNotIn(b"private-value",bad.stdout+bad.stderr)

if __name__=="__main__":
    unittest.main()
