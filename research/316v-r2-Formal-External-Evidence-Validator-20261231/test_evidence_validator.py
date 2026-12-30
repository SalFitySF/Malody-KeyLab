"""Pure synthetic independent contract and oracle tests; no audio/model access."""
import copy
import hashlib
import importlib.util
import itertools
import json
import os
import random
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
import evidence_validator as v


CLOCK = {"basis": "audio_relative_integer_us", "start_us": 0, "start_ns": 0,
         "end_ns": 2_000_000_000, "end_us": 2_000_001, "rounding": "NS_TO_US_HALF_UP"}
PRODUCER = {"id": "synthetic_example_producer", "version": "fixture_v1",
            "code_sha256": "1"*64, "weights_sha256": "2"*64}


def row(i, t, validity="VALID_ONSET", role="UNKNOWN", certainty="SOURCE_UNCERTAIN", confidence=700000):
    return {"id": i, "t_us": v.us_of_ns(t), "t_ns": t, "confidence_ppm": confidence,
            "event_validity": validity, "source_role": role, "source_certainty": certainty}


def point(r):
    return {k: r[k] for k in v.POINT_FIELDS}


def ref(i, t, kind="REQUIRED_PHYSICAL_EVENT"):
    return {"id": i, "t_ns": t, "t_us": v.us_of_ns(t), "role": kind}


def fixture(*, export=None, raw="same", raw_count=None, migrations=None, selected=None,
            intent="natural", cap=3, gap_us=28000, gap_ns=28000000, mode=None,
            plan=True, refs=None, negative=None, producer=None, clock=None):
    """Construct intentionally self-consistent synthetic claims (not trusted externally)."""
    c = copy.deepcopy(clock if clock is not None else CLOCK)
    p = copy.deepcopy(producer if producer is not None else PRODUCER)
    u = copy.deepcopy(export if export is not None else
                      [row("a",500_000_000), row("b",900_000_000,"TRUNCATION_ARTIFACT"),
                       row("c",1_200_000_000,"UNCERTAIN_EVENT")])
    u.sort(key=lambda r:(r["t_ns"],r["id"]))
    mm = sorted(copy.deepcopy(migrations or []), key=lambda r:r["target_id"])
    if raw is None:
        P = {"state":"NOT_OBSERVABLE","count":raw_count,"rows":None,
             "source_key":None,"capture_sha256":None}
    else:
        rr = sorted(copy.deepcopy(u if raw == "same" else raw), key=lambda r:(r["t_ns"],r["id"]))
        sk = {"kind":"COMPLETE_PRE_NMS_EXPORT","artifact_id":"synthetic_raw_capture",
              "producer_id":p["id"]}
        P = {"state":"OBSERVED","count":len(rr),"rows":rr,"source_key":sk,
             "capture_sha256":v.raw_capture_digest(c,p,rr,sk)}
    gc = v.geometric_digest(c,u)
    pc = v.digest(v.semantic_payload(c,p,P,u,mm))
    sh = v.snapshot_digest(c,p,P,u,mm,gc,pc)
    eligible = [q for q in u if v.eligible(q,intent)]
    ch = [point(q) for q in (eligible if selected is None else selected)]
    mode = mode or ("NATURAL" if cap is None else "UPPER_CAP")
    arms = [{"id":"arm","intent":intent,"mode":mode,"budget":cap,
             "min_spacing_us":gap_us,"min_spacing_ns":gap_ns,
             "pool_sha256":gc,"snapshot_sha256":sh,"selected":ch}]
    e = None
    if plan:
        rr = sorted(copy.deepcopy(refs if refs is not None else
                   [ref("r"+q["id"],q["t_ns"]) for q in u]),key=lambda r:(r["t_ns"],r["id"]))
        ns = sorted(copy.deepcopy(negative or []),key=lambda z:z["start_ns"])
        rh = v.digest({"clock":c,"references":rr})
        ph = v.eval_plan_hash(sh,rh,"physical_synthetic",20000,ns,arms)
        e = {"reference_basis":"physical_synthetic","tolerance_us":20000,"references":rr,
             "negative_spans":ns,"references_sha256":rh,"plan_sha256":ph}
    return {"schema":v.SCHEMA,"clock":c,"producer":p,"raw":P,
            "export":{"stage":"POST_NMS_EXPORT","count":len(u),"rows":u,
                      "canonical_rows":v.geometric_rows(u),"pool_sha256":gc,"producer_pool_sha256":pc},
            "migrations":mm,"eligibility_policy":v.POLICY,"claims":{"canonical_pool_sha256":gc,
                      "producer_pool_sha256":pc,"snapshot_sha256":sh},"arms":arms,"evaluation":e}


def caller_pins(clean):
    # Test fixture simulates a *prior*, independently provided caller registry.
    # Never infer or certify real-world identity from these fake hashes.
    q = copy.deepcopy(clean["claims"])
    reg = {clean["producer"]["id"]: {"producer":copy.deepcopy(clean["producer"]),**q}}
    e = clean["evaluation"]
    return reg, ({"plan_sha256":e["plan_sha256"],"references_sha256":e["references_sha256"]}
                 if e else None)


class TestFormalEvidence(unittest.TestCase):
    def expect_fail(self, obj, code=None):
        r=v.inspect(obj)
        self.assertEqual(r["status"],"FAIL")
        if code:
            self.assertEqual(r.get("reason"),code)

    def test_01_levels_and_nonnegative_semantics(self):
        q=fixture(); reg,ev=caller_pins(q)
        r=v.inspect(q,reg,ev)
        self.assertEqual(r["levels"],dict(L0="PASS",L1="PASS",L2="PASS",L3="PASS"))
        self.assertEqual(r["status"],"PASS")
        x=r["metrics"]["arm"]["roles_separately_not_additive"]["REQUIRED_PHYSICAL_EVENT"]
        self.assertEqual([x[k] for k in ("M_P","M_U","M_nonhard","M_E","K_E","M_S")],[3,3,2,1,1,1])
        self.assertEqual(x["losses"],{"pre_nms_to_export":0,"hard_invalid_exclusion":1,
            "intent_exclusion":1,"dual_gap_budget":0,"selection":0})
        self.assertEqual(v.inspect(q)["status"],"UNVERIFIED_PRODUCER")
        self.assertEqual(v.inspect(q,{})["levels"]["L2"],"UNVERIFIED_PRODUCER")
        self.assertEqual(v.inspect(q,reg)["levels"]["L3"],"NOT_OBSERVABLE")

    def test_02_opposite_validity_and_source_independent(self):
        q=fixture(); self.assertEqual(q["export"]["rows"][0]["source_role"],"UNKNOWN")
        self.assertEqual(v.inspect(q,*caller_pins(q))["status"],"PASS")
        q=fixture(intent="expanded")
        self.assertEqual(len(q["arms"][0]["selected"]),2)
        s=v.inspect(q,*caller_pins(q))
        self.assertEqual(s["metrics"]["arm"]["eligible_count"],2)
        self.assertEqual(s["status"],"PASS")
        low=row("low",1_400_000_000,"LOW_CONFIDENCE_CANDIDATE")
        self.expect_fail(fixture(export=[low],selected=[low],intent="expanded"),"SELECTED_INELIGIBLE")
        a=row("ab",1_400_000_000,"ABSTAIN")
        self.expect_fail(fixture(export=[a],selected=[a]),"SELECTED_INELIGIBLE")

    def test_03_r7_illegal_selected_hard_or_uncertain(self):
        q=fixture(); q["arms"][0]["selected"]=[point(x) for x in q["export"]["rows"]]
        self.expect_fail(q,"SELECTED_INELIGIBLE")
        q=fixture(); q["arms"][0]["selected"]=[point(q["export"]["rows"][2])]
        self.expect_fail(q,"SELECTED_INELIGIBLE")

    def test_04_dual_clock_exact_and_below(self):
        a=row("a",500_000_490); b=row("b",528_000_490)
        q=fixture(export=[a,b],cap=2)
        self.assertEqual(v.inspect(q,*caller_pins(q))["status"],"PASS")
        b=row("b",527_999_510)
        self.assertEqual(b["t_us"]-a["t_us"],28000)
        self.assertEqual(b["t_ns"]-a["t_ns"],27999020)
        self.expect_fail(fixture(export=[a,b],cap=2),"SELECTED_DUAL_CLOCK_COLLISION")
        q=fixture(export=[a,b],cap=2,selected=[a])
        r=v.inspect(q,*caller_pins(q))
        x=r["metrics"]["arm"]["roles_separately_not_additive"]["REQUIRED_PHYSICAL_EVENT"]
        self.assertEqual([x[k] for k in ("M_E","K_E","M_S")],[2,1,1])
        self.assertEqual(x["losses"]["dual_gap_budget"],1)

    def test_05_strict_budget_and_zero(self):
        for cap in (True, False, 1.0, -1, "1"):
            with self.subTest(cap=cap):
                self.expect_fail(fixture(cap=cap),"BUDGET")
        self.expect_fail(fixture(cap=0),"BUDGET_EXCEEDED")
        q=fixture(cap=0,selected=[])
        self.assertEqual(v.inspect(q,*caller_pins(q))["status"],"PASS")
        q=fixture(cap=None,mode="NATURAL")
        self.assertEqual(v.inspect(q,*caller_pins(q))["status"],"PASS")
        q=fixture(cap=2,mode="DIAGNOSTIC_QUOTA")
        self.assertEqual(v.inspect(q,*caller_pins(q))["levels"]["L3"],"NOT_OBSERVABLE")

    def test_06_missing_raw_not_observable_even_with_pins(self):
        for count in (None,5):
            q=fixture(raw=None,raw_count=count)
            r=v.inspect(q,*caller_pins(q))
            self.assertEqual(r["levels"],dict(L0="PASS",L1="PASS",L2="PASS",L3="NOT_OBSERVABLE"))
            self.assertEqual(r["raw_to_export"],"NOT_OBSERVABLE")
            x=r["metrics"]["arm"]["roles_separately_not_additive"]["REQUIRED_PHYSICAL_EVENT"]
            self.assertIsNone(x["M_P"]);self.assertIsNone(x["losses"]["pre_nms_to_export"])
        self.expect_fail(fixture(raw=None,raw_count=1),"RAW_COUNT_SMALLER_THAN_EXPORT")

    def test_07_observed_incomplete_raw_and_capture(self):
        q=fixture(); only=[q["raw"]["rows"][0]]
        self.expect_fail(fixture(raw=only),"EXPORT_NOT_EXACT_RAW_SUBSET")
        q["raw"]["rows"]=None
        self.expect_fail(q,"ROW_LIMIT")
        q=fixture(); q["raw"]["capture_sha256"]="a"*64
        self.expect_fail(q,"RAW_CAPTURE_DIGEST")
        q=fixture(); q["raw"]["source_key"]["producer_id"]="wrong"
        self.expect_fail(q,"RAW_SOURCE_ID")

    def test_08_alias_mutations_and_absent_claims_under_all_pins(self):
        clean=fixture();reg,ev=caller_pins(clean)
        variants=[]
        for target,key,val in [
            ("raw","count",123456),("raw","is_unconstrained_raw_pool",True),
            ("export","stage","PRE_NMS_RAW"),("export","count",2),
            ("export","canonical_rows",None),("export","pool_sha256","f"*64),
            ("export","producer_pool_sha256","e"*64),("claims","snapshot_sha256","d"*64),
            ("claims","producer_pool_sha256","c"*64)]:
            q=copy.deepcopy(clean);q[target][key]=val;variants.append(q)
        for target,key in [("export","canonical_rows"),("claims","producer_pool_sha256"),
                           ("export","producer_pool_sha256"),("raw","source_key")]:
            q=copy.deepcopy(clean);del q[target][key];variants.append(q)
        q=copy.deepcopy(clean);q["export"]["canonical_rows"][0]["t_us"]+=10000;variants.append(q)
        q=copy.deepcopy(clean);q["export"]["rows"][0]["abstain"]=True;variants.append(q)
        q=copy.deepcopy(clean);q["export"]["rows"][0]["event_validity"]="ABSTAIN";variants.append(q)
        for idx,q in enumerate(variants):
            with self.subTest(idx=idx):
                self.assertEqual(v.inspect(q,reg,ev)["status"],"FAIL")

    def test_09_semantic_self_resign_fails_old_trusted_pins(self):
        clean=fixture();reg,ev=caller_pins(clean)
        for field,val in (("source_role","TONAL_MELODY"),("event_validity","ABSTAIN")):
            u=copy.deepcopy(clean["export"]["rows"]);u[0][field]=val
            q=fixture(export=u)
            self.assertEqual(q["claims"]["canonical_pool_sha256"],clean["claims"]["canonical_pool_sha256"])
            self.assertNotEqual(q["claims"]["producer_pool_sha256"],clean["claims"]["producer_pool_sha256"])
            self.assertEqual(v.inspect(q)["levels"]["L1"],"PASS")
            self.assertEqual(v.inspect(q,reg,ev)["levels"]["L2"],"FAIL")
        p=copy.deepcopy(PRODUCER);p["version"]="renamed"
        q=fixture(producer=p)
        self.assertEqual(v.inspect(q,reg,ev)["levels"]["L2"],"FAIL")
        p["id"]="unknown_producer";q=fixture(producer=p)
        self.assertEqual(v.inspect(q,reg,ev)["levels"]["L2"],"UNVERIFIED_PRODUCER")
        q["trusted_registry"]=reg
        self.expect_fail(q,"ENVELOPE_FIELDS")
        q=fixture(raw=None,raw_count=10);reg2,ev2=caller_pins(q)
        changed=fixture(raw=None,raw_count=11)
        self.assertEqual(v.inspect(changed,reg2,ev2)["levels"]["L2"],"FAIL")

    def test_10_detached_snapshot_no_mutable_alias(self):
        q=fixture();s=v.validate_l1(q); b=s.payload; h=s.bundle_sha256
        q["raw"]["rows"][0]["event_validity"]="ABSTAIN";q["arms"][0]["selected"].clear()
        copy_out=s.detached();copy_out["export"]["rows"].clear();copy_out["claims"].clear()
        self.assertEqual(s.payload,b);self.assertEqual(s.bundle_sha256,h)
        self.assertEqual(len(s.detached()["export"]["rows"]),3)
        self.assertEqual(len(s.detached()["arms"][0]["selected"]),1)
        with self.assertRaises(FrozenInstanceError):
            s.payload=b"{}"

    def test_11_identity_membership_and_duplicate(self):
        q=fixture();q["arms"][0]["selected"][0]["id"]="not_exported"
        self.expect_fail(q,"SELECTED_OUTSIDE_EXPORT")
        q=fixture();q["arms"][0]["selected"][0]["t_ns"]+=100
        self.expect_fail(q,"SELECTED_CLOCK_DRIFT")
        q=fixture();q["arms"][0]["selected"]*=2
        self.expect_fail(q,"DUPLICATE_ID")
        q=fixture();q["raw"]["rows"]*=2
        self.expect_fail(q,"DUPLICATE_ID")
        q=fixture();q["export"]["rows"][0]["t_us"]+=1
        self.expect_fail(q,"DUAL_CLOCK_MISMATCH")
        q=fixture();q["export"]["rows"][0]["confidence_ppm"]=True
        self.expect_fail(q,"CONFIDENCE")
        q=fixture();q["raw"]["rows"][0]["t_ns"]=-1
        self.expect_fail(q,"EVENT_BOUNDS")

    def test_12_migrations_separate_not_negative_loss(self):
        p=[row("a",500_000_000),row("b",900_000_000)]
        u=[row("a",510_000_000),row("b",900_000_000),row("c",1_200_000_000)]
        mm=[{"kind":"RELOCALIZED","source_id":"a","source_t_ns":500_000_000,
             "target_id":"a","target_t_ns":510_000_000},
            {"kind":"NEW_POINT","source_id":None,"source_t_ns":None,
             "target_id":"c","target_t_ns":1_200_000_000}]
        q=fixture(export=u,raw=p,migrations=mm)
        r=v.inspect(q,*caller_pins(q))
        self.assertEqual(r["levels"]["L1"],"PASS")
        self.assertEqual(r["levels"]["L2"],"PASS")
        self.assertEqual(r["levels"]["L3"],"NOT_OBSERVABLE")
        self.assertEqual(r["raw_reason"],"MIGRATIONS_NOT_COMPARABLE")
        x=r["metrics"]["arm"]["roles_separately_not_additive"]["REQUIRED_PHYSICAL_EVENT"]
        self.assertIsNone(x["M_P"]);self.assertEqual(x["M_U"],3)
        self.expect_fail(fixture(export=u,raw=p,migrations=mm[:1]),"EXPORT_NOT_EXACT_RAW_SUBSET")
        mm[0]["source_t_ns"]+=100
        self.expect_fail(fixture(export=u,raw=p,migrations=mm),"MIGRATION_SOURCE_CLOCK")
        self.expect_fail(fixture(export=u,raw=None,migrations=mm),"MIGRATION_SOURCE_NOT_OBSERVABLE")
        b=copy.deepcopy(p[0]);b["event_validity"]="TRUNCATION_ARTIFACT"
        q=fixture(raw=[p[0]],export=[b],migrations=[{"kind":"RECLASSIFIED","source_id":"a",
             "source_t_ns":p[0]["t_ns"],"target_id":"a","target_t_ns":b["t_ns"]}])
        self.assertEqual(v.inspect(q,*caller_pins(q))["raw_to_export"],"NOT_OBSERVABLE")

    def test_13_l3_freeze_plan_and_optional_not_additive(self):
        u=[row("a",500_000_000),row("b",900_000_000)]
        refs=[ref("r1",500_000_000),ref("r2",900_000_000,"OPTIONAL_EXPRESSION")]
        q=fixture(export=u,refs=refs)
        reg,ev=caller_pins(q)
        s=v.inspect(q,reg,ev);self.assertEqual(s["status"],"PASS")
        m=s["metrics"]["arm"]["roles_separately_not_additive"]
        self.assertEqual(m["REQUIRED_PHYSICAL_EVENT"]["M_S"],1)
        self.assertEqual(m["OPTIONAL_EXPRESSION"]["M_S"],1)
        newer=fixture(export=u,refs=[ref("r1",500_000_000),ref("r2",910_000_000,"OPTIONAL_EXPRESSION")])
        self.assertEqual(v.inspect(newer,reg,ev)["levels"]["L3"],"FAIL")
        altered=fixture(export=u,refs=refs,cap=2)
        self.assertEqual(v.inspect(altered,reg,ev)["levels"]["L3"],"FAIL")
        q=fixture(export=u,plan=False)
        self.assertEqual(v.inspect(q,*caller_pins(q))["levels"]["L3"],"NOT_OBSERVABLE")

    def test_14_negative_declared_spans(self):
        a=row("a",500_000_000);b=row("b",1_200_000_000)
        q=fixture(export=[a,b],refs=[ref("r1",500_000_000)],negative=[
            {"start_ns":1_100_000_000,"end_ns":1_300_000_000,"kind":"verified_no_target"}])
        r=v.inspect(q,*caller_pins(q))
        self.assertEqual(r["metrics"]["arm"]["negative_hits_in_declared_spans"]["verified_no_target"],1)
        q=fixture(export=[a,b],negative=[{"start_ns":1_100_000_000,"end_ns":1_300_000_000,"kind":"verified_no_target"}])
        self.expect_fail(q,"NEGATIVE_REFERENCE_CONFLICT")

    def test_15_transport_reorder_hash(self):
        q=fixture();s=v.validate_l1(q)
        for arr in (q["raw"]["rows"],q["export"]["rows"],q["export"]["canonical_rows"],
                    q["evaluation"]["references"]):
            arr.reverse()
        z=v.validate_l1(q)
        self.assertEqual(s.bundle_sha256,z.bundle_sha256)
        self.assertEqual(s.payload,z.payload)

    def test_16_exact_clock_bounds_and_half_up(self):
        self.assertEqual(v.us_of_ns(500000499),500000)
        self.assertEqual(v.us_of_ns(500000500),500001)
        q=fixture(export=[row("a",1_999_999_999)])
        self.assertEqual(v.inspect(q,*caller_pins(q))["status"],"PASS")
        q=fixture();q["clock"]["end_us"]=2_000_000
        self.expect_fail(q,"CLOCK_BOUNDS")
        q=fixture();q["clock"]["start_ns"]=False
        self.expect_fail(q,"CLOCK_BOUNDS")

    def test_17_bruteforce_oracle(self):
        rng=random.Random(316027)
        def brute_match(p,r,tol):
            if not p or not r:
                return 0
            ret=brute_match(p[1:],r,tol)
            for j,rf in enumerate(r):
                if abs(p[0]["t_ns"]-rf["t_ns"])<=tol:
                    ret=max(ret,1+brute_match(p[1:],r[:j]+r[j+1:],tol))
            return ret
        for seed in range(420):
            p=sorted([row("p"+str(i),rng.randrange(0,100)*1000+rng.randrange(0,1000))
                      for i in range(rng.randint(0,7))],key=lambda x:(x["t_ns"],x["id"]))
            refs=sorted([ref("r"+str(i),rng.randrange(0,100)*1000+rng.randrange(0,1000))
                         for i in range(rng.randint(0,5))],key=lambda x:(x["t_ns"],x["id"]))
            tol=rng.randint(0,30)*1000;gap_us=rng.randint(0,25);gap_ns=rng.randint(0,25000)
            cap=rng.randint(0,7)
            self.assertEqual(v.match_count(p,refs,tol),brute_match(p,refs,tol),seed)
            best=0
            for n in range(min(len(p),cap)+1):
                for sub in itertools.combinations(p,n):
                    if all(v.dual_gap(a,b,gap_us,gap_ns) for a,b in zip(sub,sub[1:])):
                        best=max(best,brute_match(list(sub),refs,tol))
            self.assertEqual(v.match_count(p,refs,tol,cap=cap,gap_us=gap_us,gap_ns=gap_ns,
                                           enforce_gap=True),best,seed)

    def test_18_legacy_304a_exact_geometry_parity(self):
        path=os.environ.get("KEYLAB_PUBLIC_304A")
        if not path:
            self.skipTest("supply caller-owned public 304a-r2 source via KEYLAB_PUBLIC_304A")
        pp=Path(path); data=pp.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),"06da53db37becd5b94c09532df00183473a7894a756c9af28b0aff651f0e5045")
        spec=importlib.util.spec_from_file_location("legacy_304a_public",pp)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        q=fixture();s=v.validate_l1(q)
        c=q["clock"]; gr=q["export"]["canonical_rows"]
        self.assertEqual(old.pool_digest(c["basis"],c["start_us"],c["end_us"],gr),s.canonical_pool_sha256)
        rng=random.Random(316081)
        for i in range(200):
            p=sorted([row("p"+str(j),t*1000) for j,t in enumerate(rng.sample(range(0,200),rng.randrange(1,12)))],
                     key=lambda z:z["t_ns"])
            refs=sorted([ref("r"+str(j),t*1000) for j,t in enumerate(rng.sample(range(0,200),rng.randrange(1,12)))],
                        key=lambda z:z["t_ns"])
            tol=rng.randrange(0,35);cap=rng.randrange(0,12);gap=rng.randrange(0,45)
            pp=[{"id":x["id"],"t_us":x["t_us"]} for x in p]
            rr=[{"id":x["id"],"t_us":x["t_us"]} for x in refs]
            self.assertEqual(old.feasible_hits(pp,rr,tol,cap,gap),
                             v.match_count(p,refs,tol*1000,cap=cap,gap_us=gap,gap_ns=gap*1000,enforce_gap=True),i)

    def test_19_cli_and_json_strictness(self):
        with self.assertRaisesRegex(v.Invalid,"DUPLICATE_JSON_KEY"):
            v.read_json(b'{"x":1,"x":2}')
        with self.assertRaisesRegex(v.Invalid,"NONFINITE_JSON"):
            v.read_json(b'{"x":NaN}')
        app=Path(v.__file__)
        run=subprocess.run([sys.executable,"-B",str(app)],input=v.canonical_bytes(fixture()),
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
        self.assertEqual(run.returncode,0)
        self.assertEqual(json.loads(run.stdout)["status"],"UNVERIFIED_PRODUCER")
        bad=subprocess.run([sys.executable,"-B",str(app)],input=b'{"x":1,"x":2}',
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
        self.assertEqual(bad.returncode,2)
        self.assertEqual(json.loads(bad.stdout)["levels"]["L0"],"FAIL")

    def test_20_preNMS_structure_not_formal_raw_without_caller_pins(self):
        q=fixture()
        a=v.inspect(q)
        self.assertEqual(a["raw_relationship_L1"],"PASS")
        self.assertEqual(a["raw_to_export"],"NOT_OBSERVABLE")
        self.assertEqual(a["raw_provenance"],"UNVERIFIED_PRODUCER")
        self.assertEqual(a["metrics_scope"],"L1_SELF_ASSERTED_DIAGNOSTIC_ONLY")
        self.assertIsNone(a["metrics"]["arm"]["roles_separately_not_additive"]["REQUIRED_PHYSICAL_EVENT"]["M_P"])
        reg,ev=caller_pins(q)
        b=v.inspect(q,reg,ev)
        self.assertEqual(b["raw_provenance"],"PASS")
        self.assertEqual(b["raw_to_export"],"PASS")
        self.assertEqual(b["metrics_scope"],"L3_PINNED_SUPPLIED_EVALUATION")

    def test_21_nonphysical_reference_basis_cannot_claim_physical(self):
        q=fixture()
        e=q["evaluation"]
        e["reference_basis"]="anonymized_author"
        self.expect_fail(q,"REFERENCE_ROLE_BASIS")
        for r in e["references"]:
            r["role"]="REQUIRED_REFERENCE_EVENT"
        e["references_sha256"]=v.digest({"clock":q["clock"],"references":e["references"]})
        e["plan_sha256"]=v.eval_plan_hash(q["claims"]["snapshot_sha256"],e["references_sha256"],
            e["reference_basis"],e["tolerance_us"],e["negative_spans"],q["arms"])
        r=v.inspect(q,*caller_pins(q))
        self.assertEqual(r["status"],"PASS")
        m=r["metrics"]["arm"]["roles_separately_not_additive"]
        self.assertEqual(m["REQUIRED_REFERENCE_EVENT"]["reference_count"],3)
        self.assertEqual(m["REQUIRED_PHYSICAL_EVENT"]["reference_count"],0)

    def test_22_source_retention_not_a_relocation(self):
        p=[row("a",500_000_000)]
        u=p+[row("b",510_000_000)]
        q=fixture(raw=p,export=u,selected=[p[0]],migrations=[
            {"kind":"RELOCALIZED","source_id":"a","source_t_ns":500_000_000,
             "target_id":"b","target_t_ns":510_000_000}])
        self.expect_fail(q,"MIGRATION_SOURCE_RETAINED")

    def test_23_legacy_duration_exact_fine_clock_limit(self):
        # Largest fine endpoint whose largest in-bounds ns rounds below the
        # exclusive legacy MAX_DURATION. Values above are rejected, never clipped.
        limit=86_399_999_999_500
        self.assertEqual(v.MAX_LEGACY_US,86_400_000_000)
        def clock(end):
            return {**CLOCK,"end_ns":end,"end_us":v.us_of_ns(end-1)+1}
        for end in (1,limit-1,limit):
            c=clock(end);q=fixture(clock=c,export=[row("edge",end-1)],cap=1)
            with self.subTest(end=end):
                report=v.inspect(q,*caller_pins(q))
                self.assertEqual(report["status"],"PASS")
                self.assertEqual(v.validate_l1(q).detached()["clock"],c)
        self.assertEqual(clock(limit)["end_us"],v.MAX_LEGACY_US)
        for end in (limit+1,v.MAX_NS):
            c=clock(end)
            with self.subTest(end=end):
                self.expect_fail(fixture(clock=c,export=[row("edge",end-1)],cap=1),
                                 "LEGACY_CLOCK_DURATION_LIMIT")
        for end in (-1,0,v.MAX_NS+1,2**63,10**30):
            with self.subTest(end=end):
                with self.assertRaisesRegex(v.Invalid,"CLOCK_BOUNDS"):
                    v.clock_checked(clock(end))

    def test_24_legacy_304a_max_duration_true_parity(self):
        path=os.environ.get("KEYLAB_PUBLIC_304A")
        if not path:
            self.skipTest("supply caller-owned public 304a-r2 source via KEYLAB_PUBLIC_304A")
        pp=Path(path)
        self.assertEqual(hashlib.sha256(pp.read_bytes()).hexdigest(),"06da53db37becd5b94c09532df00183473a7894a756c9af28b0aff651f0e5045")
        spec=importlib.util.spec_from_file_location("legacy_304a_duration_public",pp)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        self.assertEqual(old.MAX_DURATION,v.MAX_LEGACY_US)
        lim=old.MAX_DURATION*1000-500
        c={**CLOCK,"end_ns":lim,"end_us":v.us_of_ns(lim-1)+1}
        q=fixture(clock=c,export=[row("last",lim-1)],cap=1)
        s=v.validate_l1(q)
        self.assertEqual(old.pool_digest(c["basis"],0,c["end_us"],q["export"]["canonical_rows"]),
                         s.canonical_pool_sha256)
        self.assertEqual(q["export"]["rows"][0]["t_us"],old.MAX_DURATION-1)
        self.assertEqual(v.inspect(q,*caller_pins(q))["status"],"PASS")
        c={**CLOCK,"end_ns":lim+1,"end_us":v.us_of_ns(lim)+1}
        q=fixture(clock=c,export=[row("last",lim)],cap=1)
        self.expect_fail(q,"LEGACY_CLOCK_DURATION_LIMIT")
        with self.assertRaisesRegex(old.Invalid,"CLOCK_OR_BOUNDS"):
            old.pool_digest(c["basis"],0,c["end_us"],q["export"]["canonical_rows"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
