"""Synthetic-only staged audit contracts; no audio/model/user data."""
import copy,random,itertools,struct,unittest
from pathlib import Path
import policy_replay as v
E=v.load_base(Path(__file__).resolve().parent.parent/'316v-r2-Formal-External-Evidence-Validator-20261231'/'evidence_validator.py')
def S(x,encoding="DECIMAL_EXACT"):return {"encoding":encoding,"value":x}
def P(id,ns):return dict(id=id,t_ns=ns,t_us=(int(ns)+500)//1000)
def cfg(encoding="DECIMAL_EXACT",threshold="0.40",mode="NATURAL"):
    return dict(algorithm="EXACT_THRESHOLD_CHRONOLOGICAL_V1" if mode=="NATURAL" else "EXACT_THRESHOLD_SCORE_RANK_CAP_V1",
       score_encoding=encoding,threshold=S(threshold,encoding),comparison=">=",mode=mode,cap=None if mode=="NATURAL" else 2,
       gap_us=1,gap_ns=1,p0_validities=["VALID_ONSET"],native_validities=["VALID_ONSET"],proposal_states=["KEEP","UNKNOWN"])
def rebuild(z):
    prev=None
    for s in z["stages"]:
        s["previous_sha256"]=prev;s["sha256"]=v.stage_hash(E,s["name"],prev,s["content"]);prev=s["sha256"]
    return z
def fixture(scores=None,policy=None,selected=None,coords=None):
    policy=policy or cfg();scores=scores or [S("0.399999"),S("0.40"),S("0.400001"),S("0.40")]
    coords=coords or [0,60000000,120000000,180000000]
    pp=[P("r"+str(i),n) for i,n in enumerate(coords)];rows=[dict(x,score=s,p0_validity="VALID_ONSET") for x,s in zip(pp,scores)]
    native=[dict(id=x["id"],native_validity="VALID_ONSET" if i!=3 else "UNCERTAIN_EVENT") for i,x in enumerate(pp)]
    phys=[dict(id=x["id"],physical_state="UNKNOWN",source_role="UNKNOWN",source_certainty="SOURCE_UNCERTAIN") for x in pp]
    intents=[dict(id=x["id"],proposal="UNKNOWN") for x in pp]
    assoc=[dict(original_id=x["id"],original_t_ns=x["t_ns"],status="EXACT",target=x,alternatives=[]) for x in pp]
    chosen=[pp[i] for i in ([1,2] if selected is None else selected)]
    cs=[dict(rows=rows),dict(rows=native),dict(rows=phys),dict(rows=intents),dict(rows=assoc),dict(selected=chosen,displayed_policy=copy.deepcopy(policy)),dict(selected=copy.deepcopy(chosen))]
    duration=1000000000
    z=dict(schema=v.SCHEMA,clock=dict(basis="audio_relative_integer_us",rounding="NS_TO_US_HALF_UP",start_ns=0,start_us=0,end_ns=duration,end_us=E.us_of_ns(duration-1)+1),
        producer=dict(id="synthetic",version="v1",code_sha256="a"*64,weights_sha256="b"*64),stages=[dict(name=n,content=s) for n,s in zip(v.NAMES,cs)],
        execution_capture=dict(artifact_sha256="c"*64,policy=policy),
        evaluation=dict(references=[P("ref"+str(i),n) for i,n in enumerate(coords)],tolerance_ns=30000000,reference_basis="physical_synthetic"))
    return rebuild(z)
def trusted(z,sem=True):
    cfg=z["execution_capture"]
    return dict(producer_sha256=E.digest(z["producer"]),original_pool_sha256=v.p0_hash(E,z["clock"],z["producer"],z["stages"][0]["content"]["rows"]),
      stage_chain_sha256=z["stages"][-1]["sha256"],execution_capture_sha256=E.digest(cfg) if cfg else None,
      policy_sha256=E.digest(cfg["policy"]) if cfg else None,evaluation_sha256=E.digest(z["evaluation"]) if z["evaluation"] is not None else None,policy_semantics_independently_verified=sem)
class Contract(unittest.TestCase):
    def test_decimal_boundary_eligibility(self):
        z=fixture();r=v.inspect(z,E,trusted(z));self.assertEqual(r["actual_policy_replay"],"PASS");self.assertEqual(r["levels"]["L3"],"PASS");self.assertEqual(r["metrics"]["selected_matches"],2);self.assertEqual(r["metrics"]["eligible_subset_capacity"],2)
        # Same score at threshold but different independent native eligibility.
        x=copy.deepcopy(z);x["stages"][5]["content"]["selected"].append(P("r3",180000000));x["stages"][6]["content"]["selected"].append(P("r3",180000000));rebuild(x)
        with self.assertRaises(v.Invalid):v.inspect(x,E,trusted(x))
    def test_ieee_exact_boundary(self):
        for enc,fmt,at in [("IEEE754_BINARY32",">f","3ecccccd"),("IEEE754_BINARY64",">d","3fd999999999999a")]:
            n=int(at,16);w=len(at);ss=[S(format(n+j,"0"+str(w)+"x"),enc) for j in (-1,0,1,0)]
            z=fixture(ss,cfg(enc,at));self.assertEqual(v.inspect(z,E,trusted(z))["actual_policy_replay"],"PASS")
            p=cfg(enc,at);p["comparison"]=">";z=fixture(ss,p,selected=[2]);self.assertEqual(v.inspect(z,E,trusted(z))["actual_policy_replay"],"PASS")
            # Same displayed decimal ratio but IEEE representation is not silently converted.
            z["stages"][0]["content"]["rows"][0]["score"]=S("0.4");rebuild(z);self.assertEqual(v.inspect(z,E,trusted(z))["replay_reason"],"UNREPRESENTED_COMPARISON_DOMAIN")
    def test_missing_and_untrusted(self):
        z=fixture();self.assertEqual(v.inspect(z,E)["actual_policy_replay"],"NOT_OBSERVABLE")
        self.assertEqual(v.inspect(z,E,trusted(z,False))["actual_policy_replay"],"NOT_OBSERVABLE")
        z["execution_capture"]=None;self.assertEqual(v.inspect(z,E,trusted(z))["replay_reason"],"ACTUAL_POLICY_NOT_PINNED")
        z=fixture();z["stages"][0]["content"]["rows"][0]["score"]=None;rebuild(z);self.assertEqual(v.inspect(z,E,trusted(z))["replay_reason"],"PARTIAL_PRIOR_SCORE_POOL")
        z=fixture();z["execution_capture"]["policy"]["algorithm"]="UNAVAILABLE_IMPLEMENTATION";z["stages"][5]["content"]["displayed_policy"]=copy.deepcopy(z["execution_capture"]["policy"]);rebuild(z)
        self.assertEqual(v.inspect(z,E,trusted(z))["replay_reason"],"POLICY_ALGORITHM_NOT_IMPLEMENTED")
    def test_execution_metadata_and_external_pin_drift(self):
        z=fixture();t=trusted(z)
        z["stages"][5]["content"]["displayed_policy"]["threshold"]=S("0.39");rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,t)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
        z=fixture();t=trusted(z);z["execution_capture"]["artifact_sha256"]="d"*64
        with self.assertRaises(v.Invalid):v.inspect(z,E,t)
        z=fixture();z["execution_capture"]["policy"]["threshold"]=S("0.399");z["stages"][5]["content"]["displayed_policy"]["threshold"]=S("0.399");rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
    def test_partial_and_original_immutability(self):
        for mut in (lambda z:z["stages"][1]["content"]["rows"][0].update(score=S("1")),
                    lambda z:z["stages"][2]["content"]["rows"].pop(),
                    lambda z:z["stages"][3]["content"]["rows"].append(z["stages"][3]["content"]["rows"][0]),
                    lambda z:z["stages"][0]["content"]["rows"][1].update(p0_validity="TRUNCATION_ARTIFACT"),
                    lambda z:z["stages"][0]["content"]["rows"][0].update(t_ns=.5)):
            z=fixture();mut(z);rebuild(z)
            with self.assertRaises((v.Invalid,E.Invalid)):v.inspect(z,E,trusted(z))
    def test_midpoint_migration_and_ambiguity(self):
        z=fixture(scores=[S("0.4"),S("0.4")],coords=[0,60000000],selected=[])
        rows=z["stages"][4]["content"]["rows"];target=P("new",30000000)
        rows[0].update(status="MIGRATED",target=target);rows[1].update(status="AMBIGUOUS",target=None,alternatives=[target])
        z["stages"][5]["content"]["selected"]=[target];z["stages"][6]["content"]["selected"]=[target];rebuild(z)
        r=v.inspect(z,E,trusted(z));self.assertEqual(r["replay_reason"],"ASSOCIATION_UNRESOLVED")
        self.assertEqual(r["metrics"]["pool_transition"]["before_maximum"],2);self.assertEqual(r["metrics"]["pool_transition"]["after_maximum"],1)
        self.assertEqual(r["metrics"]["pool_transition"]["witness_lost"],1)
        # The ambiguous target is no second committed replacement even with two nearby refs.
        rows[1].update(status="MIGRATED",target=target,alternatives=[]);rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
        rows[1]["target"]=P("other",30000000);rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
    def test_exact_29ms_gap_and_export(self):
        z=fixture(scores=[S("0.4"),S("0.4")],coords=[1000,29000999],selected=[0,1])
        for p in (z["execution_capture"]["policy"],z["stages"][5]["content"]["displayed_policy"]):p.update(gap_us=29000,gap_ns=29000000)
        rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
        z=fixture();z["stages"][6]["content"]["selected"].pop();rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
    def test_no_policy_does_not_permit_unrepresentable_final(self):
        z=fixture(scores=[S("0.4"),S("0.4")],coords=[100,200],selected=[0,1])
        z["execution_capture"]=None;z["stages"][5]["content"]["displayed_policy"]=None;rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
        z=fixture(scores=[S("0.4"),S("0.4")],coords=[100,1100],selected=[0,1])
        z["execution_capture"]=None;z["stages"][5]["content"]["displayed_policy"]=None;rebuild(z)
        r=v.inspect(z,E,trusted(z));self.assertEqual(r["actual_policy_replay"],"NOT_OBSERVABLE");self.assertEqual(r["levels"]["L1"],"PASS")
        # UNKNOWN intent and source abstention are not physical invalidity; no execution claim.
        z["stages"][2]["content"]["rows"][0]["source_certainty"]="SOURCE_ABSTAIN";rebuild(z)
        self.assertEqual(v.inspect(z,E,trusted(z))["actual_policy_replay"],"NOT_OBSERVABLE")
        z["stages"][3]["content"]["rows"][0]["proposal"]="ABSTAIN";rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
    def test_independent_export_clock_and_declared_stronger_floor(self):
        z=fixture(scores=[S("0.4"),S("0.4"),S("0.4")],coords=[100,200,1100],selected=[0,2])
        z["execution_capture"]=None;z["stages"][5]["content"]["displayed_policy"]=None
        z["stages"][6]["content"]["selected"]=[P("r0",100),P("r1",200)];rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
        z=fixture(scores=[S("0.4"),S("0.4")],coords=[100,1100],selected=[0,1]);z["execution_capture"]=None
        z["stages"][5]["content"]["displayed_policy"].update(gap_us=2,gap_ns=2000);rebuild(z)
        with self.assertRaises(v.Invalid):v.inspect(z,E,trusted(z))
    def test_rank_cap_capacity_separate(self):
        p=cfg(mode="UPPER_CAP");p.update(gap_us=40000,gap_ns=40000000)
        z=fixture(scores=[S("0.5"),S("0.9"),S("0.6")],policy=p,coords=[0,30000000,60000000],selected=[1])
        z["evaluation"]["tolerance_ns"]=0;rebuild(z)
        r=v.inspect(z,E,trusted(z));self.assertEqual(r["actual_policy_replay"],"PASS");self.assertEqual(r["metrics"]["selected_matches"],1);self.assertEqual(r["metrics"]["eligible_subset_capacity"],2);self.assertEqual(r["metrics"]["capacity_minus_selected"],1)
    def test_transition_cardinality(self):
        rng=random.Random(320041)
        def brute(a,b,tol):
            best=0
            for k in range(1,min(len(a),len(b))+1):
                if any(all(abs(x-y)<=tol for x,y in zip(aa,bb)) for aa in itertools.combinations(a,k) for bb in itertools.combinations(b,k)):best=k
            return best
        for _ in range(120):
            a,b,c=[sorted(rng.sample(range(20),rng.randint(0,5))) for j in range(3)];tol=rng.randint(0,4)
            p=lambda x:[P(str(i),n*1000000) for i,n in enumerate(x)]
            r=v.transition(E,p(a),p(b),p(c),tol*1000000)
            self.assertEqual((r["before_maximum"],r["after_maximum"]),(brute(a,c,tol),brute(b,c,tol)))
            self.assertEqual(r["witness_gained"]-r["witness_lost"],r["signed_cardinality_delta"])
if __name__=="__main__":unittest.main(verbosity=2)