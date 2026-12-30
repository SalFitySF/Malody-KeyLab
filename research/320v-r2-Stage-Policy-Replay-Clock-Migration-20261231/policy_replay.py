"""Generic staged policy replay & migration audit, complementary to 316v-r2.
No audio, model, network, signatures, production implementation or source claims.
Caller must establish external pins and actual policy semantics independently.
"""
from __future__ import annotations
from pathlib import Path
from fractions import Fraction
from bisect import bisect_left
import importlib.util,hashlib,json,math,re,struct,sys,argparse

BASE_SHA="afa6976878961b02f1ab83e0935e9d8b011a5a29451e5a37ac06213e959c469e"
NAMES=("P0_EXPORTED","NATIVE_VALIDITY","PHYSICAL_EVIDENCE","INTENT_PROPOSAL","EVENT_ASSOCIATION","FINAL_SELECTION","CHART_EXPORT")
SCHEMA="keylab-stage-policy-replay-v1"
MAX_ROWS=8000
PROPOSALS={"KEEP","OPTIONAL","ABSTAIN","UNKNOWN"}
HARD={"TRUNCATION_ARTIFACT","ABSTAIN"}
SCORES={"DECIMAL_EXACT","IEEE754_BINARY32","IEEE754_BINARY64"}
ALGORITHMS={"EXACT_THRESHOLD_CHRONOLOGICAL_V1","EXACT_THRESHOLD_SCORE_RANK_CAP_V1"}
class Invalid(ValueError):pass
def need(ok,code):
    if not ok:raise Invalid(code)
def load_base(path):
    path=Path(path).resolve(strict=True)
    with path.open("rb") as f:b=f.read(1024*1024+1)
    need(len(b)<=1024*1024 and hashlib.sha256(b).hexdigest()==BASE_SHA,"BASE_VALIDATOR_PIN")
    s=importlib.util.spec_from_file_location("pinned_evidence_validator",path)
    m=importlib.util.module_from_spec(s);sys.modules[s.name]=m
    exec(compile(b,str(path),"exec",dont_inherit=True),m.__dict__);return m
def integer(x,a,b):return type(x) is int and a<=x<=b
def fields(o,f,code):need(type(o) is dict and set(o)==set(f),code)
def arr(o):need(type(o) is list and len(o)<=MAX_ROWS,"ROW_LIMIT");return o
def score(x):
    fields(x,("encoding","value"),"SCORE_FIELDS")
    k,v=x["encoding"],x["value"]
    need(k in SCORES and type(v) is str,"SCORE_REPRESENTATION")
    if k=="DECIMAL_EXACT":
        need(re.fullmatch(r"(?:0|1)(?:\.[0-9]{1,20})?",v) is not None,"DECIMAL_SCORE")
        f=Fraction(v)
    else:
        n=8 if k=="IEEE754_BINARY32" else 16
        need(re.fullmatch(r"[0-9a-f]{"+str(n)+r"}",v) is not None,"IEEE_SCORE")
        f0=struct.unpack(">f" if n==8 else ">d",bytes.fromhex(v))[0]
        need(math.isfinite(f0),"NONFINITE_SCORE");f=Fraction(f0)
    need(0<=f<=1,"SCORE_RANGE")
    return k,f
def stage_hash(E,name,previous,content):
    return E.digest(dict(name=name,previous_sha256=previous,content=content))
def p0_hash(E,clock,producer,rows):
    return E.digest(dict(clock=clock,producer=producer,rows=sorted(rows,key=lambda r:r["id"])))
def checked_policy(p):
    # Unknown algorithm may be captured but cannot be replayed.
    fields(p,("algorithm","score_encoding","threshold","comparison","mode","cap","gap_us","gap_ns","p0_validities","native_validities","proposal_states"),"POLICY_FIELDS")
    need(type(p["algorithm"]) is str and 0<len(p["algorithm"])<=128,"ALGORITHM")
    k,v=score(p["threshold"]);need(k==p["score_encoding"],"THRESHOLD_ENCODING")
    need(p["comparison"] in (">=",">"),"COMPARATOR")
    need(p["mode"] in ("NATURAL","UPPER_CAP"),"POLICY_MODE")
    need((p["mode"]=="NATURAL" and p["cap"] is None) or (p["mode"]=="UPPER_CAP" and integer(p["cap"],0,MAX_ROWS)),"CAP")
    need(integer(p["gap_us"],1,86400000000) and integer(p["gap_ns"],1,86400000000000),"GAP")
    need(p["algorithm"] not in ALGORITHMS or ((p["algorithm"]=="EXACT_THRESHOLD_CHRONOLOGICAL_V1")== (p["mode"]=="NATURAL")),"ALGORITHM_MODE")
    if p["algorithm"]=="EXACT_THRESHOLD_SCORE_RANK_CAP_V1":need(p["mode"]=="UPPER_CAP","CAP_MODE")
    for key,valid in (("p0_validities",{"VALID_ONSET","UNCERTAIN_EVENT","LOW_CONFIDENCE_CANDIDATE"}),("native_validities",{"VALID_ONSET","UNCERTAIN_EVENT","LOW_CONFIDENCE_CANDIDATE"}),("proposal_states",PROPOSALS-{"ABSTAIN"})):
        v=p[key]
        need(type(v) is list and all(type(x) is str and x in valid for x in v) and len(v)==len(set(v)),"ELIGIBILITY")
    return p
def point(E,r,c):return E.point(r,c,("id","t_us","t_ns"),"POINT_FIELDS")
def order(rows):return sorted(rows,key=lambda r:(r["t_ns"],r["id"]))
def select_replay(E,rows,p):
    need(p["algorithm"] in ALGORITHMS,"UNVERIFIED_ALGORITHM")
    _,threshold=score(p["threshold"])
    allowed=[]
    for r in rows:
        k,v=score(r["score"]);need(k==p["score_encoding"],"SCORE_DOMAIN")
        if r["p0_validity"] not in p["p0_validities"] or r["native_validity"] not in p["native_validities"] or r["proposal"] not in p["proposal_states"]:continue
        if v>threshold or p["comparison"]==">=" and v==threshold:allowed.append((r,v))
    # Explicit deterministic generic algorithms only, not inferred producer code.
    candidates=order([r for r,_ in allowed])
    ranked=sorted(allowed,key=lambda z:(-z[1],z[0]["t_ns"],z[0]["id"])) if p["mode"]=="UPPER_CAP" else [(r,0) for r in candidates]
    chosen=[];tn=[]
    for r,_ in ranked:
        if p["cap"] is not None and len(chosen)>=p["cap"]:break
        i=bisect_left(tn,r["t_ns"])
        if i and not E.dual_gap(chosen[i-1],r,p["gap_us"],p["gap_ns"]):continue
        if i<len(chosen) and not E.dual_gap(r,chosen[i],p["gap_us"],p["gap_ns"]):continue
        tn.insert(i,r["t_ns"]);chosen.insert(i,r)
    return candidates,chosen
def witness(pool,refs,tol):
    a,b=order(pool),order(refs);i=j=0;matched=set()
    while i<len(a) and j<len(b):
        d=a[i]["t_ns"]-b[j]["t_ns"]
        if abs(d)<=tol:matched.add(b[j]["id"]);i+=1;j+=1
        elif d<0:i+=1
        else:j+=1
    return matched
def transition(E,a,b,refs,tol):
    x,y=witness(a,refs,tol),witness(b,refs,tol)
    m,n=E.match_count(order(a),order(refs),tol),E.match_count(order(b),order(refs),tol)
    need((len(x),len(y))==(m,n),"MATCH_WITNESS")
    return dict(before_maximum=m,after_maximum=n,signed_cardinality_delta=n-m,
                witness_gained=len(y-x),witness_lost=len(x-y),assignment_witness_not_unique=True)

def inspect(req,E,trust=None):
    fields(req,("schema","clock","producer","stages","execution_capture","evaluation"),"REQUEST")
    need(req["schema"]==SCHEMA,"SCHEMA")
    c=E.clock_checked(req["clock"]);producer=E.producer_checked(req["producer"])
    stages=req["stages"];need(type(stages) is list and len(stages)==len(NAMES),"STAGES")
    prev=None;content={}
    for s,name in zip(stages,NAMES):
        fields(s,("name","previous_sha256","content","sha256"),"STAGE_FIELDS")
        need(s["name"]==name and s["previous_sha256"]==prev,"STAGE_ORDER")
        need(s["sha256"]==stage_hash(E,name,prev,s["content"]),"STAGE_DIGEST")
        prev=s["sha256"];content[name]=s["content"]
    def exact_rows(name,rowfields):
        z=content[name];fields(z,("rows",),"STAGE_CONTENT")
        out={}
        for r in arr(z["rows"]):
            fields(r,rowfields,"ROW_FIELDS");i=r["id"]
            need(type(i) is str and i not in out,"DUPLICATE_STAGE_ID");out[i]=dict(r)
        return out
    root=exact_rows("P0_EXPORTED",("id","t_ns","t_us","score","p0_validity"))
    for i,r in root.items():
        point(E,{k:r[k] for k in ("id","t_ns","t_us")},c)
        need(type(r["p0_validity"]) is str and r["p0_validity"] in E.VALIDITY,"ORIGINAL_VALIDITY")
        if r["score"] is not None:score(r["score"])
    pool_sha=p0_hash(E,c,producer,list(root.values()))
    native=exact_rows("NATIVE_VALIDITY",("id","native_validity"))
    physical=exact_rows("PHYSICAL_EVIDENCE",("id","physical_state","source_role","source_certainty"))
    intent=exact_rows("INTENT_PROPOSAL",("id","proposal"))
    need(set(native)==set(physical)==set(intent)==set(root),"COMPLETE_STAGE_IDS")
    for i in root:
        need(native[i]["native_validity"] in E.VALIDITY,"NATIVE_VALIDITY_ENUM")
        z=physical[i];need(z["physical_state"] in ("SUPPORTED","REJECTED","UNKNOWN","ABSTAIN") and z["source_role"] in E.ROLES and z["source_certainty"] in E.CERTAINTY,"INDEPENDENT_PHYSICAL_FIELDS")
        need(intent[i]["proposal"] in PROPOSALS,"PROPOSAL")
    assoc=content["EVENT_ASSOCIATION"];fields(assoc,("rows",),"ASSOCIATION")
    origins=set();new={};amb=unmatched=0;migrated=set()
    for r in arr(assoc["rows"]):
        fields(r,("original_id","original_t_ns","status","target","alternatives"),"ASSOCIATION_ROW")
        i=r["original_id"];need(type(i) is str and i in root and i not in origins,"ORIGINAL_ID");origins.add(i)
        need(type(r["original_t_ns"]) is int and r["original_t_ns"]==root[i]["t_ns"],"ORIGINAL_CLOCK")
        kind=r["status"];alt=arr(r["alternatives"])
        if kind in ("AMBIGUOUS","UNMATCHED"):
            need(r["target"] is None and bool(alt)==(kind=="AMBIGUOUS"),"UNRESOLVED_TARGET")
            alt=[point(E,v,c) for v in alt];need(len({v["id"] for v in alt})==len(alt),"DUPLICATE_ALTERNATIVE")
            amb+=kind=="AMBIGUOUS";unmatched+=kind=="UNMATCHED";continue
        need(kind in ("EXACT","MIGRATED") and not alt,"ASSOCIATION_STATUS")
        z=point(E,r["target"],c);j=z["id"]
        need(j not in new and (j==i or j not in root),"DUPLICATE_OR_REUSED_TARGET")
        same=z["id"]==i and z["t_ns"]==root[i]["t_ns"]
        need(same==(kind=="EXACT"),"MIGRATION_DECLARATION")
        if kind=="MIGRATED":migrated.add(j)
        new[j]={**z,"original_id":i,"score":root[i]["score"],"p0_validity":root[i]["p0_validity"],"native_validity":native[i]["native_validity"],"proposal":intent[i]["proposal"]}
    need(origins==set(root),"COMPLETE_ASSOCIATION_LEDGER")
    ns={}
    for j,r in new.items():ns.setdefault(r["t_ns"],[]).append(j)
    need(all(len(a)==1 or not migrated.intersection(a) for a in ns.values()),"REPLACEMENT_CLOCK_COLLISION")
    final=content["FINAL_SELECTION"];fields(final,("selected","displayed_policy"),"FINAL_FIELDS")
    export=content["CHART_EXPORT"];fields(export,("selected",),"EXPORT_FIELDS")
    def checked_selection(rows):
        q=arr(rows);seen=set();out=[]
        for s in q:
            z=point(E,s,c);j=z["id"]
            need(j in new and j not in seen,"SELECTED_ID");r=new[j];seen.add(j)
            need((z["t_ns"],z["t_us"])==(r["t_ns"],r["t_us"]),"SELECTED_CLOCK_DRIFT")
            need(r["p0_validity"] not in HARD and r["native_validity"] not in HARD,"SELECTED_HARD_INVALID")
            need(r["proposal"]!="ABSTAIN","SELECTED_INTENT_ABSTENTION")
            out.append(z)
        out=order(out)
        need(all(E.dual_gap(a,b,1,1) for a,b in zip(out,out[1:])),"UNCONDITIONAL_DUAL_CLOCK_COLLISION")
        return out
    selected=checked_selection(final["selected"]);exported=checked_selection(export["selected"])
    need(selected==exported,"CHART_EXPORT_DRIFT")
    displayed=checked_policy(final["displayed_policy"]) if final["displayed_policy"] is not None else None
    executed=req["execution_capture"];cfg=None
    if executed is not None:
        fields(executed,("artifact_sha256","policy"),"EXECUTION_FIELDS")
        need(E.hash64(executed["artifact_sha256"]),"EXECUTION_ARTIFACT")
        cfg=checked_policy(executed["policy"])
        need(displayed is None or E.canonical_bytes(displayed)==E.canonical_bytes(cfg),"DISPLAY_EXECUTION_CONFLICT")
    claim=cfg if cfg is not None else displayed
    if claim:
        need(claim["cap"] is None or len(selected)<=claim["cap"],"DECLARED_CAP")
        need(all(E.dual_gap(a,b,claim["gap_us"],claim["gap_ns"]) for a,b in zip(selected,selected[1:])),"DECLARED_DUAL_GAP")
        for z in selected:
            r=new[z["id"]]
            need(r["p0_validity"] in claim["p0_validities"] and r["native_validity"] in claim["native_validities"] and r["proposal"] in claim["proposal_states"],"DECLARED_ELIGIBILITY")
    evaluation=req["evaluation"];refs=None
    if evaluation is not None:
        fields(evaluation,("references","tolerance_ns","reference_basis"),"EVAL_FIELDS")
        need(evaluation["reference_basis"] in ("physical_synthetic","anonymous_author","anonymous_review") and integer(evaluation["tolerance_ns"],0,1000000000),"EVAL_BASIS")
        refs=[point(E,r,c) for r in arr(evaluation["references"])]
        need(len({r["id"] for r in refs})==len(refs) and len({r["t_ns"] for r in refs})==len(refs),"DUPLICATE_REF")
    supplied={"producer_sha256":E.digest(producer),"original_pool_sha256":pool_sha,"stage_chain_sha256":prev,
              "execution_capture_sha256":E.digest(executed) if executed is not None else None,"policy_sha256":E.digest(cfg) if cfg is not None else None,
              "evaluation_sha256":E.digest(evaluation) if evaluation is not None else None}
    if trust is None:trusted={}
    else:
        fields(trust,tuple(supplied)+("policy_semantics_independently_verified",),"TRUST_FIELDS")
        need(type(trust["policy_semantics_independently_verified"]) is bool,"SEMANTICS_FLAG")
        for k,v in supplied.items():
            q=trust[k];need(q is None or E.hash64(q),"TRUST_PIN_FORMAT");need(q is None or q==v,"EXTERNAL_PIN_MISMATCH")
        trusted=trust
    pinned=all(trusted.get(k) is not None for k in ("producer_sha256","original_pool_sha256","stage_chain_sha256"))
    ex_pinned=pinned and all(trusted.get(k) is not None for k in ("execution_capture_sha256","policy_sha256")) and trusted.get("policy_semantics_independently_verified") is True
    replay="NOT_OBSERVABLE";reason="ACTUAL_POLICY_NOT_PINNED";eligible=None
    if ex_pinned:
        if cfg["algorithm"] not in ALGORITHMS:reason="POLICY_ALGORITHM_NOT_IMPLEMENTED"
        elif any(r["score"] is None for r in root.values()):reason="PARTIAL_PRIOR_SCORE_POOL"
        elif any(score(r["score"])[0]!=cfg["score_encoding"] for r in root.values()):reason="UNREPRESENTED_COMPARISON_DOMAIN"
        elif amb or unmatched:reason="ASSOCIATION_UNRESOLVED"
        else:
            eligible,replayed=select_replay(E,list(new.values()),cfg)
            need([r["id"] for r in replayed]==[r["id"] for r in selected],"EXECUTED_POLICY_REPLAY_MISMATCH")
            replay="PASS";reason=None
    report=dict(schema="keylab-stage-policy-replay-report-v1",levels={"L1":"PASS","L2":"PASS" if pinned else "UNVERIFIED_PRODUCER","L3":"NOT_OBSERVABLE"},
        actual_policy_replay=replay,replay_reason=reason,scope="supplied stage captures; not identity/signature/production attestation",
        original_count=len(root),associated_count=len(new),migrated_count=len(migrated),ambiguous_count=amb,unmatched_count=unmatched,selected_count=len(selected),
        original_pool_sha256=pool_sha,stage_chain_sha256=prev,source_evidence_does_not_overwrite_original_validity=True,
        metrics=None,actual_production_semantics_not_inferred=True)
    if refs is not None:
        tol=evaluation["tolerance_ns"]
        z=dict(pool_transition=transition(E,list(root.values()),list(new.values()),refs,tol),
               selected_same_origin_clock_transition=transition(E,[root[new[s["id"]]["original_id"]] for s in selected],selected,refs,tol),
               selected_matches=E.match_count(selected,order(refs),tol),
               eligible_subset_capacity=None,capacity_minus_selected=None)
        if eligible is not None:
            K=E.match_count(eligible,order(refs),tol,cap=cfg["cap"],gap_us=cfg["gap_us"],gap_ns=cfg["gap_ns"],enforce_gap=True)
            need(K>=z["selected_matches"],"CAPACITY_INVARIANT")
            z["eligible_subset_capacity"]=K;z["capacity_minus_selected"]=K-z["selected_matches"]
        report["metrics"]=z
        report["metrics_trust"]="PINNED_SUPPLIED_EVIDENCE" if pinned and trusted.get("evaluation_sha256") else "DIAGNOSTIC_ONLY"
        if replay=="PASS" and pinned and trusted.get("evaluation_sha256") and refs:report["levels"]["L3"]="PASS"
    return report
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--base-validator",type=Path,required=True);p.add_argument("--trusted",type=Path);a=p.parse_args()
    try:
        E=load_base(a.base_validator);r=E.read_json(sys.stdin.buffer.read(E.MAX_BYTES+1));t=None
        if a.trusted is not None:
            with a.trusted.open("rb") as f:t=E.read_json(f.read(E.MAX_BYTES+1))
        print(json.dumps(inspect(r,E,t),allow_nan=False,sort_keys=True))
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError,OSError) as ex:
        print('{"status":"FAIL","reason":"INVALID_OR_CONFLICTING_CONTRACT"}')
        raise SystemExit(2)
if __name__=="__main__":main()