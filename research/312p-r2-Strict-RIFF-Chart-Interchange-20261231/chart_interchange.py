"""Pure offline 4K/6K chart interchange. No model execution or attribution verification.

This module checks caller-supplied rows, creates an archive in memory and records
their *declared* model metadata. It cannot attest inference, training, or model
identity and must not be used as a security boundary. Python standard library only.
"""
from __future__ import annotations
import hashlib
import io
import json
import math
import re
import struct
import zipfile
from fractions import Fraction

SCHEMA = "keylab.chart-interchange.v1"
SAMPLE_RATE = 24000
MAX_SAMPLES = SAMPLE_RATE * 900
MAX_RECORDS = 1_000_000
_STYLES = frozenset(("free","jack","tech","speed","stream"))
_VALIDITY = frozenset(("VALID","ABSTAIN","TRUNCATION_ARTIFACT","NON_ONSET"))
_SOURCE = frozenset(("KNOWN","UNKNOWN"))
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*")
_HEX = re.compile(r"[a-f0-9]{64}")

class ContractError(ValueError):
    """Stable symbolic failure code."""

def _need(condition, code):
    if not condition:
        raise ContractError(code)

def _int(v, lo, hi, code):
    _need(type(v) is int and lo <= v <= hi, code)
    return v

def _token(v, limit, code):
    _need(type(v) is str and len(v) <= limit and _TOKEN.fullmatch(v) is not None, code)
    return v

def _label(v, limit, code):
    _need(type(v) is str and 0 < len(v) <= limit and v.isprintable(), code)
    return v

def _shape(v, required, code):
    _need(type(v) is dict and all(type(k) is str for k in v) and set(v) == set(required), code)

def _list(v, code, *, limit=MAX_RECORDS):
    _need(type(v) is list and len(v) <= limit, code)

def _digest(v):
    _need(type(v) is str and len(v)==64 and _HEX.fullmatch(v) is not None, "DECLARED_DIGEST")
    return v

def _sha(b):
    return hashlib.sha256(b).hexdigest()

def _json(v):
    return (json.dumps(v,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":"))+"\n").encode("utf8")

def _wav_frames(raw):
    """Strict, deliberately narrow RIFF/WAVE subset.

    Exactly RIFF/WAVE, one canonical PCM fmt chunk of length 16 followed by one
    even data chunk. Reject every ancillary, duplicate or trailing chunk. No
    permissive WAV decoder, unbounded scan, or alternate header interpretation.
    """
    _need(type(raw) is bytes and 44<=len(raw)<=2*MAX_SAMPLES+44,"WAV_SIZE")
    _need(raw[:4]==b"RIFF" and raw[8:12]==b"WAVE","WAV_RIFF")
    _need(struct.unpack_from("<I",raw,4)[0]==len(raw)-8,"WAV_RIFF_LENGTH")
    # All permissible payload boundaries are even; the accepted layout has
    # exactly two chunks. Reject rather than ignore anything beyond them.
    pos=12
    for expected in (b"fmt ",b"data"):
        _need(pos+8<=len(raw),"WAV_CHUNK_HEADER")
        ident,size=struct.unpack_from("<4sI",raw,pos)
        _need(ident==expected,"WAV_CHUNK_ORDER_OR_UNSUPPORTED")
        first=pos+8;end=first+size
        _need(end<=len(raw),"WAV_TRUNCATED")
        if expected==b"fmt ":
            _need(size==16,"WAV_FMT_SIZE")
            audio_format,channels,hz,byte_rate,align,bits=struct.unpack_from("<HHIIHH",raw,first)
            _need((audio_format,channels,hz,byte_rate,align,bits)==
                  (1,1,SAMPLE_RATE,2*SAMPLE_RATE,2,16),"WAV_FORMAT")
        else:
            _need(size%2==0,"WAV_ODD_PCM_DATA")
            n=_int(size//2,1,MAX_SAMPLES,"WAV_DURATION")
        # Only fmt=16 and even data sizes are accepted, so no padding byte
        # can be present. No ancillary or extra chunk is ever skipped.
        pos=end
    _need(pos==len(raw),"WAV_EXTRA_CHUNK_OR_TRAILING_BYTES")
    return n

def _request(request):
    """Validate the complete object, returning fresh primitive data (no trust in builders)."""
    _shape(request,("keys","difficulty","style","max_rows"),"REQUEST_SCHEMA")
    keys=request["keys"]
    _need(type(keys) is int and keys in (4,6),"KEY_COUNT")
    difficulty=_label(request["difficulty"],64,"DIFFICULTY_LABEL")
    style=request["style"]
    _need(type(style) is str and style in _STYLES,"STYLE")
    cap=request["max_rows"]
    if cap is not None:
        _int(cap,0,MAX_RECORDS,"ROW_BUDGET")
    # Labels are input requests only, not a certified rating or executed conditioning.
    return {"keys":keys,"difficulty":difficulty,"style":style,"max_rows":cap}

def _declaration(value):
    """A closed schema. No caller can provide an attestation flag, authority or verification status."""
    if value is None:
        return None
    _shape(value,("algorithm","configuration_sha256","weights_sha256","seed"),"DECLARATION_SCHEMA")
    algorithm=_token(value["algorithm"],64,"ALGORITHM_ID")
    config=_digest(value["configuration_sha256"])
    weights=value["weights_sha256"]
    _shape(weights,tuple(weights) if type(weights) is dict else (),"DECLARED_WEIGHTS")
    _need(len(weights)<=64,"DECLARED_WEIGHTS")
    pins={_token(k,64,"COMPONENT_ID"):_digest(v) for k,v in weights.items()}
    seed=value["seed"]
    if seed is not None:
        _int(seed,0,2**64-1,"DECLARED_SEED")
    return {"algorithm":algorithm,"configuration_sha256":config,"weights_sha256":pins,"seed":seed}

def _us(sample):
    # The immutable sample index is authoritative. This microsecond view is rounded once.
    return (sample*1_000_000 + SAMPLE_RATE//2)//SAMPLE_RATE

def _beat(sample):
    # A lossless encoding clock, not estimated tempo: 120 BPM -> half second per beat.
    t=Fraction(sample,SAMPLE_RATE//2)
    i,r=divmod(t.numerator,t.denominator)
    return [i,r,t.denominator]

def _sample(beat):
    return (Fraction(beat[0])+Fraction(beat[1],beat[2]))*(SAMPLE_RATE//2)

def _records(pool, rows, nframes, req):
    _list(pool,"POOL_SCHEMA");_list(rows,"ROWS_SCHEMA")
    previous=(-1,"")
    ids={}
    normalized_pool=[]
    for raw in pool:
        _shape(raw,("candidate_id","sample","t_us","score","event_validity","source_certainty"),"CANDIDATE_SCHEMA")
        cid=_token(raw["candidate_id"],160,"CANDIDATE_ID")
        sample=_int(raw["sample"],0,nframes-1,"CANDIDATE_BOUNDS")
        _need(cid not in ids,"DUPLICATE_ID")
        _need((sample,cid)>previous,"POOL_ORDER")
        tus=_int(raw["t_us"],0,_us(nframes),"TIMESTAMP")
        _need(tus==_us(sample),"TIMESTAMP")
        score=raw["score"]
        _need(type(score) in (int,float) and 0<=score<=1 and math.isfinite(score),"SCORE")
        event=raw["event_validity"];source=raw["source_certainty"]
        _need(type(event) is str and event in _VALIDITY,"EVENT_VALIDITY")
        _need(type(source) is str and source in _SOURCE,"SOURCE_CERTAINTY")
        c={"candidate_id":cid,"sample":sample,"t_us":tus,"score":score,
           "event_validity":event,"source_certainty":source}
        ids[cid]=c;normalized_pool.append(c);previous=(sample,cid)
    cap=req["max_rows"]
    _need(cap is None or len(rows)<=cap,"ROW_BUDGET_EXCEEDED")
    normalized_rows=[];previous_sample=-1;used=set()
    end=[-1]*req["keys"]
    for raw in rows:
        _shape(raw,("candidate_id","sample","t_us","notes"),"ROW_SCHEMA")
        cid=_token(raw["candidate_id"],160,"CANDIDATE_ID")
        _need(cid in ids and cid not in used,"UNKNOWN_OR_REUSED_ID")
        c=ids[cid]
        _need(c["event_validity"]=="VALID","INELIGIBLE_EVENT")
        sample=_int(raw["sample"],0,nframes-1,"ROW_BOUNDS")
        tus=_int(raw["t_us"],0,_us(nframes),"TIMESTAMP")
        _need((sample,tus)==(c["sample"],c["t_us"]),"MOVED_CANDIDATE")
        _need(sample>previous_sample,"ROW_ORDER")
        _list(raw["notes"],"NOTES_SCHEMA",limit=req["keys"])
        _need(raw["notes"],"EMPTY_ROW")
        notes=[];previous_lane=-1
        for raw_note in raw["notes"]:
            _shape(raw_note,("lane","end_sample"),"NOTE_SCHEMA")
            lane=_int(raw_note["lane"],0,req["keys"]-1,"LANE")
            _need(lane>previous_lane,"LANE_ORDER")
            _need(sample>end[lane],"HOLD_OVERLAP_OR_ZERO_RELEASE_GAP")
            release=raw_note["end_sample"]
            if release is not None:
                _int(release,sample+1,nframes,"HOLD_END")
            end[lane]=sample if release is None else release
            previous_lane=lane;notes.append({"lane":lane,"end_sample":release})
        used.add(cid);previous_sample=sample
        normalized_rows.append({"candidate_id":cid,"sample":sample,"t_us":tus,"notes":notes})
    return normalized_pool,normalized_rows

def _checked(raw, request, pool, rows, declared_model, title):
    req=_request(request)
    declaration=_declaration(declared_model)
    title=_label(title,160,"TITLE")
    n=_wav_frames(raw)
    p,r=_records(pool,rows,n,req)
    return req,declaration,title,n,p,r

def make_request(keys, difficulty="unspecified", style="free", max_rows=None):
    """Builder convenience; all downstream entrypoints still revalidate the mutable result."""
    return _request({"keys":keys,"difficulty":difficulty,"style":style,"max_rows":max_rows})

def make_candidate(candidate_id, sample, score, *, event_validity="VALID", source_certainty="UNKNOWN"):
    """Builder convenience; validates independently of the final audio length."""
    _int(sample,0,MAX_SAMPLES-1,"CANDIDATE_BOUNDS")
    c={"candidate_id":candidate_id,"sample":sample,"t_us":_us(sample),"score":score,
       "event_validity":event_validity,"source_certainty":source_certainty}
    p,_=_records([c],[],MAX_SAMPLES,{"keys":4,"max_rows":None})
    return p[0]

def validate(raw, request, pool, rows, *, declared_model=None, title="Offline chart"):
    """Return normalized copies of validated primitive data. No execution evidence is created."""
    req,d,t,n,p,r=_checked(raw,request,pool,rows,declared_model,title)
    return {"request":req,"declared_model_unverified":d,"title":t,
            "duration_samples":n,"pool":p,"rows":r}

def export(raw, request, pool, rows, *, declared_model=None, title="Offline chart"):
    """Return deterministic in-memory chart.mcz, events.json and manifest.json bytes.
    
    All inputs are untrusted declarations, including an algorithm name/digest/seed.
    Every call repeats full validation. No model or filesystem access occurs.
    """
    req,decl,title,n,pp,rr=_checked(raw,request,pool,rows,declared_model,title)
    notes=[]
    for r in rr:
        for h in r["notes"]:
            v={"beat":_beat(r["sample"]),"column":h["lane"]}
            if h["end_sample"] is not None:
                v["endbeat"]=_beat(h["end_sample"])
            notes.append(v)
    expected=[(r["sample"],h["lane"],h["end_sample"]) for r in rr for h in r["notes"]]
    doc={"meta":{"$ver":0,"mode":0,"creator":"KeyLab interchange","version":f"{req['keys']}K chart",
                 "background":"","preview":0,"id":0,"song":{"title":title,"artist":"","id":0},
                 "mode_ext":{"column":req["keys"],"bar_begin":0}},
         "time":[{"beat":[0,0,1],"bpm":120}],
         "note":notes+[{"beat":[0,0,1],"type":1,"sound":"audio.wav","vol":100,"offset":0}],
         "extra":{}}
    f=io.BytesIO()
    with zipfile.ZipFile(f,"w") as z:
        for name,data in (("chart.mc",_json(doc)),("audio.wav",raw)):
            i=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            i.create_system=0;i.external_attr=32;i.compress_type=zipfile.ZIP_STORED
            z.writestr(i,data)
    mcz=f.getvalue()
    # Internal structural check only (not a Malody client import).
    with zipfile.ZipFile(io.BytesIO(mcz)) as z:
        _need(z.namelist()==["chart.mc","audio.wav"] and z.testzip() is None and
              z.read("audio.wav")==raw,"ZIP_ROUNDTRIP")
        chart=json.loads(z.read("chart.mc"))
        returned=[(_sample(v["beat"]),v["column"],_sample(v["endbeat"]) if "endbeat" in v else None)
                  for v in chart["note"][:-1]]
        _need(returned==expected,"NOTE_ROUNDTRIP")
    ledger=_json({"schema":SCHEMA,"pool":pp,"rows":rr})
    manifest={"schema":SCHEMA,"request":req,"sample_rate_hz":SAMPLE_RATE,
              "duration_samples":n,"clock_authority":"PCM sample index",
              "serialization_bpm_not_estimated_tempo":120,
              "audio_sha256":_sha(raw),"events_sha256":_sha(ledger),"mcz_sha256":_sha(mcz),
              "rows":len(rr),"heads":len(notes),"long_notes":sum("endbeat" in h for h in notes),
              "candidate_count":len(pp),"declared_model_unverified":decl,
              "evidence":{"kind":"CALLER_SUPPLIED_ROWS_STRUCTURAL_EXPORT",
                          "model_executed_by_exporter":False,"model_identity_verified":False,
                          "provenance_attested":False,"difficulty_certified":False,
                          "style_conditioning_verified":False,"game_client_import_tested":False,
                          "musicality_validated":False,"security_boundary":False}}
    return {"chart.mcz":mcz,"events.json":ledger,"manifest.json":_json(manifest)}
