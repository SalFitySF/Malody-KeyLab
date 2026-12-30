"""Synthetic PCM and structural contract tests; no model or user media."""
import copy
import hashlib
import io
import json
import math
import struct
import unittest
import wave
import zipfile
from fractions import Fraction
import chart_interchange as c

def wav():
    b=io.BytesIO()
    samples=bytearray(24000*2*4)
    # Non-musical isolated transients, known sample positions.
    for i in (1,13223,47892,71999):
        samples[2*i:2*i+2]=(12000).to_bytes(2,"little",signed=True)
    with wave.open(b,"wb") as f:
        f.setparams((1,2,24000,0,"NONE","not compressed"))
        f.writeframes(samples)
    return b.getvalue()

class Charts(unittest.TestCase):
    def setUp(self):
        self.raw=wav()
        self.req=c.make_request(6,"hypothetical-4","tech")
        self.pool=[c.make_candidate("x"+str(i),n,.8,source_certainty="UNKNOWN")
                   for i,n in enumerate((1,13223,47892,71999))]
        self.pool.append(c.make_candidate("rejected",89000,.95,event_validity="TRUNCATION_ARTIFACT",
                                          source_certainty="KNOWN"))
        self.rows=[{**{k:p[k] for k in ("candidate_id","sample","t_us")},
                    "notes":[{"lane":0 if i<2 else i,"end_sample":11999 if i==0 else None}]}
                   for i,p in enumerate(self.pool[:-1])]
        self.declared={"algorithm":"caller-A","configuration_sha256":"1"*64,
                       "weights_sha256":{"weights":"2"*64},"seed":5}
    def e(self, **kw):
        return c.export(self.raw,self.req,self.pool,self.rows,**kw)
    def v(self, **kw):
        return c.validate(self.raw,self.req,self.pool,self.rows,**kw)
    def reject(self,code,fn=None):
        if fn is None:
            for f in (self.v,self.e):
                with self.assertRaisesRegex(c.ContractError,"^"+code+"$"):
                    f()
        else:
            with self.assertRaisesRegex(c.ContractError,"^"+code+"$"):
                fn()
    def test_roundtrip_4k_and_6k_and_long_notes(self):
        for keys in (4,6):
            self.req["keys"]=keys
            self.rows[-1]["notes"][0]["lane"]=keys-1
            p=self.e(title="Synthetic fixture");m=json.loads(p["manifest.json"])
            with zipfile.ZipFile(io.BytesIO(p["chart.mcz"])) as z:
                self.assertEqual(z.testzip(), None)
                self.assertEqual(z.namelist(),["chart.mc","audio.wav"])
                self.assertEqual(z.read("audio.wav"),self.raw)
                d=json.loads(z.read("chart.mc"))
            self.assertEqual(d["meta"]["mode_ext"]["column"],keys)
            self.assertEqual(d["time"],[{"beat":[0,0,1],"bpm":120}])
            def sample(v):
                return (Fraction(v[0])+Fraction(v[1],v[2]))*12000
            self.assertEqual([sample(x["beat"])for x in d["note"][:-1]], [1,13223,47892,71999])
            self.assertEqual(sample(d["note"][0]["endbeat"]),11999)
            self.assertEqual(m["long_notes"],1)
            self.assertEqual(d["note"][-1]["sound"],"audio.wav")
            self.assertEqual(d["note"][-1]["offset"],0)
    def test_repeat_all_bytes_and_content_hashes(self):
        a=self.e(declared_model=self.declared);b=self.e(declared_model=self.declared)
        self.assertEqual(a,b)
        m=json.loads(a["manifest.json"])
        for name,key in (("chart.mcz","mcz_sha256"),("events.json","events_sha256")):
            self.assertEqual(hashlib.sha256(a[name]).hexdigest(),m[key])
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(),m["audio_sha256"])
    def test_mutated_8k_or_boolean_never_accepted(self):
        for value in (8,True,4.0,0,"6",None):
            self.req["keys"]=value
            self.reject("KEY_COUNT")
    def test_invalid_request_shape_and_labels_at_both_entrypoints(self):
        self.req["difficulty_certified"]=True;self.reject("REQUEST_SCHEMA");del self.req["difficulty_certified"]
        self.req["style"]=[];self.reject("STYLE");self.req["style"]="free"
        self.req["difficulty"]="";self.reject("DIFFICULTY_LABEL")
    def test_budget_upper_bound_and_safe_validation(self):
        for cap in (-1,True,4.0):self.req["max_rows"]=cap;self.reject("ROW_BUDGET")
        self.req["max_rows"]=3;self.reject("ROW_BUDGET_EXCEEDED")
        self.req["max_rows"]=9;self.assertEqual(json.loads(self.e()["manifest.json"])["rows"],4)
        self.req["max_rows"]=0;self.rows=[];self.assertEqual(json.loads(self.e()["manifest.json"])["rows"],0)
    def test_forged_model_verification_rejected(self):
        for tag in ("source_verified","model_executed_by_exporter","provenance_attested","adapter_verified"):
            d=dict(self.declared,**{tag:True})
            for fn in (self.e,self.v):
                self.reject("DECLARATION_SCHEMA",lambda:fn(declared_model=d))
    def test_perfectly_formed_but_false_declaration_still_unverified(self):
        forged=dict(self.declared,algorithm="actually-not-executed")
        m=json.loads(self.e(declared_model=forged)["manifest.json"])
        self.assertEqual(m["declared_model_unverified"],forged)
        self.assertEqual(m["evidence"]["kind"],"CALLER_SUPPLIED_ROWS_STRUCTURAL_EXPORT")
        for k,v in m["evidence"].items():
            if k!="kind":self.assertIs(v,False)
        self.assertIsNone(json.loads(self.e()["manifest.json"])["declared_model_unverified"])
    def test_malformed_declaration_components(self):
        for patch,code in (({"configuration_sha256":False},"DECLARED_DIGEST"),
                           ({"algorithm":"C:/private/source"},"ALGORITHM_ID"),
                           ({"weights_sha256":[]},"DECLARED_WEIGHTS"),
                           ({"weights_sha256":{"unsafe/label":"2"*64}},"COMPONENT_ID"),
                           ({"weights_sha256":{"weight":"bad"}},"DECLARED_DIGEST"),
                           ({"seed":True},"DECLARED_SEED")):
            q=dict(self.declared,**patch)
            for fn in (self.e,self.v):self.reject(code,lambda:fn(declared_model=q))
    def test_duplicate_candidate_id(self):
        self.pool[1]["candidate_id"]=self.pool[0]["candidate_id"];self.reject("DUPLICATE_ID")
    def test_canonical_pool_order(self):
        self.pool.reverse();self.reject("POOL_ORDER")
    def test_moved_row_and_fractional_clock(self):
        self.rows[0]["sample"]+=1;self.reject("MOVED_CANDIDATE")
        self.rows[0]["sample"]-=1;self.pool[0]["t_us"]-=1;self.reject("TIMESTAMP")
    def test_timestamps_and_bounds(self):
        for n in (-1,96000,True,1.0):
            self.pool[0]["sample"]=n;self.reject("CANDIDATE_BOUNDS")
    def test_score_numeric_validation(self):
        for score in (True,-.01,1.01,float("nan"),float("inf"),10**1000,".5"):
            self.pool[0]["score"]=score;self.reject("SCORE")
    def test_ineligible_event_not_confused_with_unknown_source(self):
        self.assertEqual(len(self.v()["rows"]),4)
        for v in ("ABSTAIN","TRUNCATION_ARTIFACT","NON_ONSET"):
            self.pool[0]["event_validity"]=v;self.reject("INELIGIBLE_EVENT")
    def test_invalid_event_or_source_tags(self):
        self.pool[0]["event_validity"]=[];self.reject("EVENT_VALIDITY")
        self.pool[0]["event_validity"]="VALID";self.pool[0]["source_certainty"]=1;self.reject("SOURCE_CERTAINTY")
    def test_unknown_reused_ids_and_row_order(self):
        self.rows[0]["candidate_id"]="missing";self.reject("UNKNOWN_OR_REUSED_ID")
        self.rows[0]["candidate_id"]=self.pool[0]["candidate_id"]
        self.rows[1]["candidate_id"]=self.rows[0]["candidate_id"];self.reject("UNKNOWN_OR_REUSED_ID")
        self.rows[1]["candidate_id"]=self.pool[1]["candidate_id"]
        self.rows.reverse();self.reject("ROW_ORDER")
    def test_simultaneous_pool_points_allowed_but_separate_same_time_rows_rejected(self):
        self.pool[1].update(sample=1,t_us=42)
        self.rows[1].update(sample=1,t_us=42)
        self.reject("ROW_ORDER")
    def test_lane_validation_and_no_duplicates(self):
        for col in (6,-1,False,0.0):
            self.rows[0]["notes"][0]["lane"]=col;self.reject("LANE")
        self.rows[0]["notes"][0]["lane"]=0
        self.rows[0]["notes"].append({"lane":0,"end_sample":None});self.reject("LANE_ORDER")
        self.rows[0]["notes"]=[];self.reject("EMPTY_ROW")
    def test_tail_preservation_and_bounds(self):
        for invalid in (1,0,96001,False,96000.0):
            self.rows[0]["notes"][0]["end_sample"]=invalid;self.reject("HOLD_END")
        self.rows[0]["notes"][0]["end_sample"]=96000;self.reject("HOLD_OVERLAP_OR_ZERO_RELEASE_GAP")
        self.rows[1]["notes"][0]["lane"]=1
        self.assertEqual(json.loads(self.e()["manifest.json"])["long_notes"],1)
    def test_zero_gap_and_valid_one_sample_release_gap(self):
        self.rows[0]["notes"][0]["end_sample"]=13223;self.reject("HOLD_OVERLAP_OR_ZERO_RELEASE_GAP")
        self.rows[0]["notes"][0]["end_sample"]=13222;self.e()
    def test_validation_returns_fresh_primitives(self):
        a=self.v(declared_model=self.declared);a["rows"][0]["notes"][0]["end_sample"]=3
        a["request"]["keys"]=8;a["declared_model_unverified"]["weights_sha256"]["weights"]="changed"
        self.assertEqual(self.rows[0]["notes"][0]["end_sample"],11999)
        self.assertEqual(self.req["keys"],6)
        self.assertEqual(self.declared["weights_sha256"]["weights"],"2"*64)
    def test_no_extra_fields(self):
        self.pool[0]["user_label"]="extra";self.reject("CANDIDATE_SCHEMA")
        del self.pool[0]["user_label"];self.rows[0]["row_source"]="extra";self.reject("ROW_SCHEMA")
        del self.rows[0]["row_source"];self.rows[0]["notes"][0]["unknown"]="extra";self.reject("NOTE_SCHEMA")
    def test_wav_format_and_truncated_data(self):
        self.raw=self.raw[:-2];self.reject("WAV_RIFF_LENGTH")
        b=io.BytesIO()
        with wave.open(b,"wb") as f:f.setparams((2,2,44100,0,"NONE","none"));f.writeframes(b"\0"*80)
        self.raw=b.getvalue();self.reject("WAV_FORMAT")
    def audio_reject(self, raw, code):
        # Reject independently before any note/ledger checks, at both public boundaries.
        prior=self.raw
        self.raw=raw
        try: self.reject(code)
        finally:self.raw=prior
    @staticmethod
    def riff(chunks):
        payload=b"WAVE"+chunks
        return b"RIFF"+struct.pack("<I",len(payload))+payload
    @staticmethod
    def chunk(name,payload):
        return name+struct.pack("<I",len(payload))+payload+(bytes(1) if len(payload)%2 else b"")
    def test_wrong_mono16_block_align(self):
        b=bytearray(self.raw);struct.pack_into("<H",b,32,4)
        self.audio_reject(bytes(b),"WAV_FORMAT")
    def test_wrong_byte_rate(self):
        b=bytearray(self.raw);struct.pack_into("<I",b,28,24000)
        self.audio_reject(bytes(b),"WAV_FORMAT")
    def test_odd_pcm_data_length_even_with_pad_rejected(self):
        # wave.readframes may accept 3999 bytes as 1999 complete frames.
        fmt=self.raw[12:36];data=self.chunk(b"data",bytes(1)*3999)
        self.audio_reject(self.riff(fmt+data),"WAV_ODD_PCM_DATA")
    def test_trailing_garbage_declared_inside_riff(self):
        self.audio_reject(self.riff(self.raw[12:]+b"garbage"),"WAV_EXTRA_CHUNK_OR_TRAILING_BYTES")
        self.audio_reject(self.raw+b"garbage","WAV_RIFF_LENGTH")
    def test_riff_length_mismatch_too_small_or_large(self):
        for delta in (-2,2):
            b=bytearray(self.raw);struct.pack_into("<I",b,4,len(b)-8+delta)
            self.audio_reject(bytes(b),"WAV_RIFF_LENGTH")
    def test_duplicate_data_rejected(self):
        self.audio_reject(self.riff(self.raw[12:]+self.chunk(b"data",bytes(2))),
                          "WAV_EXTRA_CHUNK_OR_TRAILING_BYTES")
    def test_conflicting_second_fmt_rejected_in_both_positions(self):
        fmt=self.raw[12:36];data=self.raw[36:]
        second=self.chunk(b"fmt ",struct.pack("<HHIIHH",1,2,44100,176400,4,16))
        self.audio_reject(self.riff(fmt+second+data),"WAV_CHUNK_ORDER_OR_UNSUPPORTED")
        self.audio_reject(self.riff(fmt+data+second),"WAV_EXTRA_CHUNK_OR_TRAILING_BYTES")
    def test_reject_ancillary_chunks_explicitly(self):
        fmt=self.raw[12:36];data=self.raw[36:]
        for junk in (self.chunk(b"JUNK",b"abc"),self.chunk(b"LIST",b"info")):
            self.audio_reject(self.riff(junk+fmt+data),"WAV_CHUNK_ORDER_OR_UNSUPPORTED")
            self.audio_reject(self.riff(fmt+junk+data),"WAV_CHUNK_ORDER_OR_UNSUPPORTED")
            self.audio_reject(self.riff(fmt+data+junk),"WAV_EXTRA_CHUNK_OR_TRAILING_BYTES")
    def test_chunk_bounds_and_fmt_encoding(self):
        a=bytearray(self.raw);struct.pack_into("<I",a,40,0xffffffff)
        self.audio_reject(bytes(a),"WAV_TRUNCATED")
        b=bytearray(self.raw);struct.pack_into("<I",b,16,17)
        self.audio_reject(bytes(b),"WAV_FMT_SIZE")
        self.audio_reject(b"RIFX"+self.raw[4:],"WAV_RIFF")
        self.audio_reject(self.raw[:8]+b"XXXX"+self.raw[12:],"WAV_RIFF")
        self.audio_reject(self.riff(self.raw[36:]+self.raw[12:36]),"WAV_CHUNK_ORDER_OR_UNSUPPORTED")
    def test_canonical_minimal_pcm_and_raw_bytes_preserved(self):
        fmt=self.raw[12:36]
        raw=self.riff(fmt+self.chunk(b"data",bytes(2)))
        req=c.make_request(4)
        p=[c.make_candidate("t0",0,1)]
        rows=[dict(candidate_id="t0", sample=0,t_us=0,notes=[dict(lane=0,end_sample=1)])]
        result=c.export(raw,req,p,rows)
        with zipfile.ZipFile(io.BytesIO(result["chart.mcz"])) as z:
            self.assertEqual(z.read("audio.wav"),raw)
        self.assertEqual(json.loads(result["manifest.json"])["duration_samples"],1)
        self.audio_reject(self.riff(fmt+self.chunk(b"data",b"")),"WAV_DURATION")
        self.audio_reject(self.riff(fmt+self.chunk(b"data",bytes(2))[:-1]),"WAV_TRUNCATED")
    def test_tap_fixture_built_without_model(self):
        self.assertEqual(c.make_candidate("single",1,.2)["t_us"],42)
        self.reject("CANDIDATE_BOUNDS",lambda:c.make_candidate("bad",-1,.4))
        self.reject("CANDIDATE_ID",lambda:c.make_candidate("../x",0,.4))
    def test_no_optimized_assert_checks(self):
        # All externally enforced guards explicitly raise, so optimize flags preserve behavior.
        self.req["keys"]=8;self.reject("KEY_COUNT")

if __name__=="__main__":unittest.main()
