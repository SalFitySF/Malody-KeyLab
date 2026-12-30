# Chart interchange contract (offline, no model)

This stdlib-only research module validates a caller-supplied 4K/6K event ledger and produces an in-memory Malody-format MCZ plus two JSON sidecars. It is intended as the boundary between a separately implemented selector/motor and export code. It is not an acoustic front end, trained generator, difficulty predictor, client-ready emulator, or sandbox.

## Interface

~~~python
from chart_interchange import make_request, make_candidate, validate, export

# wav_bytes is supplied by the caller; no network or file discovery is implemented.
request = make_request(4, difficulty="5Dan", style="tech", max_rows=100)
pool = [make_candidate("example-id", 12000, 0.75)]
rows = [{"candidate_id": "example-id", "sample": 12000, "t_us": 500000,
         "notes": [{"lane": 0, "end_sample": 18000}]}]

# Optional separate preflight; export independently repeats all checks.
checked = validate(wav_bytes, request, pool, rows)
artifacts = export(wav_bytes, request, pool, rows, title="Example")
# keys: chart.mcz, events.json, manifest.json; values: bytes
~~~

The input must be canonical RIFF/WAVE PCM: uncompressed 24 kHz mono signed 16-bit little-endian, byte rate 48000, block alignment 2, 1 sample to 900 seconds. The RIFF length must exactly equal the supplied bytes minus 8; exactly one 16-byte PCM fmt chunk must precede exactly one even-sized data chunk. No ancillary chunks (including JUNK/LIST), extensible format, duplicate chunks, padding or trailing data are accepted. Some otherwise legitimate WAV files are deliberately rejected to avoid alternate parser interpretations; canonicalization, when appropriate, belongs outside this pure API. Candidate onset times are zero-based integer PCM sample positions; microseconds are a rounded view of the same time and not a second authority. The MC representation uses 120 BPM solely as a rational serialization clock, **not as detected song tempo**; the BGM byte stream is copied unchanged with zero offset.

The pool must be ordered by (sample, candidate_id) with unique immutable identifiers. Every selected row references an eligible original candidate without moving the onset. Multiple keys share a row; separate rows must increase in time, lanes must be unique/increasing within that row, and same-lane LN overlap or an exactly simultaneous release/retrigger is rejected by this contract. Such rejection is an explicit present interoperability policy, not a universal claim about gameplay difficulty. The validator never repairs inputs, drops or adds a note, or fills an unused row budget. "VALID" is caller-declared event eligibility and "KNOWN" / "UNKNOWN" is a caller-declared source status, not acoustic truth.

Requests are closed-schema dictionaries; only 4K and 6K are allowed. Difficulty and style are labels, and no conditioning is performed here. A row cap is an upper bound. A caller may provide a declaration containing an algorithm token, configuration SHA-256 string, component-name to SHA-256 mapping and seed. These are checked **only for syntax**. The exporter did not execute a model, see its weights, or certify the truth of its declaration. The manifest always records caller-supplied/unverified model metadata and false verification fields. Output SHA-256 values bind bytes, not origin or authority. A malicious caller can modify the produced manifest just like any unsigned JSON. No code here verifies a digital signature or establishes a security boundary.

The API consumes bytes and returns bytes. It does not read local files, download assets, load model weights, launch subprocesses, write directories or send requests. Save outputs with application-appropriate path/permission/overwrite checks. Caller must choose authorized audio. This test module uses only self-generated isolated PCM transients.

## Tests

Run from this directory:

~~~sh
python -B -m unittest -v test_chart_interchange
python -B -O -m unittest -q test_chart_interchange
~~~

Tests cover byte-reproducible packaging, independently interpreted sample and hold times, 4/6-key request revalidation at both preflight and export, rejected mutated 8K, malformed provenance and syntactically perfect but false model identity which remains unverified, strict RIFF length, chunk order and boundaries, contradictory format fields, malformed odd data, duplicate fmt/data and ancillary/trailing bytes, invalid times/scores, candidate and row identity, explicit abstention/negative candidates, cap, hold overlap/tail and WAV restrictions.
 
Limitations: this pure interface has not been tested with the game client; it has not evaluated music, Dan difficulty, or learned key placement. It has no dependency on a local training project or online AI.
