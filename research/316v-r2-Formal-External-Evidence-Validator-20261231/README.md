# Formal external-candidate evidence validator (316v-r2)

A standalone standard-library Python consistency gate. It reads a bounded JSON envelope and, optionally, separate caller-controlled trusted producer and evaluation registries. It does not read audio, train/infer a model, alter data, fetch anything, establish legal authorization, or publish results. It is not a security sandbox, a signature verifier, a music-quality score, or a replacement for the public 304a-r2 geometry-only analysis.

## Levels and results

- **L0:** JSON/debug input. Duplicate keys and nonfinite JSON constants are refused; L0 does not establish a schema or origin.
- **L1:** strict schema, bounded integer clocks, canonical immutable normalized snapshot; every required declaration, nested redundant row, digest alias, selected ID/time, event eligibility, count, cap, and dual-clock gap is checked. Structural consistency can pass for self-asserted evidence without authenticating its origin.
- **L2:** only a separate caller-configured registry entry for this producer with exact producer ID/version/code and weight identifiers (SHA-256), canonical, producer and snapshot digests can pass. An unknown/missing registry is UNVERIFIED_PRODUCER; a known mismatched pin fails. A caller must establish trust outside the submitted JSON (controlled independent capture/approved registry); copying self-asserted digests into a registry defeats that boundary. No cryptographic signer/actual source artifact authenticity or independence is claimed.
- **L3:** requires L2, supplied reference/negative-span and arm plan data matching independently predeclared reference/plan pins, an observable exact raw-to-export subset, nonempty evaluation evidence, and no diagnostic-only arms. Cardinality constraints and exact nonnegative loss decomposition are then computed. This verifies the supplied evidence and mathematics only, not real-world reference validity, musicality, provenance beyond the caller trust boundary, or holdout status.

FAIL is an explicit contradiction or invalid contract. NOT_OBSERVABLE means a required intermediate or evaluation artifact was not provided/verified, not zero. UNVERIFIED_PRODUCER is a separate caller trust condition. Reports retain raw_relationship_L1 separately from raw_to_export and raw_provenance: formal M(P) is null without L2 even when the envelope claims a complete raw list. L1/L2-only metrics are diagnostic, labeled accordingly. A PASS is never a production promotion.

## Clocks and primitives

Both clocks are integer. Exact ns is authoritative, nonnegative, audio relative, strictly inside end_ns. Integer microseconds are the nearest half-up representation: floor((t_ns+500)/1000). The exclusive microsecond envelope is floor((end_ns-1+500)/1000)+1 to retain every rounded fine-clock point without changing the finer bound. For public 304a-r2 compatibility end_us must be at most 86,400,000,000; the maximum accepted end_ns is therefore 86,399,999,999,500. The next ns and the nominal 24-hour exact upper end are explicitly rejected with LEGACY_CLOCK_DURATION_LIMIT, not clipped or shifted. Same-us values can collide even when fine-clock values differ; both source bounds and both declared gap floors (at least 1 in their own units) apply. Exact-ns reference evaluation tolerance is integer microseconds multiplied by 1000. A 27,999,020 ns separation does not satisfy a 28,000,000 ns minimum even when rounded times differ by 28,000 us.

Every candidate row has id, t_us, t_ns, confidence_ppm (strict integer 0..1,000,000), event_validity, source_role, source_certainty. IDs are ASCII letters/digits/underscore/hyphen, at most 64 characters. Validity is independent of source: VALID_ONSET remains eligible even with UNKNOWN source and SOURCE_UNCERTAIN; natural/backbone/voice_focus include VALID_ONSET, expanded additionally includes UNCERTAIN_EVENT. Hard TRUNCATION_ARTIFACT/ABSTAIN are never eligible; LOW_CONFIDENCE_CANDIDATE excluded under this policy. No inferred acoustic identity. Unknown fields or conflicting aliases are rejected rather than silently overridden.

## Envelope and hashing

See the pure synthetic fixture in test_evidence_validator.py for concrete JSON field names and examples. All fields are explicit and strict:
- schema, clock, producer ID/version/code/weight hashes, raw state/count/rows/source_key/capture_sha256, export stage/count/rows/canonical_rows/dual aliases, migrations, eligibility_policy, claims, arms, evaluation.
- A raw OBSERVED object has a complete source_key (kind COMPLETE_PRE_NMS_EXPORT, artifact_id, matching producer_id), count, full rows, and capture digest over normalized rows/clock/producer/stage/source. Self-declaration is only L1; L2 caller pins bind this evidence. NOT_OBSERVABLE contains null rows/source/digest and optional count, never claims raw recall. For exact-subset comparisons, exported rows must match raw records verbatim by ID, fine clock and semantics. Explicit RELOCALIZED/RECLASSIFIED/NEW_POINT ledgers bind source and target IDs/timestamps, but break raw-to-export subset comparability; they are reported separately. No fake negative loss or reinterpretation of migrations as dropped events.
- canonical_pool_sha256 uses the 304a-r2 public integer-us geometry representation including confidence_ppm, and is deliberately blind to exact-ns, validity, source and producer provenance. producer_pool_sha256 binds stage, count, clocks, records, source, identity and migration ledger. snapshot_sha256 binds those semantics plus geometry digest and eligibility policy. All explicit aliases and redundant canonical rows must agree, including required presence. The separate arms_result_sha256 covers sorted actual selected outputs and arm constraints; bundle_sha256 covers the entire detached canonical envelope. Caller pins cannot be replaced by a self-resigned bundle.
- Arms contain intent, mode NATURAL (null cap), UPPER_CAP (integer cap >=0), or DIAGNOSTIC_QUOTA (never L3), both gap floors, canonical & snapshot bindings and exact selected points. Strict IDs and source clocks, eligibility, uniqueness and actual selected count enforced. Selecting fewer than the maximum is permitted; no force filling.
- Evaluation contains reference_basis, tolerance_us, references (id, t_us, t_ns, explicit role), negative_spans (half-open exact ns), references_sha256 and plan_sha256. The plan binds reference digest/basis/tolerance/negative spans, snapshot and arm constraints excluding actual selected outputs; outputs bound separately. Physical-synthetic required events use REQUIRED_PHYSICAL_EVENT; nonphysical author/review bases use REQUIRED_REFERENCE_EVENT; optional expression is OPTIONAL_EXPRESSION. No claim that an author label is a physical truth. Per-role matching statistics are independent, not additive.

## Cardinality invariant

For an exact, independently pinned pre-NMS subset P, exported U, eligible E, and selected S, compute chronological one-to-one maximum M over the same declared reference basis/fine clock and tolerance. K(E) is the maximum feasible matching cardinality under both gap floors and cap on eligible rows (earliest chronology under ordered symmetric fixed tolerance). Enforce M(P) >= M(U) >= M(non-hard) >= M(E) >= K(E) >= M(S), all nonnegative components, and conservation. Without proven P subset the raw loss is null; other observable levels remain separate. Hard invalid, intent abstention and constraints are not called selection error. Counts are not per-reference causal assignments. Negative spans count only declared evidence, not proven physical truth. Legacy geometry remains independently available and is not redefined.

## Usage

Python 3.10+ standard library:

```
python -B -m unittest -v
python -B evidence_validator.py < envelope.json
python -B evidence_validator.py --trusted-registry caller-registry.json --trusted-evaluation caller-evaluation.json < envelope.json
```

The caller registry is keyed by producer.id, values contain producer object and canonical_pool_sha256, producer_pool_sha256, snapshot_sha256. Evaluation pin object contains plan_sha256 and references_sha256. Registry and evaluation pin files must come from separate trusted caller establishment, not from the envelope submitter. The test fixture's fake pins are only synthetic demonstrations. Invalid requests exit 2; diagnostic/unverified results exit 0 and must be inspected by status/levels. The API inspect(envelope, trusted_registry, trusted_evaluation) returns the same report; validate_l1 returns a frozen detached bytes snapshot, not a mutable reference.

Optional parity test: set KEYLAB_PUBLIC_304A to a caller-supplied public 304a-r2 pool_attribution.py file. The test checks the known public SHA-256 then compares geometry digest and 200 integer-only cardinality fixtures. Without the variable only that optional test skips.

## Design and author test receipt

The design was specified before the author run in the project discussion; this README documents it afterwards and is not a backdated preregistration. 24 author tests completed (316v-r2 adds exact public duration boundary and legacy parity tests), including the prior invalid selected/dual-clock/missing raw/claim alias mutations, immutable nested snapshots, identity resubmission, strict budgets, raw and migration controls, role scope, CLI, 420 small seeded brute-force match/K oracle cases, and 200 frozen public-baseline parity cases. No external implementation/config, actual song, labels, weights, protected files, or default-policy modification used. 316v-r2 is a separate candidate preserving the original frozen 316v delivery; independent review required before publication or integration. A negative test finding must stay visible as FAIL, not be clamped or averaged away.
