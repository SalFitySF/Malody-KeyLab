# Research source index

This directory contains curated source snapshots. They are not a released end-to-end training pipeline. Historical stage directories are preserved to make design changes comparable. The repository deliberately omits their private data, outputs, mappings, weights and acceptance artifacts.

## Self-contained synthetic contracts

| Directory | Focus | Runtime dependencies |
|---|---|---|
| `234-Digital-Causal-Response-Abstention-20261229` | Synthetic impulse/echo/re-articulation response ambiguity; no actual music | NumPy, SciPy |
| `238b-Beat-Phrase-Empty-Bar-Difficulty-Static-Amendment-20261229` | Rational beat-clock, unchanged event times, variable count, REST / STOP, partial supervision | NumPy, PyTorch |
| `248-Beat-Phrase-Factorized-Activity-Continuation-Static-20261230` | Factorized activity/continuation hypotheses with matched numerical capacity and censored positives | NumPy, PyTorch |
| `255-C-Attack-Chain-Supported-Interior-Static-20261230` | Explainable supported attack-chain interior, endpoint stopping and conservative abstention | NumPy, SciPy |
| `256-Paired-Digital-Attack-Relation-20261230` | Matched stochastic-impact counterexamples: distinct causal constructions can yield identical observations | NumPy, SciPy |
| `257mb-4K-Fast-Run-Relation-Token-Synthetic-20261230` | Artificial fixed-width mask sequence relationships, mandatory occupancy and pressure | Standard library |
| `259b-Phrase-Path-Competition-Oracle-Static-20261230` | Tiny exhaustive reference oracle for whole-path competition, fixed clocks and beats | Standard library |
| `262c-Phrase-Path-Certified-Global-Oracle-Static-20261230` | Static sparse integer-programming oracle with explicit primal/dual certificate boundaries | NumPy, SciPy |
| `267r-6K-Local-Count-Conditional-Set-Known-FIT-20261230` | Elementary symmetric-polynomial dynamic programming, Poisson-binomial count baseline and conditional subset loss with unknown observations | NumPy |
| `268md-AM4K-Broad-Tap-Relation-OOF-Execution-20261230` | Pure legal-geometry ordered four-family action/segment relationships and mother-balanced support contracts | Standard library |
| `270c-4K-Beat-Window-Pure-Path-Library-Static-20261230` | Static feature-only native phase windows, deterministic path hypotheses, protected anchors and explicit rests | NumPy, SciPy |
| `279m-6K-HighResolution-Capacity-Known-FIT-Audit-20261230` | Integer-clock capacity, one-to-one matching, retention and ambiguity contracts | NumPy |
| `280m-AM4K-Local-Stochastic-Relation-Static-20261230` | Local geometry and pressure guards, continuation horizon, fixed stochastic abstention and shuffled controls | Standard library |
| `281m-6K-OriginalSlot-FinePhase-Localization-Static-20261230` | Permanent original slots, bounded alternatives, evidence ownership, and displacement-matched shuffle | NumPy |
| `283m-6K-SharedSlot-Protection-Oracle-Static-20261230` | Exact shared-path integer-clock oracle across alternative chart editions, protected row/pair constraints | NumPy |
| `285m-6K-Masked-Repeated-Phrase-Attack-Static-20261230` | Masked context comparison and phase-shuffled support for existing candidate hypotheses, fixed addition budget | NumPy |
| `287m-C-Physical-Clock-Synthetic-Forensics-20261230` | Nonmusic signed-noise pulse fixtures, exact digital timing, Hann support and one-to-one matching | NumPy |
| `289m-C-Conditional-Forecast-Confirmation-20261230` | Nonmusic prefix-matched controls, causal multiscale physical evidence and safe abstention contracts | NumPy, SciPy |
| `335m-4K-Pareto-Action-Rule` | Fixed-state action-probability transport for ordinary 4K tap-only research; caller-owned legality and history, no rollout guarantee | NumPy |

Run each `test.py` from the repository root with `python -B research/<directory>/test.py` (for the initial 4K relation module, run `relation_core.py` directly; for the count/set and broader relation modules use the named README commands; the later numerical and local policy tests likewise use their named commands in the project README). The paired-impact module exposes its self-contained numerical routines; its historical private execution wrapper is deliberately omitted. Only the standalone mathematical routines and artificial contracts of the later capacity, slot, shared-path, local-policy and repeated-context studies are included. Their private execution wrappers, actual observations, and learned outputs are excluded. The physical-clock modules are artificial broadband-noise fixtures and standalone causal numerical conditions only, not a model or its private inference harness. Tests create only artificial numerical inputs in memory; a successful contract is not a validated music-selection or key-arrangement model.

## Archived early research source

- 24–25: 6K sequencing, pattern and long-note baseline experiments.
- 27–30, 40, 44: acoustic candidate preparation, timing correction and alignment studies.
- 28, 31–33, 35, 37, 41–42, 45: release timing, occupancy feedback, group-aware sampling and decoder calibration.
- 34, 39, 43: 4K pattern and local-pressure experiments.

Historical scripts may expect a separate local directory layout and unavailable private inputs. Receipt values are not distributed; see [private receipt boundaries](../docs/private-receipts.md). Missing inputs must fail closed, not be replaced by fabricated data. These scripts are retained for understanding the algorithmic mechanisms, not promised as self-contained replays.
