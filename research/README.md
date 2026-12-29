# Research source index

This directory contains curated source snapshots. They are not a released end-to-end training pipeline. Historical stage directories are preserved to make design changes comparable. The repository deliberately omits their private data, outputs, mappings, weights and acceptance artifacts.

## Self-contained synthetic contracts

| Directory | Focus | Runtime dependencies |
|---|---|---|
| `234-Digital-Causal-Response-Abstention-20261229` | Synthetic impulse/echo/re-articulation response ambiguity; no actual music | NumPy, SciPy |
| `238b-Beat-Phrase-Empty-Bar-Difficulty-Static-Amendment-20261229` | Rational beat-clock, unchanged event times, variable count, REST / STOP, partial supervision | NumPy, PyTorch |
| `248-Beat-Phrase-Factorized-Activity-Continuation-Static-20261230` | Factorized activity/continuation hypotheses with matched numerical capacity and censored positives | NumPy, PyTorch |
| `255-C-Attack-Chain-Supported-Interior-Static-20261230` | Explainable supported attack-chain interior, endpoint stopping and conservative abstention | NumPy, SciPy |

Run each `test.py` from the repository root with `python -B research/<directory>/test.py`. Tests create only artificial numerical inputs in memory; a successful contract is not a validated music-selection model.

## Archived early research source

- 24–25: 6K sequencing, pattern and long-note baseline experiments.
- 27–30, 40, 44: acoustic candidate preparation, timing correction and alignment studies.
- 28, 31–33, 35, 37, 41–42, 45: release timing, occupancy feedback, group-aware sampling and decoder calibration.
- 34, 39, 43: 4K pattern and local-pressure experiments.

Historical scripts may expect a separate local directory layout and unavailable private inputs. Receipt values are not distributed; see [private receipt boundaries](../docs/private-receipts.md). Missing inputs must fail closed, not be replaced by fabricated data. These scripts are retained for understanding the algorithmic mechanisms, not promised as self-contained replays.
