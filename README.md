# Malody KeyLab

**Research toolkit for music-aware 4-key and 6-key rhythm-game chart generation.**

Malody KeyLab is a research project exploring how a chart generator can select meaningful musical events, arrange playable key patterns and long notes, and control difficulty. It separates timing, musical interpretation, and motor-pattern decisions instead of treating a chart as a uniform-density sequence.

本项目面向 Malody 的 4K / 6K 自动制谱研究：让选音符合音乐语句，让排键具有风格与手感，并在不同难度下保留合理的爆发、耐力、休息和长条表达。

> **Research status:** The repository contains reusable engineering utilities and selected experimental source code. It does not ship an end-to-end production chart generator, trained model weights, source music, chart datasets, or private evaluation material. No model or difficulty target is claimed to be certified.

## Architecture

| Component | Research question |
|---|---|
| Timing / acoustic candidates | Locate plausible events on an explicit, stable audio clock. |
| Musical selection | Decide which candidates deserve representation; model phrases, continuation and rests without moving original candidate times. |
| 4K / 6K arrangement | Represent key patterns, chord width, hand pressure, and long-note head/release interactions. |
| Difficulty calibration | Compare local and global pressure, duration of demanding passages, recovery, and style rather than average density alone. |
| Validation | Separate train, development and evaluation by song/source family; compare unchanged baselines, ablations and human playability. |

The modules are deliberately separated. An accurate timing detector does not necessarily choose musically useful notes; a valid lane layout does not establish a particular Dan rank. A long note is an optional musical choice, not a required chart feature.

## Quick start

Python 3.10 or newer. The core timing and pressure diagnostics use only the standard library.

```sh
python -B -m unittest discover -s tests -v
python -B -m keylab.timing_pressure --demo
```

The timing CLI also accepts a supported ordinary 4K MC JSON document via `--stdin` and reports aggregate timing/lane-pressure diagnostics. It is not a music generator or difficulty certification tool. See `python -m keylab.timing_pressure --help` for input constraints; do not use unsupported timing or modes.

Optional numerical research dependencies:

```sh
python -m pip install -e ".[research]"
```

Run the independently executable **synthetic-only** experiment contracts from the repository root (no music, datasets, weights, credentials or network service required at runtime):

```sh
python -B research/234-Digital-Causal-Response-Abstention-20261229/test.py
python -B research/238b-Beat-Phrase-Empty-Bar-Difficulty-Static-Amendment-20261229/test.py
python -B research/248-Beat-Phrase-Factorized-Activity-Continuation-Static-20261230/test.py
python -B research/255-C-Attack-Chain-Supported-Interior-Static-20261230/test.py
python -B research/256-Paired-Digital-Attack-Relation-20261230/test.py
python -B research/257mb-4K-Fast-Run-Relation-Token-Synthetic-20261230/relation_core.py
python -B research/259b-Phrase-Path-Competition-Oracle-Static-20261230/test.py
python -B research/262c-Phrase-Path-Certified-Global-Oracle-Static-20261230/test.py
python -B research/267r-6K-Local-Count-Conditional-Set-Known-FIT-20261230/test_math.py
python -B research/268md-AM4K-Broad-Tap-Relation-OOF-Execution-20261230/relation_contracts.py
python -B research/270c-4K-Beat-Window-Pure-Path-Library-Static-20261230/test.py
python -B research/279m-6K-HighResolution-Capacity-Known-FIT-Audit-20261230/test_capacity.py
python -B research/280m-AM4K-Local-Stochastic-Relation-Static-20261230/local_contracts.py
python -B research/281m-6K-OriginalSlot-FinePhase-Localization-Static-20261230/test_slot.py
python -B research/283m-6K-SharedSlot-Protection-Oracle-Static-20261230/test_oracle.py
python -B research/285m-6K-Masked-Repeated-Phrase-Attack-Static-20261230/test_repeat.py
python -B research/287m-C-Physical-Clock-Synthetic-Forensics-20261230/fixture_contracts.py
python -B research/289m-C-Conditional-Forecast-Confirmation-20261230/fixture_contracts.py
python -B research/289m-C-Conditional-Forecast-Confirmation-20261230/mechanism_contracts.py
```

A standalone NumPy reference for the ordinary 4K tap-only fixed-state Pareto action rule is also available:

```sh
python -B research/335m-4K-Pareto-Action-Rule/pareto_r_rule.py
```

The caller must supply the complete, already-legal action set, the original normalized probabilities, valid decision-time history, and the original uniform draw. At a fixed state, strict Pareto redistribution cannot increase the expected value of the defined risk components. This statement does not extend to autoregressive trajectories, long-note compatibility, difficulty ranks or musical quality. It is a research reference, not an integrated or promoted generator.

The tests exercise numerical contracts, not perceptual chart quality. Historical training scripts require private, independently reviewed inputs and are retained as research references, not advertised as runnable end-to-end workflows.

## Repository layout

- `keylab/` – standard-library timing and pressure utilities.
- `tests/` – core regression tests.
- `research/` – selected historical and newly curated static/synthetic research snapshots. See the [research index](research/README.md).
- `docs/` – [research status and limitations](docs/model-status.md) and [local receipt boundaries](docs/private-receipts.md).

## Research evaluation

Experiments distinguish audio-event support from editorial note selection; absent annotations are not automatically negative labels. Same-song variants and shared source packs must not cross protected evaluation boundaries. Difficulty should be evaluated with local peaks, hand load, repeated patterns, long-note releases, and actual playability; a single notes-per-second statistic is insufficient.

Synthetic checks and retrospective grouped results are useful diagnostics, but do not establish generalization to unfamiliar music. A failed or inconclusive experimental gate does not replace the baseline. Real-world playability and musicality still require independent evaluation.

## Data, copyright and license

The project is intended for non-commercial research. No song files, authored beatmaps, personal annotations, raw examples, third-party weights, or private data are distributed here. If you run an adapted experiment, provide only material you have the rights or authorization to use, and comply with the relevant game, chart, audio and model terms. This repository grants no rights to third-party material.

**No software reuse license has been specified by the project owner.** Public visibility is not an open-source license. Rights are reserved unless the owner expressly grants permission; third-party software and dependencies retain their own licenses. No pretrained checkpoint is included.

## Contributing

Use focused patches with clear scope, a synthetic regression test where appropriate, and an honest statement of limitations. Never submit source music, private data, chart examples, training weights, or credentials. See [contribution guidelines](CONTRIBUTING.md).
