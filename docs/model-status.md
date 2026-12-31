# Research status

The following are research directions, not released model capabilities or performance guarantees. The public repository intentionally excludes experimental datasets, private receipts, weights and personal playtest records.

| Direction | Evidence and current limitation |
|---|---|
| Timing / candidate generation | Separate candidate timing from event selection. A universal clock shift is not justified by local timing diagnostics. |
| Musical selection | Beat-normalized, variable-count phrase and explicit REST / STOP contracts are implemented as static numerical prototypes. Partial positive supervision must not manufacture absent events or empty-phrase negatives. |
| Positive attack evidence | Numerical attack-chain and response-confusion tests examine how to preserve supported interior events without extending a chain through an unsupported ending. Matched paired digital counterexamples establish why acoustic ambiguity requires abstention; indistinguishable observations cannot determine an underlying causal category. |
| Whole-phrase choices | Tiny exhaustive and sparse integer-programming oracles and feature-only path libraries study upper bounds and competing phrase paths on synthetic clocks. A mathematical bound or optimization certificate is not a learned policy or an actual musical-quality result. |
| Conditional set/count math | A fixed-cardinality subset can integrate unknown events rather than labeling them negative, with count distributions and exact dynamic-programming marginals. The corresponding historical experiment stopped at a data-support gate before fitting; this repository exposes standalone mathematical contracts only, not a trained count/set model. |
| Fast-run relationships | Artificial fixed-width lane sequences demonstrate that matching pair-frequency statistics is insufficient to preserve ordered stairs, short jacks, alternating hands, anchored chord transitions, and accumulated pressure. The static contracts do not establish which relation should be chosen in real music. The broadened legal-geometry relation and segment-prior contracts are published without private fitting data, learned parameters, or claims of evaluated improvement. |
| Physical clock forensics | Controlled broadband digital pulses and same-prefix artificial controls can diagnose conditional early activation and exercise conservative causal confirmation. A subsequent real-recording necessary-condition shadow found no eligible offers under its locked criteria. Synthetic success did not transfer to that setting; no universal correction, real timing claim or promoted model follows. Only model-independent math and fixtures are included. |
| Fine timing and candidate capacity | Integer-clock comparisons and fixed-slot protection distinguish geometric flexibility, candidate count and acoustic evidence. Historical mechanisms did not pass all locked controls; there is no promoted fine-timing or expansion policy. |
| Shared-slot localization | An exact mathematical shared-path oracle can preserve original matched rows or slot/reference pairings across alternative editions. A displacement-matched shuffle can demonstrate substantial geometric capacity without reliable acoustic localization. The oracle is not a detector or a chart-generation policy. |
| Repeated context | Masked contextual similarity and matched phase-shuffle comparisons use already-existing candidate hypotheses only. The historical support gate was insufficient for further scoring; repeated context is not evidence of independently established acoustic attack identity. |
| Local stochastic actions | Static geometry, continuation pressure and motif-preservation constraints examine when a local change can be safely considered. Historical support was inadequate to advance this policy; no learned or default replacement is released. |
| Musical representation | Frozen pretrained audio representations are a research option for contextual features, not proven identify-or-select models. Any external model requires separate authorization, model-license compliance and reproducible isolation. No external weights or loader are distributed. |
| 6K long notes and arrangement | Investigate legal release timing, lane occupancy, width and simultaneous or near-tail transitions; teacher-conditioned accuracy alone does not establish stable free-running generation. |
| 4K arrangement | Investigate motif structure, trills/stairs, short bursts, sustained pressure and recovery. A structurally valid chart is not automatically a good or calibrated chart. |
| 4K fixed-state Pareto action rule | Standalone NumPy reference for tap-only research. With caller-supplied complete legal actions, base probabilities, valid history and a frozen draw, strict component-wise dominance redistributes probability in rapid contexts. Fixed-state expected-risk nonincrease is not a whole-trajectory guarantee. Long-note compatibility, difficulty and musical quality remain unvalidated; no weights, data or default changes are included. |
| Difficulty | Evaluate localized and sustained load in addition to average density. Native difficulty labels with undefined or incompatible scales cannot be treated as equivalent ranks. |

## Private local research workflow

A separate local research prototype, not distributed by this repository, requires a compatible local Python environment and separately installed dependencies. Its workflow distinguishes research drafts from validated charts:

- Register the input once and bind subsequent processing to the same source bytes. Source provenance is reported at structural L1 only; it does not authenticate the source or authorize any training. Inputs are not automatically enrolled in training.
- The current draft workflow targets 4K. The legacy timing gate requires at least 31 valid beat timestamps (`len(beats) > 30`), in addition to other eligibility checks; this is not a minimum duration or quality guarantee.
- Export an MCZ research draft and preserve its captured snapshot for a separate replay check. The optional R43 path is disabled by default; 6K remains a research direction, not a supported draft endpoint.
- Current local checks use newly generated non-musical signals. They do not certify real-song musicality, client compatibility, playability, or Dan difficulty. No downloadable local package is offered here.

## Evidence tiers

1. **Static / synthetic:** mathematical, time-clock or numerical sanity checks without real music.
2. **Known retrospective:** historical grouped diagnostics, useful for explaining mechanisms but not a new generalization test.
3. **Independent validation:** separately protected, predeclared evaluation material with fixed success and stop criteria.
4. **Human playability:** musical selection, handfeel, calibrated difficulty and subjective quality are assessed separately.

No result in a lower tier is presented as proof of a higher tier. All future updates should make their evidence tier and failure boundaries explicit.
