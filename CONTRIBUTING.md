# Contributing

Keep code review separate from access to research data.

1. Work on a focused branch with a small, understandable patch.
2. State the experimental question, assumptions, and the evidence tier. Predefine baseline, metric, split and stop criteria before evaluating.
3. Add a synthetic regression or counterexample test when possible. Run the standard-library suite and relevant numerical contract.
4. Review the full diff and commit contents. Never include audio, beatmaps, personal records/feedback, source identity strings, private hashes or receipts, trained parameters, third-party model files, credentials, or machine-specific paths.
5. Submit a pull request describing both positive and negative findings. Do not treat a synthetic pass as authorization to promote a model, or use a held-out dataset to choose a variant.

```sh
git switch -c feature/example
python -B -m unittest discover -s tests -v
git status --short
git diff --check
git diff
git add -- keylab tests
git diff --cached
```

After the owner authorizes a curated update, commit and push only the reviewed code/docs. Keep private research archives separate. This public-readable repository does not currently include a software reuse license; do not assume permission to redistribute or incorporate its code.
