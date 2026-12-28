# Private receipts

The source snapshots deliberately omit historical SHA values. Keep the reviewed receipt mapping in a private local file **outside Git**, set environment variable `KEYLAB_RECEIPTS_FILE` to its path, and independently verify each requested artifact before mapping it. Keys are listed below; values are not included. A digest mismatch must stop, not be bypassed. Source-file digests also change when reviewing/sanitizing code; use a separately reviewed code receipt for the sanitized or proposed variant, not an old model acceptance assertion. Historical replay scripts require the prescribed local stage layout and private inputs, which are not distributed. Never point a training script at a sealed/held-out dataset.

- `24_corpus_receipt_1`
- `24_corpus_receipt_2`
- `24_corpus_receipt_3`
- `27_prep_receipt_1`
- `27_prep_receipt_2`
- `27_prep_receipt_3`
- `28_calibration_receipt_1`
- `28_calibration_receipt_2`
- `28_calibration_receipt_3`
- `28_calibration_receipt_4`
- `30_pilot_f_receipt_1`
- `31_diagnostics_receipt_1`
- `31_diagnostics_receipt_2`
- `33_refine_receipt_1`
- `33_refine_receipt_2`
- `34_train_pilot_receipt_1`
- `35_audit_receipt_1`
- `39_train39_receipt_1`
- `39_train39_receipt_2`
- `39_train39_receipt_3`
- `39_train39_receipt_4`
- `39_train39_receipt_5`
- `43_cv43_receipt_1`
- `44_pilot_g_receipt_1`
- `45_expanded_receipt_1`
- `45_expanded_receipt_2`
- `45_expanded_receipt_3`
