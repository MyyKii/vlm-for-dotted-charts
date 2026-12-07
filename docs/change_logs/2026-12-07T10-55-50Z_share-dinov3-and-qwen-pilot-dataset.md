# Share the BPIC2012 pilot dataset across DINOv3 and Qwen

- Pointed `configs/experiments/qwen-pilot-zero-shot.json` at the same
  `bpic2012-temporal-gap-batching-v1` manifest as the DINOv3 smoke config.
  Both pilot runs use the training split, and Qwen uses the base model for
  zero-shot prediction.
- Updated the experiment guide and added a regression check for the shared
  manifest and split in `tests/experiments/test_chart_experiment.py`.
- Both CLI `validate` commands loaded 500 charts with 30 usable Train reviews.
  All seven focused tests, Ruff lint and format checks, and `git diff --check`
  passed. Validation and test charts are still pending. Full model runs were
  outside this check.
