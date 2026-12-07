# Train and score annotated hard negatives

- The notebook and review writer accept four decisions. Confirmed and partial
  targets require boxes. Rejected proposals drop their boxes. Hard negatives
  retain their class and region and can be added manually. A fully checked
  chart with only rejected instances or hard negatives can be confirmed as
  negative.
- Existing schema v2 manifests remain readable. Legacy `not_visible` reads as
  `rejected`. Legacy ambiguity and unboxed partials reopen in the review
  queue with any confirmed annotations intact. Until re-review they retain
  their prior DINOv3 masking and QLoRA/evaluation eligibility rules.
- DINOv3 includes negative focal-loss targets in marked regions, including
  slots otherwise masked by legacy uncertainty. Confirmed positive slots
  keep precedence. QLoRA trains on fully resolved charts and serializes only
  confirmed boxes. The run record counts the selected hard negatives per
  class, and the target policy is now `confirmed-boxes-hard-negatives-v2`.
- The common evaluator reports unmatched same-class detections with IoU ≥ 0.5
  on annotated hard negatives, the affected-region rate, and the prediction
  and annotation IDs. Metrics are available locally and in MLflow when
  tracking is configured. Error overlays mark the annotated negative regions.

## Checks

- The notebook widget and proposal tests covered manual hard-negative boxes,
  mixed positive/negative charts, confirmed negatives, legacy re-review,
  and persisted original-pixel coordinates. Focused rendering and dataset
  checks passed (40 tests).
- Focused adapter and training checks passed (38 tests). The regression uses
  a gap beside a batching hard negative, checks DINOv3 classification and
  regression gradients, and verifies Qwen's gap-only target and run counts.
- Focused experiment and evaluation checks passed (13 tests), including
  duplicate and wrong-class detections, exact IoU boundaries, and a
  correctly matched positive near a marked region.
- The full offline suite passed 580 tests. One CPU-DDP test skipped in the
  sandbox passed in a separate loopback-enabled run. Ruff lint, Ruff
  formatting, and `git diff --check` passed.
- All 30 reviewed BPIC2012 charts and all three reviewed BPIC2013 charts
  validated against their source metadata and PNGs. The BPIC2013 reviews
  contain zero marked hard-negative regions. A real model comparison on
  those regions was therefore unavailable.
