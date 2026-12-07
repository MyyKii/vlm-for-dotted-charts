# Plan 63 BPIC2013 validation charts

- Added `configs/series/bpic2013-incidents-temporal-gap-batching-v1.json`
  for the independent validation source in the existing cohort. The plan
  contains 41 seeded jobs across 16 weekdays and uses the training rendering
  style. It plans 13 Gap, 13 Batching, six combined, 22 matched baseline, and
  nine unmodified control exports.
- Documented the Parquet and JSON input pair, generation command, and review
  integration in `docs/dotted_chart_experiments.md`. Added a plan-budget and
  rendering-style check in `tests/rendering/test_chart_series.py`.
- Validated all 41 injection or control variants in memory, including batch
  events and gap context inside the planned views. The joint dry run reported
  500 Train and 63 Validation exports. A temporary generation run verified
  six PNGs across four recipe types. Seven chart-series tests, Ruff lint and
  format checks, and `git diff --check` passed.
- Full generation and visual annotation review are pending. The BPIC2020
  test series remains outside this change.
