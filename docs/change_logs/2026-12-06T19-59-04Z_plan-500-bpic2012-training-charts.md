# Plan 500 new BPIC2012 training charts

- Added `configs/series/comparison-v1-train.json` to fill the training target
  using 325 seeded jobs across 50 BPIC2012 weekdays. It plans 100 Temporal Gap,
  100 Batching, 50 combined, 175 matched baseline, and 75 unmodified control
  exports. The plan retains the pilot rendering dimensions.
- Added a plan-budget regression test in `tests/rendering/test_chart_series.py`
  and documented the plan, CLI, review policy, and pilot accounting in
  `docs/dotted_chart_experiments.md`.
- Checked all planned windows against the selected BPIC2012 cases and resolved
  every batch target in memory. All gaps had events on both sides within the
  output window. The cohort dry run reported 500 planned training exports.
- A temporary generation run rendered five PNGs across four jobs covering all
  recipe types. Their sidecars confirmed dimensions and source group. All six
  chart-series tests, targeted Ruff lint and format checks, and `git diff --check`
  passed.
- Full generation, visual and annotation review, and the full test suite were
  outside this check. Validation and test series plans are still pending.
