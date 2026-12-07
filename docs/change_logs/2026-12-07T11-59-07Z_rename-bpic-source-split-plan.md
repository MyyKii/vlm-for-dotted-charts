# Rename the BPIC source split plan

- Renamed the reusable source assignment and chart budget file to
  `configs/series/bpic-splits-v1.cohort.json`. Updated the review notebook,
  experiment guide, and documented generator commands to use the new path.
- Verified byte-identical settings, the notebook's reference, and the joint
  dry run for 500 Train and 63 Validation exports. Seven chart-series tests
  and `git diff --check` passed.
- Full chart generation and training were outside this path-only check.
