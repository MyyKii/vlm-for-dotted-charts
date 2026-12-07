# Align the BPIC2012 chart export path

- Moved the existing BPIC2012 chart exports to
  `data/generated/charts/bpic2012-temporal-gap-batching-v1` and updated
  `image_path` and `rendering_path` in the draft and reviewed manifests.
  Preserved all chart IDs, image checksums, and 30 saved reviews.
- Updated the notebook's chart root, series config, series regression test,
  and experiment guide to use the new path.
- Validated all 500 image and rendering references. The notebook setup
  opened a reviewed chart and a pending chart from the new path. The dry
  run reported 500 planned training exports. All 30 focused tests, Ruff
  lint and format checks, and `git diff --check` passed.
- Chart generation and model training were outside this check. Reload the
  notebook cells to refresh an open review session.
