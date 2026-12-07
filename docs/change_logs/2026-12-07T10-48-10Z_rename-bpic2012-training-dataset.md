# Rename the BPIC2012 training dataset

- Renamed the local annotation directory and the `dataset_version` in its
  draft and reviewed manifest to `bpic2012-temporal-gap-batching-v1`. All
  500 sample records and 30 saved reviews were preserved.
- Renamed the BPIC2012 series config to `bpic2012-temporal-gap-batching-v1.json`.
  Updated the notebook, DINOv3 pilot config, chart-series test, and experiment
  guide. The chart and variant paths still point to the existing exports.
- The notebook setup and the experiment `validate` command both opened 500
  charts with 30 usable Train reviews. The generator dry run reported 500
  planned Train exports. All 30 focused tests, Ruff lint and format checks,
  and `git diff --check` passed.
- Migration verification covered existing artifacts and current entry points.
  Chart generation and model training were outside this check. Rerun the
  notebook cells to refresh any open editor's destination path.
