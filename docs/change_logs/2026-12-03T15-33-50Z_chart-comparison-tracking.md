# Chart comparison records and MLflow tracking

- Added cohort counts, model and dataset provenance, prediction timing, CUDA
  peak memory, checkpoint references, and optional MLflow run logging to the
  regular commands. Scoring still uses one complete prediction artifact.
- Passed 33 focused tests and Ruff lint. A local SQLite MLflow test recorded
  both fixture model runs for the same selection chart. MLflow emitted a
  SQLAlchemy deprecation warning. The guide documents the comparison workflow.
- The real model comparison still requires reviewed selection data and a model
  runtime. Only BPIC2012 is available locally, and its manifests are unreviewed.
