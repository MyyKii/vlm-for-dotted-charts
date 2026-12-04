# Batch MLflow run scalars

The train, predict, and evaluate entry points call `tracking.log_run()` directly. It includes peak VRAM when present and sends all scalar parameters and metrics in one synchronous `log_batch()` call. Training parameters apply to training runs, and evaluation parameters use the saved prediction provenance. MLflow run tags, IDs, the `run.json` artifact, and termination behavior are preserved.

Removed `runs._tracking()`, its three call sites, the per-scalar MLflow writes, and duplicate prediction timing payload construction. The 13 experiment source files went from 1,673 to 1,670 physical lines.

All 48 offline experiment tests passed. A SQLite MLflow store recorded one scalar batch each for training, prediction, and two evaluations. The tests verified run IDs, metrics, artifact references, provenance, and local output plus failed run termination after an injected batch error. Focused Ruff lint passed.
