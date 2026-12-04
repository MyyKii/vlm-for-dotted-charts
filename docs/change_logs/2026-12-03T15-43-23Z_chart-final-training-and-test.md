# Final-training and held-out workflow

- Reused the regular training command for larger DINOv3 runs and CUDA Qwen
  QLoRA. Added masked assistant targets, language-only LoRA, adapter loading,
  gradient accumulation, and per-chart training transforms. Held-out scoring
  uses the shared prediction format and evaluator.
- Added offline checks for tiny Qwen multimodal forward and backward passes,
  inference, CUDA gating, held-out split scoping, and recoverable MLflow
  failures. The CLI validated four existing BPIC2012 exports as pending review.
- All 520 repository tests passed, including 38 new experiment tests. A
  SQLAlchemy deprecation warning came from MLflow. Ruff format and lint passed
  with the pre-existing review notebook excluded. `git diff --check` passed.
- The real comparison, CUDA quantization trial, and final held-out scores
  require reviewed data, independent source groups, and a suitable runtime.
