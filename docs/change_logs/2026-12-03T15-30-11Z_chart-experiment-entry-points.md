# Regular chart experiment commands

- Added one configuration and command entry point for validation, DINOv3 head
  training, both inference paths, evaluation, and Qwen JSONL generation.
  Evaluation uses the same manifest fingerprint and sample IDs as prediction.
- Passed 32 focused tests, including a 16-chart CPU smoke run through trainer,
  prediction, scoring, and original-pixel overlays. The Qwen smoke uses the
  installed processor and deterministic generated replies. Ruff lint passed.
- Documented the commands and the remaining real-weight and review requirements.
