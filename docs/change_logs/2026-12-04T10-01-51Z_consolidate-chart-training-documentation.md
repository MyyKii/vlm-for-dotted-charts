# Consolidated chart training documentation

- Rewrote `docs/dotted_chart_experiments.md` as the English workflow guide. It documents the file structure, schema v2, review and split workflow, DINOv3 and Qwen configuration, CLI and Python APIs, checkpoint and prediction formats, metrics, and MLflow tracking.
- Removed `docs/dinov3_pattern_detection_plan.md` and `docs/dotted_chart_experiment_refactoring_plan.md` after integrating the applicable material. The README links to the consolidated guide.
- Checked Markdown links and configuration examples. Ran the event-log preparation, injection, and rendering commands on a small XES fixture, then checked manifest drafting, the DINOv3 CLI and Python training flows, Qwen zero-shot prediction, and evaluation with tiny local checkpoints. All 49 experiment tests passed with the existing SQLAlchemy deprecation warning. The QLoRA configuration validated. CUDA QLoRA requires a GPU run and was not executed for this documentation change.
