# Dotted Chart experiment refactoring plan

- Added `docs/dotted_chart_experiment_refactoring_plan.md` after reviewing the current working tree and the previous staged plan. It specifies six phases, concrete removals, and regression checks for the DINOv3 and Qwen workflows.
- Identified the `load_qwen()` and `_tracking()` wrappers, duplicate prediction parsing for overlays, and unnecessary Qwen input conversions. Documented that retiring the optional JSONL export requires confirming its consumers, and that DINOv3 feature caching depends on a measured bottleneck.
- Verified the document structure and local links, reran all 38 experiment tests, and confirmed `BatchFeature.to()` with the offline Qwen processor fixture. The existing SQLAlchemy deprecation warning appeared during the local MLflow test. This change adds the plan and audit entry.
