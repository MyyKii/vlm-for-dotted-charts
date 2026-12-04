# Plan Qwen JSONL export removal

- Updated `docs/dotted_chart_experiment_refactoring_plan.md` to make removal of `export-qwen`, `write_qwen_jsonl()`, and the export-only image-path branch part of Phase 2. Qwen's built-in training already derives its targets from the shared manifest.
- Added completion checks for the CLI action list and direct Qwen target generation. Phase 6 now covers DINOv3 cache profiling.
- Checked the plan structure, current exporter references, formatting, and local links. This change documents the removal decision. Runtime tests apply when the removal is implemented.
