# Reusable dataset plan for DINOv3 and Qwen

- Reworked `docs/dinov3_pattern_detection_plan.md` around one versioned dataset manifest, common loader, and shared evaluator. The smoke test uses a subset of the training samples. Model selection and later training use the same contracts and entry points.
- Documented model-specific adapters that derive training targets from canonical pixel annotations. The Qwen chat example shows the same image and prompt for zero-shot and supervised use. The plan reserves an independent test after model selection and outlines how to retire the unused model adapter.
- Parsed the manifest and Qwen chat examples, verified the resized and normalized box examples against the source coordinates, and checked repository links and anchors. Model runs and code tests did not apply to this documentation change. Independent source groups and verified annotations are still needed for the planned benchmark.
