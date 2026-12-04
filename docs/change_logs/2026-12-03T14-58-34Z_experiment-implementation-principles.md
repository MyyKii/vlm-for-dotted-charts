# Experiment implementation principles

- Added implementation principles to `docs/dinov3_pattern_detection_plan.md`. The plan calls for reusable, individually invoked data-loading, training, inference, and evaluation entry points. Researchers set the run configuration, review predictions, compare runs in MLflow, and select the model.
- Clarified that the evaluator processes one model run at a time and that prediction artifacts and metric records support manual comparison. Feature caching is contingent on a measured encoder bottleneck. A Qwen QLoRA run belongs in the comparison when the question requires both systems to be trained.
- Checked the updated principles, the existing JSON examples, and the repository links. This was a review of the plan. Runtime tests and model runs did not apply.
