# Correct run publication and overlays

Training rejects a nonfinite final validation loss before creating the run directory, checkpoint, or tracking data. Evaluation copies model settings, checkpoint, device, and seed from the saved prediction configuration and uses the scoring invocation's output path and overlay limit. The local and MLflow records carry the same provenance.

Error overlays reuse rows validated by the evaluator. Malformed rows draw ground truth only, and the overlay loop stops at the requested limit. Removed the follow-up model-family assignment and one validation call per error overlay in `training.runs`. A zero limit also skips building the overlay lookup. The 13 experiment source files went from 1,663 to 1,670 physical lines.

All 48 offline experiment tests passed. They cover retrying the same training path after a nonfinite loss, matching the local and tracked records, and comparing metrics and overlays for valid, empty, malformed, and shuffled predictions. Focused Ruff lint passed.
