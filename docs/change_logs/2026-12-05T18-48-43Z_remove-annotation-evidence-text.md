# Remove annotation evidence text

The notebook reviews class, visibility, and box coordinates before whole-chart confirmation. Saved instances contain `instance_id`, `label`, `visibility`, and `bbox_xyxy`. The loader ignores legacy `evidence` values, and visible instances still require a valid box. Qwen trains on labels and boxes and rejects `explanations: true` before model loading. That option remains available for prediction.

The affected production modules lost 38 lines. The focused checks reported 73 passes and one skip. The full offline suite reported 558 passes and one skip for the existing distributed test that requires loopback. Ruff lint, format, and whitespace checks passed. The existing BPIC2012 smoke manifest loaded with legacy fields, and re-saving a review on a temporary copy produced only the four annotation fields.
