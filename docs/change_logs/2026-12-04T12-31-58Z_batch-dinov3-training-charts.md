# Batch DINOv3 training charts

`RunConfig.microbatch_size` defaults to one. DINOv3 stacks normalized charts for one encoder forward per microbatch and averages FP32 chart losses using each chart's own boxes and transform. Training shuffles by seed and drops each incomplete tail. Validation includes its final partial batch and weights the loss by chart count. The existing bounded CPU feature cache applies to one-chart microbatches.

All 53 offline experiment tests passed. The CLI smoke test observed eight two-chart encoder calls across four optimizer steps with gradient accumulation. The tiny model test checked loss against the individual charts, altered the second chart's targets, and verified that gradients reached only the trainable head. Focused Ruff lint and whitespace checks passed.
