# DINOv3 benchmark inputs and labels

- Expanded `docs/dinov3_pattern_detection_plan.md` with the initial time-window policy, a canonical chart annotation example, separate DINOv3 and Qwen inputs, and planning ranges for sample counts. The same saved chart and pixel annotations support both model paths.
- Parsed all three JSON examples, checked relative documentation links, and verified the example box conversions in both directions. The installed DINOv3 image processor produced a `[1, 3, 512, 1024]` tensor from a synthetic 2:1 image with the documented resize.
- The example records specify a proposed contract. The benchmark dataset and model adapters are still planned. No model checkpoints, model runs, training, or full test suite were required for this documentation change.
