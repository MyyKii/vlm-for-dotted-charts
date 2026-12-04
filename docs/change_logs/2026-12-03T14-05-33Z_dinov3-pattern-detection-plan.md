# DINOv3 pattern detection experiment plan

- Added `docs/dinov3_pattern_detection_plan.md` to define a shared benchmark for Temporal Gap and Batching. It specifies the annotation and split prerequisites, a frozen DINOv3 with a supervised detection head, zero-shot Qwen3.5-9B, and an optional matched comparison of frozen image encoders.
- Checked Markdown formatting and local link targets. Ran the existing preparation, injection, and rendering CLIs on the tracked CSV fixture in a temporary directory. The full view exported both baseline and modified PNGs with their JSON sidecars.
- This change documents the experiment. No model weights were downloaded and no training, model inference, or full test suite was run. The local BPIC2012 exports can support a pilot, and a cross-process benchmark still requires independent data and verified visual annotations.
