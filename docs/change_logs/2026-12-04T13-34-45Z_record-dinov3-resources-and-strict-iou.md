# Record DINOv3 resources and stricter localization

The training runner records the effective batch size, backbone precision, training throughput, and hardware for each rank. CUDA peak memory uses PyTorch's allocated-byte high-water mark. DDP throughput uses the slowest rank. MLflow records throughput and the training batch parameters. The evaluator reports the primary instance-level results at IoU 0.5 and stricter results at IoU 0.75 from the same saved detections. Matching reuses the IoU matrix, and overlays use the primary threshold.

The CLI smoke ran validate, train, predict, and evaluate with a tiny local checkpoint at `2048 × 1024` on CPU. One bfloat16 optimizer update used microbatches of one and accumulated four charts in 4.47 s, or 0.90 charts/s. Evaluation scored all four stored predictions at both thresholds. The experiment guide includes the pinned ViT-L/16 command, the resource fields, and the `1536 × 768` fallback.

The focused suite reported 56 passes and one skip for sandboxed loopback. All three distributed tests passed with localhost access, including the two-worker resource record. Focused Ruff lint, format, and whitespace checks passed. ViT-L peak VRAM, GPU throughput, and the two-GPU NCCL smoke require a CUDA allocation and reviewed charts.

Final integration reported 538 passes, the same loopback skip, and the existing SQLAlchemy deprecation warning. Tracked and untracked whitespace checks passed. Repository-wide Ruff found existing lint and format issues in `notebooks/review_charts.ipynb`. Both checks passed for the other 124 files.
