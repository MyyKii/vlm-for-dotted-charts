# Configure DINOv3 backbone precision

`DinoConfig.backbone_dtype` supports float32, float16, and bfloat16. The loader checks the selected device before opening the checkpoint. Image normalization, the detection head, and loss stay in FP32. Training and prediction records include the backbone dtype and effective device. CUDA indices refer to the launcher's visible allocation. A DINOv3 head remains portable across devices and backbone precisions for the same base checkpoint.

All 52 offline experiment tests passed. The tiny CPU encoder ran at all three precisions. The CLI test trained in bfloat16 and used the saved head for float32 prediction. An unsupported CUDA bfloat16 test verified the selected GPU index and early rejection. Focused Ruff lint and whitespace checks passed. The local runtime has no CUDA device.
