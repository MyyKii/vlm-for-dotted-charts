# Simplify model runner paths

The runner selects a concrete DINOv3 or Qwen batch function during setup.
Both models use `_train_steps()` for gradient accumulation and optimization.
DINOv3 uses the same feature path for every batch size. Its model setup and
metadata are shared between training and prediction. Qwen uses the existing
processor directly for prompts and keeps the raw reply before parsing.

The refactoring removes the stateful loss closure and the redundant DINOv3
image-to-loss wrappers. `_train()` shrinks from 182 to 141 lines and its
Ruff C901 score falls from 18 to 10. The experiment tests reported 57 passes,
one loopback-dependent DDP skip, and the existing MLflow warning.
