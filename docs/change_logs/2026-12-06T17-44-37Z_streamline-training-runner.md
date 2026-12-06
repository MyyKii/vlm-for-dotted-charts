# Streamline the training runner

The runner stores transforms by sample ID and gathers those keys across DDP
ranks. Each model path configures its batch function once. Automatic cache
sizing checks repeated images only for eligible CPU runs. Empty caches
skip hash lookups, and feature size is read only when training can add an
entry. Rank workers snapshot training cache counters before validation.
Prediction keeps raw Qwen replies and image transforms, and error overlays
consume only as many error charts as the configured limit requires.

## Code measurements

The comparison covers `src/training/runs.py` in the workspace before and
after this change. Function lengths and control nesting come from the
Python AST. Cyclomatic complexity is the sum of Ruff C901 scores with a
zero reporting threshold. Call depth counts local training frames in the
offline DINOv3 and Qwen fixture runs.

| Metric | Before | After |
| --- | ---: | ---: |
| Physical lines | 690 | 683 |
| Nonblank and noncomment lines | 621 | 614 |
| Functions and methods | 22 | 22 |
| `_train()` lines | 140 | 136 |
| `predict()` lines | 59 | 54 |
| `evaluate_run()` lines | 48 | 48 |
| Aggregate C901 | 92 | 91 |
| Maximum control nesting | 4 | 4 |
| Observed DINOv3 and Qwen call depth | 8 | 8 |
| Stateful closures | 0 | 0 |

The 651-line reference predates multi-chart and GPU caching. The earlier
comparison attributed 24 additional physical lines to the expanded cache and
measured a CPU fixture speedup from 1.438 s to 0.392 s end to end. This change
retains the expanded cache and its per-rank counters.
[Pipeline benchmark](2026-12-06T17-31-41Z_verify-training-pipeline-refactoring.md)

## Runtime and communication

Five runs per configuration used the same local FP32 DINOv3 fixture, two CPU
threads, 12 charts at `512 × 256` model resolution, seed 42, microbatches of
two, two accumulation steps, and 18 optimizer steps. Total time includes
dataset checks, model loading, training, and publication.

| Measurement | 0 MiB before | 0 MiB after | 64 MiB before | 64 MiB after |
| --- | ---: | ---: | ---: | ---: |
| Median total training command time | 1.143 s | 1.155 s | 0.336 s | 0.334 s |
| Median training time | 1.083 s | 1.085 s | 0.275 s | 0.270 s |
| Charts per second | 66.5 | 66.4 | 261.9 | 266.8 |
| Encoder forwards / chart visits | 36 / 72 | 36 / 72 | 6 / 12 | 6 / 12 |
| Peak process RSS | 437.3 MiB | 433.5 MiB | 442.1 MiB | 442.8 MiB |

For both budgets, loss values, head tensors, transforms, prediction
contents apart from timing, and evaluation metrics matched exactly.
Timed differences were small. The serialized transform map for the 20
pilot charts shrank from 10,311 to 1,750 bytes. This measures the transform
portion of the DDP payload. DDP network time and peak VRAM were not
measured. The host has no CUDA device.

## Checks

- The full offline suite reported 557 passes and one loopback skip. The
  separate loopback-enabled DDP run passed all three tests, including the
  two-rank cache counters, artifact publication, and transform parity.
  The existing MLflow SQLAlchemy deprecation warning remains.
- Both pilot configs validated the same 20 charts, including the 18
  fully resolved reviews. Focused tests covered cache budgets, validation
  isolation, QLoRA target and gradient parity, invalid Qwen replies,
  evaluation identity, and optional tracking.
- Ruff lint, formatting, and whitespace checks passed.
