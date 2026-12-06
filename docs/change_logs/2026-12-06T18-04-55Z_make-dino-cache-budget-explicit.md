# Make the DINOv3 cache budget explicit

`dino_feature_cache_mib` is a nonnegative integer and defaults to zero.
The 20-step CPU pilot explicitly uses zero and selects 20 verified charts
with 20 distinct PNG hashes. A budget of 64 MiB restores caching for CPU
configs that previously relied on the automatic budget. The budget limits
feature tensors in host RAM per rank.

The runner computes per-rank, global, and effective batch sizes once. Rank
zero gathers transforms and training-only counters before validation. Its
record uses the slowest rank's training time and completed optimizer steps
for throughput. Rank zero records its peak CUDA allocation after optional
validation. The tests verify that MLflow receives the recorded batch sizes,
rank count, elapsed time, and throughput. The existing overlay tests cover
both zero and positive limits.

| `src/training/runs.py` metric | Before | After |
| --- | ---: | ---: |
| Physical lines | 683 | 676 |
| Nonblank and noncomment lines | 614 | 606 |
| `_train()` lines | 136 | 131 |
| `_train()` Ruff C901 | 12 | 11 |
| Sum of Ruff C901 scores | 91 | 90 |
| `_train()` maximum control nesting | 2 | 2 |
| Function and method definitions | 22 | 22 |

## Verification

- The offline suite collected 565 tests and reported 564 passes and one
  sandboxed loopback skip. The loopback-enabled run passed all three DDP
  tests separately. Its two-rank run matched single-device losses, head
  weights, and transforms across charts with different dimensions. It
  stayed within the budget per rank and published once.
- Focused tests passed for omitted, zero, positive, and invalid budgets,
  insufficient storage, nonfinite training losses and gradients, and
  nonfinite validation. The pilot config validated with 18 fully resolved
  charts.
- Ruff and whitespace checks passed. The existing MLflow SQLAlchemy
  deprecation warning remains.

## CPU timing

Five runs per setting used the same local FP32 DINOv3 fixture, two CPU
threads, 12 charts at `512 × 256` model resolution, seed 42, and 20 steps
of one chart each. The fixture revisits charts and exercises caching.
Process RSS is the high-water mark, including model and runtime allocations.

| Measurement | Previous default | Current default | Previous explicit 64 MiB | Current explicit 64 MiB |
| --- | ---: | ---: | ---: | ---: |
| Encoder forwards / chart visits | 12 / 12 | 20 / 20 | 12 / 12 | 12 / 12 |
| Median total training command time | 0.274 s | 0.388 s | 0.284 s | 0.310 s |
| Median training time | 0.213 s | 0.329 s | 0.214 s | 0.219 s |
| Peak process RSS | 417.3 MiB | 407.0 MiB | 416.1 MiB | 415.2 MiB |
| Cached tensors | 4.5 MiB | 0 MiB | 4.5 MiB | 4.5 MiB |

Losses, head tensors, transforms, and evaluation metrics matched exactly in
all four cases. With the same explicit budget, the optimizer loop took
approximately 225 ms in both profiled repetitions. This host has no CUDA
device for measuring synchronization cost or peak VRAM per GPU rank.
