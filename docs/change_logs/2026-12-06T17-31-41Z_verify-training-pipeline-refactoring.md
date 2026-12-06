# Verify the training pipeline refactoring

The comparison covers `src/training/*.py`, `src/evaluation/metrics.py`,
`scripts/run_chart_experiment.py`, the code cells of the review notebook, and
the extracted `src/rendering/review.py`. Counts include the entire extracted
review code. Notebook outputs and the Markdown cells are outside this scope.

| Metric | Baseline | Refactored |
| --- | ---: | ---: |
| Physical source lines | 2,416 | 2,439 |
| Nonblank and noncomment lines | 2,161 | 2,176 |
| Physical lines with cache logic subtracted | 2,389 | 2,388 |
| Nonblank and noncomment lines with cache logic subtracted | 2,135 | 2,126 |
| Function and method definitions | 90 | 91 |
| Maximum function length and `_train()` length | 182 | 140 |
| Mean function length | 21.98 | 21.29 |
| `_train()` Ruff C901 | 18 | 12 |
| Sum of Ruff C901 scores | 329 | 325 |
| Maximum control nesting | 5 | 4 |
| Observed DINOv3 training call depth | 8 | 8 |
| Observed Qwen training call depth | 9 | 8 |
| Stateful training loss closures | 1 | 0 |
| Physical regression test lines | 1,893 | 2,016 |
| Nonblank and noncomment regression test lines | 1,694 | 1,804 |

Function lengths and control nesting come from the Python AST. Ruff C901 uses
a reporting threshold of zero. Call depths count local training frames from
the ordinary DINOv3 and Qwen fixture training calls. DINOv3's image preparation
path loses one frame, while the chart loss still reaches the shared coordinate
mapping at depth eight. The refactor removes `encode_image()`, `loss()`,
and `user_messages()`. The added error-overlay function keeps image output
separate from scoring.

Measuring temporary runner copies with cache logic removed isolates the
structural change. The old cache accounts for 27 physical and 26 nonblank
and noncomment lines. The expanded cache accounts for 51 and 50 respectively.
The structural change saves one physical and nine nonblank and noncomment
lines. Including the expanded cache adds a net 23 physical lines.

## CPU benchmark

Three runs per configuration used two CPU threads, 12 synthetic `1024 × 512`
PNGs, one local three-layer DINOv3 checkpoint at `512 × 256` in FP32, seed
42, microbatches of two, two accumulation steps, and 18 optimizer steps.
Training time includes the first encoder pass. Total time also includes
dataset checks, model loading, and artifact publication.

| Metric | Baseline | Refactored, 0 MiB | Refactored, 64 MiB |
| --- | ---: | ---: | ---: |
| Median manifest loading and validation | 18.8 ms | 19.3 ms | 17.8 ms |
| Encoder forwards / chart visits | 36 / 72 | 36 / 72 | 6 / 12 |
| Median training time | 1.262 s | 1.259 s | 0.295 s |
| Median total training command time | 1.438 s | 1.401 s | 0.392 s |
| Training charts per second | 57.1 | 57.2 | 244.3 |
| Peak process RSS | 419.5 MiB | 440.3 MiB | 439.5 MiB |
| Cached tensors | 0 MiB | 0 MiB | 4.5 MiB |
| Median prediction time per chart | 17.5 ms | 16.4 ms | 16.0 ms |
| Median scoring time | 47.4 ms | 46.8 ms | 43.7 ms |

All three runs produced identical evaluation metrics. The cache-enabled
run's largest absolute loss difference from baseline was `6.7e-16`. CPU
results are from this fixture. Target-GPU latency, peak VRAM, and CUDA QLoRA
remain unmeasured because the host has no CUDA device.

## Checks

- The full offline suite collected 558 tests and reported 557 passes and one
  sandboxed loopback skip. The separate loopback-enabled DDP run passed all
  three tests, including two train workers with the cache enabled. Both
  runs reported the existing MLflow SQLAlchemy deprecation warning.
- The BPIC2012 pilot still has 20 verified charts and 18 fully resolved
  charts. The notebook reopened and saved a review on a temporary copy
  of the published pilot manifest.
- A baseline head and baseline predictions loaded through the refactored
  entry points and scored with identical metrics.
- Ruff lint and formatting, notebook validation, whitespace checks, and
  the current-source scan for retired names passed.
