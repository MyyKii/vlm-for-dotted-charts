# Project Instructions — Dotted Charts

## Research Scope

- Detect and localize temporal gaps and batching in Process Mining Dotted Charts.
- Compare Qwen-based VLMs with a frozen DINOv3 backbone and trainable CNN detection head.
- Evaluate visible patterns, not hypothetical operational root causes.
- Treat README.md as the architecture overview and the approved requirements as the specification of intended behavior.

## Architecture and Implementation

- Prefer direct, function-oriented implementations, simple dataclasses, and necessary framework classes.
- Use established libraries before implementing custom infrastructure.
- Keep data processing, rendering, review, models, and evaluation independently testable.
- Share domain contracts and genuinely common logic, not unnecessary model abstractions.
- Introduce modules, dependencies, configuration options, and persistent intermediate outputs only for concrete requirements.
- Keep reusable logic in src/dotted_charts/, not in notebooks or CLI scripts.

## Data and Annotation Contracts

- Preserve original event logs, event identities, additional attributes, and within-case ordering.
- Normalize timestamps to UTC; require explicit source timezones for naive timestamps.
- Reject invalid required values rather than silently modifying or dropping events.
- Process event logs in memory; use Parquet only when intermediate storage is needed.
- Ensure pattern annotations describe the final, visible chart after all injections.
- Use original PNG pixel coordinates, xyxy, with a top-left origin as the canonical bounding-box format.
- Keep model input images free of annotation overlays and ground-truth metadata.
- Store chart data in the private Hugging Face dataset and bind reviews to the corresponding image revision.
- Preserve confirmed negative charts and hard negatives. Use only fully resolved, approved samples for new training runs.

## Scientific Integrity and Experiments

- Separate train, validation, and test data by source-process groups.
- Never use test data for training, few-shot selection, prompt tuning, or checkpoint selection.
- Compare models using the same evaluation samples, annotation policy, and metrics.
- Record effective configurations, seeds, dataset revisions, model revisions, Git commits, and hardware.
- Preserve historical research artifacts and uncertainty in existing annotations.
- Use instance-level macro-F1 at IoU 0.50 for checkpoint selection on validation data.
- Support CUDA and Apple Silicon where verified; never silently change devices, precision, or quantization.
- Track experiments with Weights & Biases while keeping local results independently accessible.

### Python Coding Style

- Prefer modern, idiomatic Python and expressive standard-library utilities over verbose manual implementations.
- Use decorators, generators, context managers, comprehensions, dataclasses, closures, unpacking, `enumerate`, `zip`, lambda expressions and assignment expressions where they improve readability, correctness or efficiency.
- Use `*args` and `**kwargs` only where flexible signatures are justified; otherwise prefer explicit, typed parameters.
- Use `functools.cache` or `lru_cache` only for suitable deterministic computations with meaningful reuse and acceptable memory costs.
- Prefer vectorized Pandas, NumPy and PyTorch operations over manual loops where appropriate.
- Prefer direct functions and simple dataclasses over unnecessary class hierarchies and custom abstractions.
- Use modern Python type hints and built-in collection types.
- Prioritize readability, explicit control flow and maintainability over clever syntax or minimal line count. Never introduce language features solely to demonstrate their use.

## Testing and Documentation

- Test scientific behavior, data integrity, coordinate transformations, and split independence.
- Keep ordinary tests deterministic, offline, and CPU-compatible.
- Use real hardware smoke tests to verify training and backend compatibility.
- Use uv for dependency management and the configuration in pyproject.toml.
- Run relevant checks before completing an implementation stage:

  - uv run ruff format --check .
  - uv run ruff check .
  - uv run pytest

- Update affected usage documentation and experiment protocols when behavior changes.
- Document only verified functionality and distinguish untested capabilities.
- Keep datasets, credentials, model weights, and generated artifacts outside Git; small test fixtures are allowed.