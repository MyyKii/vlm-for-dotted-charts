# Simplify rendering and baseline loading

- Baseline recovery delegates both provenance checks to the Phase-1 storage loader and uses the Phase-2 selection IDs and fingerprint directly. The sidecar is read once beside the recorded path. A missing Parquet still permits a modified-only view before sidecar validation.
- Full fallback views compute each time bound once. View validation preserves sequential filtering, half-open windows, and reference case order.
- A paired export builds the variant, injection, view, and fixed style metadata once. Existing chart paths, including dangling symlinks, block publication. Export rollback still removes partially published pairs.
- Proposals skip unsupported patterns before traversing their regions. Gap context uses timestamp extrema, batching still uses resolved event IDs, and scalar geometry calls Matplotlib directly for a matching epoch. Candidate overlays for an instant now pass one x-coordinate per selected row, fixing a Matplotlib error for batching overlays across several rows.
- Review saves compare the ordered cohort by its immutable sample fields. Locking, validation, atomic replacement, and retention of proposals in the draft are covered by regression tests. The rendering guide documents the corresponding behavior.

## Code measurements

The baseline was commit `46670df`. Physical lines include blank lines, comments,
and docstrings. Net lines exclude them. Function lengths count from the
definition through its final line and exclude decorators. Nesting counts
control-flow blocks with `elif` at the same level as its `if`. C901 values come
from Ruff 0.17.4 with the threshold set to zero.

| Metric | Before | After |
| --- | ---: | ---: |
| Physical lines in `src/rendering` | 1,360 | 1,347 |
| Physical lines including `storage.py` | 1,543 | 1,541 |
| Net lines in `src/rendering` | 1,154 | 1,143 |
| Net lines including `storage.py` | 1,303 | 1,302 |
| Rendering functions and methods | 49 | 48 |
| Functions and methods including `storage.py` | 55 | 54 |
| Rendering maximum function length | 74 | 82 |
| Rendering mean function length | 20.92 | 21.12 |
| Maximum rendering nesting | 4 | 4 |
| Maximum C901 including `storage.py` | 11 | 11 |
| New modules and classes | 0 | 0 |

| Changed function | Lines before → after | C901 before → after |
| --- | ---: | ---: |
| `load_processed_event_log` | 25 → 36 | 8 → 11 |
| `_recover_baseline` | 34 → 20 | 8 → 4 |
| `ViewSpec.__post_init__` | 30 → 31 | 11 → 11 |
| `_full_time_bounds` | 10 → 13 | 2 → 3 |
| `select_view` | 47 → 49 | 8 → 9 |
| `variant_reference` | 25 → 26 | 3 → 3 |
| `injection_metadata` | 10 → 11 | 1 → 1 |
| `_view_metadata` | 19 → 18 | 1 → 1 |
| `_style_metadata` | 28 → removed | 1 → removed |
| `_chart_metadata` | 44 → 41 | 1 → 1 |
| `export_charts` | 54 → 82 | 8 → 8 |
| `_case_row_indices` | 2 → 2 | 1 → 1 |
| `time_to_axis_coordinates` | 4 → 7 | 2 → 2 |
| `_time_to_saved_axis_coordinate` | 13 → 13 | 3 → 3 |
| `data_to_pixel` | 23 → 23 | 2 → 2 |
| `_restore_saved_view` | 26 → 26 | 3 → 3 |
| `_temporal_gap_box` | 22 → 22 | 5 → 5 |
| `_batching_box` | 35 → 35 | 4 → 4 |
| `chart_proposals` | 42 → 40 | 9 → 9 |
| `_pixels_to_inches` | 4 → 4 | 1 → 1 |
| `_evenly_spaced_indices` | 5 → 5 | 2 → 2 |
| `_configure_time_axis` | 19 → 19 | 2 → 2 |
| `_draw_chart` | 74 → 75 | 6 → 6 |
| `_scatter_events` | 21 → 21 | 2 → 2 |
| `_draw_candidate_regions` | 35 → 33 | 8 → 6 |
| `_find_draft_sample_index` | 5 → 5 | 2 → 2 |
| `prepare_review` | 23 → 23 | 3 → 3 |
| `save_review` | 52 → 51 | 5 → 5 |

The export entry point now holds the shared metadata. Together, the entry
point and its chart and style metadata builders went from 126 to 123 lines.
Baseline recovery nesting fell from 2 to 1, and ViewSpec validation nesting
fell from 3 to 2. RenderStyle validation already shared its dimension checks
and retains its existing rules.

## Runtime and artifact checks

Both revisions used the same saved gap, batching, and control fixtures from
`tests/rendering/conftest.py` on macOS arm64 with Python 3.11.13, Matplotlib
3.11.2, pandas 3.1.1, NumPy 2.4.6, PyArrow 26.0.1, and Pillow 13.0.0.
Each timing is the median of five passes over eight scenarios covering full,
focused, filtered, clipped, exact-boundary, and fallback views at 641 × 383 px.

| Timed work | Before | After |
| --- | ---: | ---: |
| In-memory rendering | 274.3 ms | 277.6 ms |
| PNG and sidecar export | 366.5 ms | 368.7 ms |
| Proposal generation from saved sidecars | 111.0 ms | 111.2 ms |

Profiling Python frames within `rendering`, including comprehensions, gave a
maximum of seven frames in both revisions. The scalar gap coordinate path
went from five to four frames. The small-fixture timings show no material
runtime improvement. Instrumented tests confirm one sidecar read per baseline
recovery and one calculation each of variant, injection, and view metadata
per paired export.

Across the eight scenarios, all 29 file paths and their bytes matched. This
covered 13 PNGs, 13 sidecars with chart and view IDs, seven generated proposals
with their boxes and flags, and the draft and published review manifests.
The multi-row inspection overlay fix has a separate regression test because
the baseline revision raised an error for that case.

## Verification

- Focused rendering and storage tests passed (104 tests).
- The full offline suite passed 572 tests with one CPU-DDP test skipped due to
  sandboxed loopback. The distributed test file passed all three tests with
  loopback enabled, covering all 573 distinct tests across the two runs.
- `ruff check .`, `ruff format --check .`, and `git diff --check` passed. MLflow
  emitted its existing SQLAlchemy deprecation warning.
