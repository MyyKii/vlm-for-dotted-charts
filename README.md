# VLM-Based Visual Pattern Detection in Dotted Charts

**LMU Munich · Winter Semester 2026/27 · Research project (work in progress)**

This project investigates how reliably vision-language models (VLMs) and visual detection models can identify and localize process patterns in Dotted Charts.

## Research Goal

Event logs record activities, timestamps, and case identifiers. A Dotted Chart visualizes these events as colored points, with time on the horizontal axis and cases on the vertical axis.

Review and evaluation cover five pattern classes.

- **Temporal Gap:** An unusually empty time interval between visible events.
- **Batching:** A concentration of events from multiple cases around the same time.
- **Cluster:** A compact, connected two-dimensional concentration of visible events is denser than the surrounding and overall plot. Injected clusters have provisional boxes. Reviewers add annotations for naturally occurring clusters.
- **Outlier:** A delayed final event is unusually isolated from the visible point distribution in chart pixels.
- **Workload Change:** A visible, sufficiently strong and sustained increase or decrease in the local case arrival rate, measured at the actual first events. The change can be abrupt or gradual.

We compare Qwen-based vision-language models with a DINOv3-based object detector. The immediate objective is visual pattern detection and bounding-box localization. Natural-language explanations and causal process analysis are outside the current implementation scope.

## Research Pipeline

```mermaid
flowchart TD
    A["Event logs (CSV / XES / XES.GZ)"] --> B["Loading and preprocessing"]
    B --> C["Pattern injection"]
    C --> D["Chart rendering and annotation proposals"]
    D --> LOCAL["Local dataset"]
    LOCAL -->|Explicit upload| E["Private Hugging Face dataset"]
    E --> F["Local Gradio review"]
    F --> LABELS["Git reviews"]
    E --> G["Derive reviewed samples"]
    LABELS --> G
    G --> S["Train"]
    G --> V["Validation"]
    G --> T["Held-out test"]
    S --> H["Frozen DINOv3 + CNN head"]
    S --> I["Qwen: LoRA / QLoRA"]
    V -.->|Checkpoint selection| H
    V -.->|Checkpoint selection| I
    H --> J["Inference and saved predictions"]
    I --> J
    Q["Qwen: zero-shot / few-shot"] --> J
    S -.->|Few-shot examples from train only| Q
    T -->|Images only| J
    T -->|Reviewed ground truth| K["Shared evaluation"]
    J --> K
    H -.-> L["Weights & Biases"]
    I -.-> L
    J -.-> L
    K --> L
```

## Data Generation and Review

### Event Logs and Pattern Injection

CSV, XES and XES.GZ event logs are loaded locally or downloaded via HTTP(S). Pandas and PM4Py are used for in-memory processing, preserving event identities, additional attributes and deterministic ordering. Timestamps are normalized to UTC; timezone-naive timestamps require an explicit source timezone. Invalid required values are rejected rather than silently dropped. Parquet export is optional. Original source files and compressed archives remain unchanged.

After `uv sync`, run Python with `uv run python` to use the event-log functions:

```python
from dotted_charts.data.event_logs import load_event_log, write_event_log_parquet

log = load_event_log(
    "data/events.csv",
    source_group="order-fulfillment",
    columns={"case_id": "case", "activity": "action", "timestamp": "recorded_at"},
    source_timezone="Europe/Berlin",
)
write_event_log_parquet(log.events, "data/events.parquet")  # Optional
```

CSV uses UTF-8 and comma-separated fields. Event timestamps use ISO 8601 date and time values. The `columns` mapping uses canonical names as keys and source field names as values. For standard XES, the loader uses the trace `concept:name` for `case_id`, the event `concept:name` for `activity`, and `time:timestamp` for `timestamp`. Trace attributes are prefixed with `case:` for explicit mappings. Supported XES attributes include strings, IDs, dates, integers, floats, booleans and lists. Additional date attributes retain their original text. Unsupported structures and malformed attributes fail with an error identifying the affected element or key. An otherwise valid leaf with a missing or empty key in optional log metadata is skipped with a warning and its XML line number.

The table contains `case_id`, `activity`, `timestamp`, `event_id`, and `source_row`, followed by additional attributes. `source_row` is the zero-based event position before sorting. The loader uses a supplied `event_id` or XES `identity:id` when present. Otherwise it derives IDs from `source_row`. The result also records the source reference, SHA-256 of the original file, source-process group, and effective mapping and timezone.

For a URL, pass `download_to` with a new `.csv`, `.xes`, or `.xes.gz` path in an existing directory. Downloads require a valid `Content-Length` and receipt of the full declared body. The loader rejects responses with `Transfer-Encoding`, including `chunked`. The source appears at the destination after streaming and validation succeed.

Optional Parquet export supports the attribute types PyArrow can represent natively. An unsupported attribute fails the export and leaves the destination uncreated. Use `pandas.read_parquet(path, dtype_backend="pyarrow")` when reading nullable integer attributes to preserve their integer values.

Temporal gaps are introduced by shifting events after a selected cutoff. Batches are created by synchronizing eligible events across distinct cases while preserving within-case order. Workload-only recipes can have several workload changes. The other four classes can be combined in a separate recipe.

Run injections on a normalized event table with an ordered recipe:

```python
from dotted_charts.data.patterns import Batching, TemporalGap, inject_patterns

result = inject_patterns(
    log.events,
    [TemporalGap(duration="15min"), Batching(size=8, min_size=3, jitter="30s")],
    seed=42,
)
```

Omitting case selection uses all cases. Set `case_ids` for an explicit selection or `case_count` for a seeded sample of complete cases. Use `case_start_window=[start, end]` to limit either selection to original case starts in that half-open interval. Use `case_event_window=[start, end]` to select cases that have at least one original event in that half-open interval, including cases already in progress. Both filters apply before sampling and intersect when used together. Without a count or explicit IDs, all eligible cases are used. An empty recipe produces a control pair. Use timezone-aware timestamps for manual `cutoff` and `center` values. Automatic batch centers are sampled uniformly over the representable times that yield the best attainable batch size up to the requested size, within the current selected time range. Each batch moves at most one event per case and preserves each case's first event. A positive `max_shift` caps the distance from the timestamp immediately before that batch step. A half-open `injection_window` applies to source events, destinations and the center. A manual center must satisfy the same configured bounds. A step fails if it cannot reach the requested minimum within those limits. A batch requires at least two cases, and zero jitter puts all moved events exactly at the center.

`result.original` and `result.modified` can be used as a pair. `result.regions` contains final UTC regions and relevant event IDs. Gap intervals are half-open. Batch intervals span the actual final members and can have equal endpoints. Batches with identical final event IDs and time bounds share one region with all contributing step numbers. A recipe step that cannot be applied raises an error. A later injection can invalidate an earlier pattern, which is reported in `result.invalidated` by its one-based step number and reason. The effective recipe, seed, and selected case IDs support replay. To export the modified table, call `write_event_log_parquet(result.modified, path)`.

### Chart Rendering

- Default resolution: **2400 × 1200 pixels**, configurable.
- Full charts and selectable time windows.
- Consistent axes, case ordering and activity colors within chart pairs.
- UTC time axis and neutral case numbers.
- Automatic pattern bounding boxes in original PNG pixel coordinates.
- Optional natural-gap proposals, with a configurable minimum duration of 30 minutes.

Model input images remain free of annotation overlays. Overlays are generated separately for review and qualitative evaluation.

Render the result of pattern injection directly in memory:

```python
from dotted_charts.rendering.charts import render_chart_pair

original_chart, modified_chart = render_chart_pair(
    result.original,
    result.modified,
    regions=result.regions,
    natural_gaps=True,
    natural_outlier_min_distance_ratio=2.5,
)
```

Each result contains clean PNG bytes in `.png` and unconfirmed annotations in `.proposals`. With a timezone-aware rendering `window=(start, end)`, both charts use the same compact case rows. A row is included if a marker is visible in either chart, including a marker clipped at the plot edge. Rows are numbered consecutively and ordered from the earliest original case start at the bottom to the latest at the top. Use `ChartStyle` to set the pixel dimensions, marker diameter in points, alpha, or activity palette. The default color scale is shared within the pair and can reuse colors for large activity sets.

Proposal boxes use original PNG pixels with the top-left origin and exclusive right and bottom edges. A gap with only one visible flank can retain a flagged box. A batch needs visible contributing markers from at least two cases. Every outlier box is centered on its marker and spans two marker diameters in both dimensions before clipping to the plot. Outlier placement and annotation use Agg to test clipped markers for raster coverage. Proposals without enough visible evidence can carry a reason and no box. Coincident markers are considered geometrically visible. `draw_overlay(png, proposals)` in `dotted_charts.rendering.annotations` returns a separate image for inspection.

A cluster proposal encloses the radii of the visible injected markers that still form the cluster after all recipe steps. Reviewers can extend the box to include nearby natural points that visually belong to the same cluster.

Automatic proposals are off by default. When enabled, detection runs on original, modified and control charts. On modified charts, regions from the final event log are validated and boxed before detection. Enable temporal-gap detection with `natural_gaps: true`. The `natural_gap_min` threshold defaults to 30 minutes and applies to consecutive visible timestamps. A boxed injected gap takes precedence when its empty interval is part of the same detected gap.

Set `natural_outlier_min_distance_ratio` to a finite value greater than 1 to enable natural outliers in original, modified and control charts. The reference `d_ref = max(P95, marker_diameter_px)` uses the 95th percentile of nearest-neighbor distances among the other visible events. A proposal requires `d_NN >= max(r * d_ref, 0.05 * min(W, H))`, where `r` is the configured ratio and `W` and `H` are the plot dimensions in pixels. The fixed 5% clearance uses the plot area inside the axes. Generation provenance records the effective ratio and plot fraction. Visible injected outliers contribute to the reference and already have their own proposals. Both heuristics produce unconfirmed suggestions for review.

### Human-in-the-loop Review

Run the local Gradio dashboard from your Git checkout. It uses `git config user.name` for the reviewer name. Pull the latest Git reviews before starting. The dashboard pins the current Hugging Face commit, loads the chart and split metadata, and fetches each group's images through the Hub cache as you open it.

```sh
uv run python -m dotted_charts.review.app
```

Set the shared private repository in `configs/huggingface.json` or pass `--repo owner/dataset`. Use your individual Hugging Face account or token with read access. For offline review, use `--revision "$HF_COMMIT" --offline` with the required metadata and images already cached and a review file for that snapshot.

For local development, run `uv run python -m dotted_charts.review.app --dataset datasets/local-batch`. It saves to `datasets/local-batch/reviews.jsonl` by default. `--reviews PATH` overrides the review file for either source. Use a separate review file when testing against a different HF repository.

Open `http://127.0.0.1:7860`. The dashboard starts with the first open chart pair. Original and Modified each have an editor and a decision. A control chart uses one editor. Use the wheel or trackpad to zoom at the cursor and drag free space to pan. Zoom and pan can be linked. Each editor has its own view reset, box visibility toggle and annotation undo history.

Choose an annotation in **Pattern** to display its box. The menu shows its origin as **Injected**, **Detected**, or **Manual**. Editing the annotation keeps its origin. With no selection, the chart shows no boxes. The eye button toggles the selected box for that chart. Choose **Neues Pattern** and drag inside the chart to add a box. Escape cancels the gesture. Drag an existing box or its handles, or edit its pixel coordinates. Colors identify classes. A solid line means visible, a dashed line means partly visible and a dotted line marks a hard negative. Remove false or invisible proposals. Recheck ambiguous patterns or exclude the chart if removing them would create a false negative.

Choose **Approve** or **Exclude** for each chart. **Save and continue** saves the whole group once every chart has a decision. Navigation leaves the saved file untouched and asks before discarding a changed draft. Saved reviews can be edited. Annotation changes reopen that chart's decision. A saved approval with no positive boxes is a valid negative sample, and an excluded partner does not affect a saved approval.

The scientific review file is `reviews/reviews.jsonl`. Inspect its diff and share it through regular Git commits and pushes. If someone changed the displayed group on disk, reopen it before saving. Resolve Git conflicts as a team. Review decisions remain valid when new charts are uploaded because chart IDs and image hashes stay fixed.

### Generate a Dataset

Save a JSON configuration for your dataset. The generator records the current checkout's `git_commit` and `git_dirty` in the provenance. If the working tree is dirty, retain the exact code changes separately for replay.

```json
{
  "sources": {
    "orders": {"source": "../data/orders.xes.gz", "source_group": "order-process"},
    "support": {"source": "../data/support.csv", "source_group": "support-process",
                "source_timezone": "Europe/Berlin"}
  },
  "jobs": [
    {
      "source_ref": "orders",
      "generation_id": "orders-patterns",
      "seed": 42,
      "case_count": 40,
      "case_event_window": ["2025-01-01T00:00:00Z", "2025-01-08T00:00:00Z"],
      "window": ["2025-01-01T00:00:00Z", "2025-01-08T00:00:00Z"],
      "recipe": [
        {"kind": "temporal_gap", "duration": "30min", "cutoff": "2025-01-03T10:00:00Z"},
        {"kind": "batching", "size": 6, "min_size": 2, "jitter": "5s", "max_shift": "1h",
         "injection_window": ["2025-01-03T10:30:00Z", "2025-01-04T00:00:00Z"]}
      ],
      "style": {"width": 2400, "height": 1200, "marker_diameter_pt": 3.0}
    },
    {
      "source_ref": "support",
      "generation_id": "support-control",
      "seed": 42,
      "case_count": 20,
      "natural_gaps": true,
      "natural_gap_min": "45min",
      "natural_outlier_min_distance_ratio": 2.5
    }
  ],
  "splits": {"order-process": "train", "support-process": "test"}
}
```

- Sources accept `columns`, `source_timezone` and `download_to` as in `load_event_log()`. Relative source and download paths are resolved from the JSON directory.
- Jobs accept `case_ids` or `case_count`, optional `case_start_window` and `case_event_window` for selection, a separate `window` for rendering, and `style` fields `width`, `height`, `marker_diameter_pt`, `alpha` and `palette`. Use `load_config_ref` with custom source-column mappings. Use two timezone-aware ISO 8601 strings for each time window. Omit `window` to render the full chart.
- The recipe is applied in order. A gap accepts `duration`, optional `cutoff` and optional half-open `injection_window`; batching accepts `size`, `min_size`, optional `jitter`, `center`, `max_shift` and `injection_window`. An empty or omitted recipe produces one control. Choose case counts and pattern parameters that the source log can support.
- A cluster recipe step can specify optional positive integers, for example `{"kind": "cluster", "min_points": 30, "min_cases": 8}`. The seed determines which nearby case rows contribute and where their events move in the chart. The step preserves each current case start and the event order, and can move events into view from either side of the window. Cluster size and shape vary with the plot geometry, marker size and background density. The density-based minimum starts at seven visually distinguishable points and increases in denser plots. `min_points` can raise that minimum, and `min_cases` sets a lower bound on the number of distinct cases in the visible cluster. Provenance records the supplied bounds. The step raises an error if it cannot construct a valid cluster. The final chart proposes the cluster only if it still meets the bounds and visual quality criteria after all injections.
- The effective cluster step records the zero-based source event position and UTC target for each move, with a shared timestamp unit. Replay uses the existing source checksum, selection settings, seed, chart window and style.
- An outlier accepts `min_distance_ratio` (finite and greater than 1), a positive `offset`, and an optional half-open `injection_window` for the source and destination. The search moves one visible last event forward on its case row, maximizing its distance to the nearest other visible event over the pixel-spaced targets. The reference for each candidate is the 95th percentile of nearest-neighbor distances among the other visible events, with a floor of one marker diameter. Internal placement, fallback and final validation all use this same score in their respective chart geometry. If the internal search fails, the target is the last visible timestamp plus `offset`. The fallback must meet the isolation threshold and stay inside any explicit chart window. Automatic chart bounds grow together for both images. Final regions are checked in the final chart.
- For outliers, the effective recipe records the zero-based source event position, target UTC timestamp, timestamp unit and placement method. Replay uses the source checksum, selection settings, seed, chart window and style. Generate new recipes with the current outlier fields.

The [cluster validation recipe](configs/datasets/cluster_test.json) uses the local BPIC2012 log and its train split. It generates four seeds for each of the 6 h, 24 h and 72 h views.

Outlier recipe entry:

```json
[
  {"kind": "outlier", "min_distance_ratio": 1.5, "offset": "2h",
   "injection_window": ["2025-01-03T09:00:00Z", "2025-01-03T17:00:00Z"]}
]
```

```sh
mkdir -p datasets
uv run python scripts/generate_dataset.py --config configs/dataset.json --output datasets/local-batch
```

Generation writes a local batch of charts, proposed annotations and provenance. Upload is a separate command for the person with write access to the initialized private repository.

```sh
uv run python scripts/upload_dataset.py --dataset datasets/local-batch
```

Use `--repo owner/dataset` to override the repository in `configs/huggingface.json`. Upload skips identical entries, rejects collisions and changes to existing splits, and checks for leakage across the combined chart population. New images and the updated manifests go into one native HF commit. If the parent has changed, upload aborts. The command prints the HF commit SHA.

#### Workload Change

Use a contiguous sequence of cases in their original timestamp and case-ID order. For a workload recipe, `case_count` selects a contiguous block using the seed. A step takes `direction` (`increase` or `decrease`) and an optional `start_index`. Indices are zero-based. The first changed gap leads into the start index. For a temporary change, set an exclusive `end_index` or a `length`. Subsequent cases keep the cumulative offset and resume the original gaps. With neither field, scaling continues to the end of the sequence. Omit `start_index` to select a suitable position using the seed. Set `rate_factor` greater than 1, or sample it from `rate_factor_range` (default `[2.5, 5.0]`).

Set `natural_workload_changes: true` to propose natural changes on original, modified and control charts. Direct calls to `render_chart_pair()` with a preselected subset can pass the case order of the full source as `source_case_order`. Both sources use the same job-level `workload_criteria`. The defaults are `window_size: 10` per side, `min_rate_ratio: 2.0`, `max_normalized_residual: 0.15`, `min_angle_difference_deg: 15.0`, `min_horizontal_diameters: 2.0` and `min_vertical_diameters: 2.0`. Theil–Sen estimates on the inner and outer halves each have to confirm the direction and ratio. All starts must contribute ink to the actual raster. Boxes enclose both sets of starts with marker padding. Use manual `partial` review for an unmistakable cropped transition.

Natural proposals are grouped by rate evidence along the case sequence. An invalid position can still belong to a group if the rate evidence continues in the same direction. Opposite directions stay separate. Two changes in the same direction stay separate when the inner windows resolve a stable intermediate rate. The valid position nearest the intersection of its two fitted trends represents the group. A confirmed injection for the same transition keeps its own box and provenance.

The window size limits which changes can be proposed. A gradual change can pass the same contrast test as an abrupt change, but a slower change may lack enough contrast within the chosen windows. If the middle regime is too short, a temporary change can appear as one proposal or be missed. Use the recall-oriented proposals as a starting point for manual review. Ordinary fluctuations, isolated interruptions and brief batches alone do not qualify.

The effective recipe records the resolved indices, direction, factor and timestamp resolution. Together with the pinned source and case selection, these determine the complete-case offsets. The recorded rates are measured in cases per second from the final timestamps. Use the job's recorded criteria for replay.

Set `workload_criteria` on a generation job alongside `recipe` and `natural_workload_changes`. The following are three alternative job fragments. Each value sets the number of case starts **per side** for injection, final validation, automatic detection, and the box.

```json
{"workload_criteria": {"window_size": 10}}
```

```json
{"workload_criteria": {"window_size": 20}}
```

```json
{"workload_criteria": {"window_size": 30}}
```

The [workload development config](configs/datasets/workload_test.json) creates nine charts from the local BPIC2012 log. It covers sustained and temporary increases and decreases, plus a natural control.

```sh
uv run python scripts/generate_dataset.py --config configs/datasets/workload_test.json --output datasets/workload_test
uv run python -m dotted_charts.review.app --dataset datasets/workload_test
```

### Dataset Storage

A generated batch and the shared private Hugging Face dataset use the same structure:

```text
images/
charts.jsonl
splits.json
README.md
```

`generate_charts` takes the loaded `EventLog`, an approved source alias, the code commit, and the generation parameters. Pass its results to `write_dataset` with fixed source-group splits. `charts.jsonl` has one record per pair or individual control. Its provenance contains zero-based case positions in the full log's sorted case IDs. Replay uses the original source verified by its SHA-256, the stored positions, and the effective recipe. Restore explicit timestamp units with `Timestamp.as_unit()` when recreating the effective cutoffs or centers. For custom source columns, keep the exact load configuration in an authorized location and supply its stable reference as `load_config_ref`. The provenance retains fully invisible injections, which are omitted from annotation proposals.

Upload checks PNG integrity, dimensions, the proposals and the generation metadata. Each chart carries a hash of the PNG bytes and a separate hash of the decoded RGB pixels and raster dimensions. The RGB hash detects identical images across splits even if their PNG encodings differ. On later uploads the existing chart metadata suffices for this check.

GitHub stores the shared scientific labels in `reviews/reviews.jsonl` alongside code, configurations, documentation and small non-sensitive test fixtures. Keep raw logs, datasets, credentials, weights and generated artifacts outside Git. Only publish data authorized for the destination.

Generate the scientific dataset from scratch and review every approved chart for all five classes.

## Model Approaches

| | DINOv3 | Qwen |
|---|---|---|
| Approach | Frozen visual backbone with trainable CNN detection head | Vision-language model with structured JSON predictions |
| Model | Configurable DINOv3 backbone | Qwen3.8-27B baseline, Qwen3.5-9B for development |
| Training | Focal Loss and Smooth L1 regression | LoRA or 4-bit QLoRA (NF4 on the CUDA baseline) |
| Image input | Prefer 2400 × 1200 pixels | Original image, configurable pixel budget of 2,880,000 by default |
| Inference | Class scores and bounding boxes | Pattern labels and normalized bounding boxes |

DINOv3 computes features at runtime. DI-05 defines the follow-up to measure extraction time in a short baseline and add the SSD cache before CNN-head hyperparameter studies. Qwen experiments include zero-shot, few-shot, fine-tuned and matched adapter-off control conditions. The Apple Silicon route uses MLX-VLM. The CUDA route uses Transformers, PEFT and TRL with bitsandbytes for NF4.

Both approaches use the same confirmed samples and return predictions in original PNG pixel coordinates, with the origin at the top left and boxes represented as `[x_min, y_min, x_max, y_max]`. Qwen grounding coordinates on the 0–1000 scale are converted back to original pixels using the effective image transformation.

### Shared Samples and Predictions

Use `load_data_references(path)` from `dotted_charts.data.samples` to read the experiment's JSON configuration. Its `data` object maps each used split (`train`, `validation` or `test`) to an object containing `hf_commit` and `review_commit` with full commit SHAs. The HF repository comes from the shared configuration or the explicit `repo_id` override. The split references can evolve independently. Fix the validation references before systematic model optimization and the test references before final comparisons.

Call `load_experiment_split(reference, split=..., checkout=Path("."))` for each selected split. It reads metadata from the pinned HF commit and `reviews/reviews.jsonl` from the pinned Git commit. Current data references reject unknown review IDs. To use an older population with a newer label commit, set `"historical": true` on that split reference. The loader logs how many review IDs were absent from the population and skips them. An image hash mismatch for a known chart is always an error.

Train can use confirmed samples while other charts are under review. Validation and test require a final decision for every chart in the split, including excluded charts. Samples include individual approved originals, modified charts and controls, including confirmed negatives. `sample.positive_annotations` includes visible and partly visible patterns. `sample.annotations` also retains hard negatives. Local workflow tests can use `derive_samples(dataset, reviews, split=...)` with `load_dataset` and `load_review_pool`.

Before model use, call `prepare_samples(train, validation)` with the splits selected for the run. It checks cross-split leakage even when those splits come from different snapshots, verifies the selected PNGs and returns samples with local image paths. Only selected images are fetched, and those already in the native cache are reused. Pass `local_files_only=True` to `load_experiment_split` for fully cached data. Use `load_sample_image(sample)` to decode a prepared RGB image on demand.

Build `ImageTransform` from the actual original, resized and padded input dimensions in `(width, height)` order and the top-left padding offset in `(left, top)` order. `to_input` and `to_original` convert XYXY boxes before clipping. Pass model records in original pixels to `validate_predictions` to clip valid boxes and record rejected instances. The resulting chart status is `valid` for fully usable responses, including empty ones, `partial` when some instances were rejected and `invalid` when an error leaves no usable predictions.

Pass `expected_samples` for the split to `write_predictions` and `read_predictions`. Both check chart IDs and box bounds using the samples' original dimensions. Each chart has one JSONL entry, including failed inferences. Store `RunMetadata` in `run.json` alongside `predictions.jsonl`. Record the references for each used split in `data_refs` and store the evaluated split, code commit, model ID and revision, effective configuration and evaluation protocol reference. For local development, use an empty `data_refs` mapping and retain the exact dataset and review file used for inference.

### DINOv3 Runs

Copy the JSON templates in [experiments/dino](experiments/dino) to versioned experiment definitions. Fill in the split-specific HF and review SHAs and pin [the evaluation protocol](experiments/protocol.yaml) as `GIT_SHA:experiments/protocol.yaml`. The protocol file documents the evaluation rules implemented in `dotted_charts.evaluation`. Use the shared HF repository configuration or pass `--repo`. Test inference inherits the training thresholds. To use different thresholds on test, first run `--split validation` with those thresholds, the same checkpoint and the exact validation references used in training. Pass that completed run directory as `--validation-run` to test inference.

```bash
uv run python -m dotted_charts.models.dino_runs train --config experiments/dino/baseline.json
uv run python -m dotted_charts.models.dino_runs infer --config experiments/dino/final-test.json \
  --training-run outputs/runs/TRAIN_ID --split test
uv run python -m dotted_charts.models.dino_runs evaluate --inference-run outputs/runs/INFER_ID \
  --protocol-ref GIT_SHA:experiments/protocol.yaml
```

Each command prints its own run directory. Set `--artifacts` to choose another root, `--member` to override Git's `user.name`, or `--offline` to require cached model and dataset files. A successful training run publishes the hash of `best.pt` in `run.json` after saving the checkpoint and training metrics. To share the checkpoint for inference, copy `run.json` and `best.pt` into one directory and pass it as `--training-run`. Inference verifies this binding before loading the head and stores `run.json` and `predictions.jsonl`. Run `train` with the original conditions and `--resume outputs/runs/TRAIN_ID` to continue an interrupted run from `last.pt` in a new directory. Evaluation links the inference inputs in a new directory and writes `evaluation_run.json`, `metrics.json` and `matches.jsonl` without images or model weights. Keep the inference directory available to follow the links.

Scientific runs and resume require the loaded project package to come from a clean Git checkout. Resume also requires the same commit as the original run. `--checkout` selects the checkout for Git-versioned review and protocol data. For small offline development runs, omit `data`, use `--local-dataset PATH`, and pass `--reviews PATH` when the reviews are stored outside that directory. Local runs record whether the source checkout is dirty. Use a short local protocol label consistently. A configuration with `"revision": null` can use a local model directory relative to the config. Preserve its weights and processor files for resume and inference.

Input dimensions are width then height. The native processor preserves aspect ratio up to pixel rounding. Padding is added on the right and bottom only as needed to reach the common patch-aligned raster. Patches that overlap the image remain eligible. The effective image dimensions and padding are recorded per distinct raster. The feature layer is a one-based transformer block index and defaults to the last block. Detection postprocessing runs on the CPU. The training history counts FP16 updates skipped by the loss scaler and marks epochs with zero optimizer steps. Validation still runs for every epoch. Best-checkpoint selection and early stopping use only epochs with an optimizer step. Training metrics report time spent extracting features and peak process RSS. CUDA records allocator peaks and MPS records device allocation sampled at synchronization points.

### Qwen Runs on Apple Silicon

Use the optional `mlx` extra with Python 3.13 on Apple Silicon. Copy the
[MLX experiment examples](experiments/qwen) and pin the model, dataset, review and
protocol references for each run. Qwen3.8-27B in native affine 4-bit is the
preferred baseline. The Qwen3.5-9B templates cover affine 4-bit and BF16 LoRA.
The separate historical LoRA template uses rank 8, alpha 16 and the language
`q_proj` and `v_proj` projections.

After hardware verification is authorized, the commands are:

```bash
uv run --extra mlx python -m dotted_charts.models.qwen_runs train --config experiments/qwen/train.json
uv run --extra mlx python -m dotted_charts.models.qwen_runs infer --config experiments/qwen/infer.json \
  --split validation
uv run python -m dotted_charts.models.qwen_runs evaluate --inference-run outputs/runs/INFER_ID \
  --protocol-ref GIT_SHA:experiments/protocol.yaml
```

Set `mode` to `zero_shot`, `few_shot`, `adapter_on` or `adapter_off`. For
few-shot inference, give the ordered `few_shot_ids` and pin the train split
alongside validation or test. For either adapter mode, add
`--training-run outputs/runs/TRAIN_ID` and keep the base model and inference
settings identical. Use `--offline` to require cached model and dataset files,
or omit `data` and pass `--local-dataset` for local development.

For scientific comparisons, pass `--comparison-run outputs/runs/REFERENCE_ID`
when launching another condition. The reference predictions must be complete.
The split, frozen HF dataset and Git review revisions, protocol and expected
chart IDs must match. A Qwen or DINOv3 inference run or a published Qwen
validation epoch can serve as the reference.

Training saves native adapter weights and the native training state in Last.
Each `validation-N` directory retains predictions, metadata, metrics and
per-chart matches. Pass that directory to `evaluate --inference-run` to score
the saved predictions again. The run records the loaded tensor dtypes, the
native language and vision input dtypes, and the adapter tensor contract.
Gradient accumulation weights each microbatch by its number of supervised
assistant tokens, including incomplete accumulation windows.
The `checkpoints.json` manifest
points to the retained Best and Last directories. Best uses the highest
instance macro-F1 at IoU 0.50, with the earliest checkpoint winning ties. Run `train` with the original configuration and
`--resume outputs/runs/TRAIN_ID` to continue from the latest published
checkpoint into a new directory. A process stopped within an epoch resumes
from the previous published checkpoint. Set `--artifacts` to use another
storage root. Inference writes the raw decoded responses and checked
predictions. Evaluation uses the saved predictions and review references.

### Qwen Runs on NVIDIA CUDA

Expose one CUDA GPU with native BF16 support. Use `backend: "cuda"` and
`precision: "bf16"` with `quantization: "none"` for
[Qwen3.5-9B BF16 LoRA](experiments/qwen/cuda-9b-bf16-train.example.json) or
`quantization: "nf4"` for
[Qwen3.8-27B NF4 QLoRA](experiments/qwen/cuda-27b-nf4-train.example.json).
Pin the model SHA, dataset and review revisions, and protocol reference before
launching an authorized run. Use the `quantization` dependency group for NF4
and omit it for BF16 LoRA.

```bash
uv run --group quantization python -m dotted_charts.models.qwen_runs train --config experiments/qwen/train.json
uv run --group quantization python -m dotted_charts.models.qwen_runs infer --config experiments/qwen/infer.json \
  --split validation
```

The [CUDA inference example](experiments/qwen/cuda-infer.example.json) uses zero-shot.
Few-shot adds `mode: "few_shot"`, ordered `few_shot_ids` and pinned train data.
For `adapter_on` or `adapter_off`, set the mode and pass `--training-run` with
matching model and inference settings. CUDA inference, comparisons, resume
and re-evaluation use the same commands and run contracts described above.
CUDA Last is the native Trainer `checkpoint-N`; Best contains PEFT adapter
weights and the model contract. Epoch validation generates a prediction for
every validation chart before publishing Best and Last. The adapter contract
records training dtypes after Trainer initialization and checks the actual
Safetensors dtypes before publishing or loading. In `run.json`,
`effective_config.loaded_adapter_tensors` records tensor shapes and dtypes
immediately after the initial PEFT checkpoint load, before any TRL
initialization. On resume, SFTTrainer initialization establishes
`effective_config.adapter.tensors`, which must match the saved training
contract. The training-start callback checks the same contract again after
the native Trainer reload. An unsupported query aspect ratio produces
an `invalid` prediction for that chart. System failures abort the run and
leave the previously published checkpoint available. `raw_output` retains
the decoded completion including its end token. If an unsupported validation
chart prevents a complete diagnostic loss, the epoch report records the
reason and generative evaluation still scores every chart.

Language projection targets use native module names. To include a multimodal
projector linear layer, add its full `model.visual.merger.…` name to
`target_modules`. The vision backbone stays frozen. The assistant labels
include the JSON answer and `<|im_end|>`; a sequence over `max_seq_length`
fails explicitly. Local native CPU tests use a small synthetic Qwen model.
CUDA BF16, bitsandbytes NF4 and pretrained integration remain unverified under
HW-04, including adapter updates, reload, resume, throughput and peak memory.

### Hardware and Training

Device configuration is designed around `auto`, `cuda`, `mps` and `cpu`.

- **NVIDIA CUDA:** DINOv3 training and inference, Qwen inference, LoRA and NF4 QLoRA.
- **Apple Silicon (Metal/MPS):** DINOv3 uses PyTorch/MPS. Qwen uses MLX-VLM for native affine 4-bit or BF16 LoRA.
- **CPU:** Development, data processing and small tests.

For Qwen on Apple Silicon, Python 3.13 dependency resolution and the native software contracts have been checked. The pretrained HW-04 runs are pending for Qwen3.5-9B 4-bit, Qwen3.5-9B BF16 and Qwen3.8-27B 4-bit. They must verify the model and processor, finite loss and adapter-only updates, adapter reload, resume, generative inference, runtime and peak unified memory.

Training uses configurable epochs, optional step limits, batch size, gradient accumulation, learning rate and precision. LoRA rank, alpha and target modules are configurable. The best and last checkpoints are retained. Single-device training is the default; native multi-GPU support may be added when needed.

The DINOv3 CPU tests use small randomly initialized native backbones and exercise train, resume, infer and re-evaluate. The implementation accepts FP32 on CPU, MPS and CUDA and mixed BF16/FP16 on CUDA subject to device checks. ViT-B/16 and ViT-L/16 remain configurable through the same model ID and revision fields. Pretrained hardware verification is pending under HW-04.

ViT-H+/16 is the preferred backbone for comparison with Qwen3.8-27B. The [training example](experiments/dino/vith16plus-train.example.json) pins the pretrained checkpoint for the first HW-04 smoke test on the Mac Studio. It uses MPS, FP32, 2400 × 1200 pixels, batch size and accumulation of one, and three actual optimizer updates. Fill in the dataset, review and protocol references before running the example. Set `PYTORCH_ENABLE_MPS_FALLBACK=0` for the verification and keep the configured device, precision and resolution fixed.

Check native preprocessing and the expected 150 × 75 patch grid, feature extraction, finite loss and meaningful head-only gradients, head updates with an unchanged backbone, and checkpoint reload for validation inference in original pixel coordinates. Record wall time, sampled MPS memory peaks and the share of wall time spent extracting features.

## Evaluation

Use the same approved samples and evaluation protocol for all model comparisons. The evaluator works directly with reviewed annotations and predictions in original PNG pixels. It uses no images, model weights or network connection.

- **Chart level** measures class presence and reports TP, FP, FN and TN. Always Positive and Always Negative use this same scoring.
- **Instance level** reports TP, FP and FN at IoU ≥ 0.50 and IoU ≥ 0.75. One-to-one matching maximizes the number of matches before using total IoU to break ties. Boxes enter the assignment in XYXY coordinate order, so reordering prediction or annotation records leaves the metrics and hard-negative rates unchanged.
- **Both levels** report precision, recall and F1 per class, plus macro and micro averages. A zero denominator yields `null`. Each macro average uses only the classes with a defined value for that metric. The report lists the classes with positive ground truth and the class count behind each macro average.
- **Diagnostics** report the class-specific false-positive rates, the false-positive rate on fully negative charts, hard-negative region hit rates and the three technical output status rates. Partial responses keep their valid predictions. Invalid responses score as empty and can yield true negatives on negative charts. Read the status rates alongside the detection metrics.

For stored predictions, reconstruct the reviewed split from the run's HF and Git references. The evaluator checks the references, split, expected sample IDs, original image bounds and evaluation protocol. Only the metadata and reviews are needed.

```python
from pathlib import Path

from dotted_charts.data.samples import load_experiment_split
from dotted_charts.evaluation import evaluate_run
from dotted_charts.models.predictions import read_run_metadata

run_dir = Path("runs/example")
run = read_run_metadata(run_dir / "run.json")
data = load_experiment_split(
    run.data_refs[run.split], split=run.split, checkout=Path("."), local_files_only=True
)
# Use the fixed reference to the experiment's evaluation protocol.
protocol_ref = "<protocol Git commit>:experiments/protocol.yaml"
result = evaluate_run(data, run_dir, protocol_ref=protocol_ref)
macro_f1_at_50 = result.instance_level[0.50].macro.f1
```

The evaluator writes `matches.jsonl` and then publishes `metrics.json` as the completion marker. The metrics include the run's `protocol_ref` and the SHA-256 digest of the bytes in `matches.jsonl`.

Before using the pair, compute the digest with `shasum -a 256 matches.jsonl` and compare it with `matches_sha256` in `metrics.json`. If either file or the digest is missing, or the digests differ, run the evaluation again. Match details use zero-based indices into `Sample.annotations` and `ChartPrediction.predictions`. Use the original prediction record for error messages and raw output.

For in-memory scoring, call `evaluate(samples, predictions, split=...)` with samples from the reviewed split. Call `evaluate_baselines(samples, split=...)` for the chart-level baselines. Future training modules use unrounded validation instance macro-F1 at IoU ≥ 0.50 for checkpoint selection. The earliest checkpoint wins a tie. Reserve the test split for final evaluation.

## Experiment Tracking

Weights & Biases is the planned experiment tracking service. Training, inference and evaluation use separate, linked runs in a shared private project. Runs will record per-split HF and Git review references, model revisions, the code Git commit, effective configuration, metrics, hardware and selected artifacts.

Tracking supports online, offline and disabled modes. Selected heads, adapters, predictions and evaluation artifacts can be logged; full base-model weights and duplicate datasets are not uploaded by default. Local checkpoints, predictions and evaluation results remain available independently of W&B.

## Repository Structure

```text
vlm-for-dotted-charts/
├── src/
│   └── dotted_charts/
│       ├── data/
│       │   ├── event_logs.py
│       │   ├── patterns.py
│       │   ├── generate.py
│       │   ├── dataset.py
│       │   └── samples.py
│       ├── rendering/
│       │   ├── charts.py
│       │   └── annotations.py
│       ├── review/
│       │   ├── app.py
│       │   ├── annotations.py
│       │   └── store.py
│       ├── models/
│       │   ├── dino.py
│       │   ├── qwen.py
│       │   ├── image_space.py
│       │   └── predictions.py
│       ├── evaluation.py
│       └── tracking.py
├── configs/
│   └── huggingface.json
├── reviews/
│   └── reviews.jsonl
├── scripts/
│   ├── generate_dataset.py
│   └── upload_dataset.py
├── experiments/
│   ├── dino/
│   ├── qwen/
│   ├── series/
│   └── protocol.yaml
├── notebooks/
│   └── evaluation.ipynb
├── tests/
├── AGENTS.md
├── CLAUDE.md
├── .gitignore
├── makefile
├── pyproject.toml
├── uv.lock
└── README.md
```

Local data directories and generated artifacts are excluded from Git as appropriate. The layout reflects the planned module organization of the research project.

## Development

### Environment

The development stack uses Python, uv, pytest, Ruff and GNU Make. Python compatibility and platform-specific dependencies are managed through `pyproject.toml` and `uv.lock`.

Standard setup and validation commands, once the corresponding project dependencies are configured:

```bash
git clone <REPOSITORY_URL>
cd vlm-for-dotted-charts
uv sync

uv run ruff format --check .
uv run ruff check .
uv run pytest
```

Use the available makefile targets for development shortcuts. GPU-specific environments must be validated on the target hardware.

### Design Principles

- Prefer direct, function-oriented implementations and simple dataclasses.
- Use established libraries instead of custom infrastructure.
- Introduce abstractions only for concrete current requirements.
- Validate at system boundaries without redundant checks.
- Test observable behavior and scientific correctness.
- Keep experiment configurations small and explicit.
- Use Git, Hugging Face and W&B revisions for reproducibility.
- Keep experiment artifacts and configurations available for reproducible comparisons.

### Team Workflow

Use dedicated branches and pull requests for shared changes. Reference GitHub issues or task IDs where applicable and use [Conventional Commits](https://www.conventionalcommits.org/) for readable Git history.

Research decisions affecting datasets, annotation rules, training conditions or evaluation protocols should be agreed within the team and documented in the relevant experiment configuration or protocol.

## Resources

- [PM4Py](https://processintelligence.solutions/pm4py)
- [Hugging Face Hub](https://huggingface.co/docs/hub)
- [Gradio](https://www.gradio.app/docs)
- [DINOv3](https://github.com/facebookresearch/dinov3)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PEFT](https://huggingface.co/docs/peft)
- [TRL](https://huggingface.co/docs/trl)
- [PyTorch](https://pytorch.org/)
- [Weights & Biases](https://docs.wandb.ai/)
