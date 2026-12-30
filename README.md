# VLM-Based Visual Pattern Detection in Dotted Charts

**LMU Munich · Winter Semester 2026/27 · Research project (work in progress)**

This project investigates how reliably vision-language models (VLMs) and visual detection models can identify and localize process patterns in Dotted Charts.

## Research Goal

Event logs record activities, timestamps, and case identifiers. A Dotted Chart visualizes these events as colored points, with time on the horizontal axis and cases on the vertical axis.

Review and evaluation cover four pattern classes:

- **Temporal Gap:** An unusually empty time interval between visible events.
- **Batching:** A concentration of events from multiple cases around the same time.
- **Cluster:** A compact, connected two-dimensional concentration of visible events is denser than the surrounding and overall plot. Injected clusters have provisional boxes. Reviewers add annotations for naturally occurring clusters.
- **Outlier:** A delayed final event is unusually isolated from the visible point distribution in chart pixels.

We compare Qwen-based vision-language models with a DINOv3-based object detector. The immediate objective is visual pattern detection and bounding-box localization. Natural-language explanations and causal process analysis are outside the current implementation scope.

## Research Pipeline

```mermaid
flowchart TD
    A["Event logs (CSV / XES / XES.GZ)"] --> B["Loading and preprocessing"]
    B --> C["Pattern injection"]
    C --> D["Chart rendering and annotation proposals"]
    D --> E["Private Hugging Face dataset"]
    E --> F["Local Gradio review"]
    F --> G["Reviewed dataset with fixed splits"]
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

Temporal gaps are introduced by shifting events after a selected cutoff. Batches are created by synchronizing eligible events across distinct cases while preserving within-case order. Multiple injections may be combined, provided their final annotations remain correct.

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

Natural proposals are off by default. Enable gaps with `natural_gaps` and use `natural_gap_min` to override the 30-minute threshold. An overlapping injected gap suppresses a natural proposal only if the injected proposal has a box.

Set `natural_outlier_min_distance_ratio` to a finite value greater than 1 to enable natural outliers in original, modified and control charts. The reference `d_ref = max(P95, marker_diameter_px)` uses the 95th percentile of nearest-neighbor distances among the other visible events. A proposal requires `d_NN >= max(r * d_ref, 0.05 * min(W, H))`, where `r` is the configured ratio and `W` and `H` are the plot dimensions in pixels. The fixed 5% clearance uses the plot area inside the axes. Generation provenance records the effective ratio and plot fraction. Visible injected outliers contribute to the reference and already have their own proposals. Both heuristics produce unconfirmed suggestions for review.

### Human-in-the-loop Review

The team reviews a shared chart pool in a local Gradio application:

1. Inspect original and modified charts side by side.
2. Approve, correct or exclude charts and their annotations.
3. Add, remove or adjust bounding boxes visually or through pixel coordinates.
4. Save review decisions and short reasons in individual local JSONL files.

An approved review covers all four pattern classes. An empty annotation list confirms that none of the four patterns is present. Reviewers choose open charts from the pool. Both charts of a pair need a decision, which can come from different reviewers. Completed partner charts remain visible for context. Reviewers can correct their own decisions. One maintainer consolidates and publishes the results, which are bound to chart ID, image checksum and dataset revision.

Confirmed negative charts and hard-negative regions remain part of the research dataset. New training runs use only fully resolved, approved samples.

Before reviewing, fetch and pull the project repository manually. Use the same candidate revision and dataset-specific review directory as the rest of the team. Share a copy of the exact candidate or use the same published candidate commit.

```sh
uv run python -m dotted_charts.review.app \
  --dataset datasets/candidate --reviews-dir reviews/candidate
```

Open `http://127.0.0.1:7860`, enter your reviewer ID, and press Enter. IDs are 1–64 lowercase letters, digits, hyphens or underscores, starting with a letter or digit. The current team uses `markus`, `tommy`, `lovepreet` and `mohsin`. Progress counts all valid submissions, and the dashboard opens the first open chart. Finalized releases are read-only.

A local candidate uses a `local:<sha256>` reference derived from the validated charts and splits, including verified image hashes. Saving reviews leaves that reference stable. For a Hugging Face snapshot, pass its full commit SHA with `--revision`. Add `--repo owner/dataset` to download that exact revision into a new local directory.

Keep the review directory on a local filesystem. After reviewing, inspect and commit only your own `reviews/<dataset-id>/<reviewer-id>.jsonl`, then push manually. For example, Markus submits `reviews/candidate/markus.jsonl`. Keep review notes free of confidential information. If two people submit a review for the same chart, the dashboard and release validation report the conflict. The team resolves both files manually before continuing.

Choose the active chart and select an annotation from the dropdown to highlight it. Choose **Neue Annotation** to add a box or **Box korrigieren** to redraw the selected box, then click two opposite corners in the active chart. **Zeichnen abbrechen** cancels an unfinished box. Changes to class, classification and valid pixel coordinates update the draft directly. Resolve or delete each proposal before approving the chart. **Rückgängig** reverses the last draft edit. **Entwurf verwerfen** restores the proposals or the last saved review. Enter a short reason when saving an approval or exclusion. Save or discard your draft before reloading or closing the page.

### Generate and Finalize a Dataset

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
uv run python scripts/generate_dataset.py --config configs/dataset.json --output datasets/candidate
# Complete the reviews in Gradio using reviews/candidate as shown above.
uv run python scripts/finalize_dataset.py \
  --dataset datasets/candidate --reviews-dir reviews/candidate --output datasets/release
```

Finalization requires a decision for every chart and a new output directory. It preserves the candidate and writes a validated release copy. When finalizing an HF candidate locally, pass its full review-basis SHA with `--base-revision`.

#### Publish to a private Hugging Face repository

Use an initialized private repository and the current expected parent SHA for each publication. Publish the candidate first, then review the returned HF revision in a separate reviewer directory. Locally bound reviews remain tied to their local basis.

```sh
uv run python scripts/generate_dataset.py --dataset datasets/candidate \
  --publish-repo owner/dataset --expected-parent "$HF_HEAD"
# Set HF_BASE to the candidate commit SHA printed above.
uv run python -m dotted_charts.review.app --repo owner/dataset \
  --dataset datasets/hf-candidate --revision "$HF_BASE" --reviews-dir reviews/hf-candidate
uv run python scripts/finalize_dataset.py --publish-repo owner/dataset \
  --base-revision "$HF_BASE" --reviews-dir reviews/hf-candidate
```

The final command prints the release commit SHA. Review records retain the candidate commit SHA as their basis.

### Dataset Storage

The local dataset and private Hugging Face repository use the same layout:

```text
dotted-charts-dataset/
├── images/
├── charts.jsonl
├── splits.json
├── reviews/
│   └── <reviewer>.jsonl
└── README.md
```

`generate_charts` takes the loaded `EventLog`, an approved source alias, the code commit, and the generation parameters. Pass its results to `write_dataset` with fixed source-group splits. `charts.jsonl` has one record per pair or individual control. Its provenance contains zero-based case positions in the full log's sorted case IDs. Replay uses the original source verified by its SHA-256, the stored positions, and the effective recipe. Restore explicit timestamp units with `Timestamp.as_unit()` when recreating the effective cutoffs or centers. For custom source columns, keep the exact load configuration in an authorized location and supply its stable reference as `load_config_ref`.

`load_dataset` validates a local folder offline. Chart IDs, PNG paths, dimensions, hashes, original-pixel boxes and split consistency are checked. Split leakage also checks decoded RGB pixels, so PNG encoding differences do not hide identical images. Freeze the reviewed HF commit and the evaluation protocol's Git commit before model comparisons. The test split is reserved for final evaluation.

Each reviewer supplies a JSONL file with final `approved` or `excluded` decisions. The consolidated dataset stores these under `reviews/<reviewer>.jsonl` and requires exactly one decision per chart. An approved review can replace proposed annotations with corrected positives and hard negatives. An approved review with no positives is a confirmed negative. Missing reviews remain open. `consolidate_reviews` validates complete submissions without writing to the source dataset.

For authorized publication, `publish_candidate` requires an initialized private repository with no existing dataset files. It preserves any existing repository README and passes the validated file bytes directly to the SDK. `publish_reviews` uses the same Hub client to load the exact review-base commit and to publish only the new review files. Both calls require the expected parent SHA. Load a published commit with `download_dataset`, or reopen its local folder with `load_dataset`. Use `require_reviewed=True` to require complete reviews and pass `review_base_revision` when checking against a known basis. A review keeps the original basis SHA after the release receives its own commit SHA. A local folder alone does not authenticate its HF origin.

GitHub stores source code, configurations, documentation and small test fixtures. Large datasets, credentials, model weights and generated training artifacts are kept outside the Git repository. Data may only be uploaded to external services when its use and publication are authorized.

Historical artifacts have not been inventoried from an authorized collection. Their availability, including files held on other machines, is unverified. Keep originals and uncertain annotations in their existing archive. Historical uncertainty stays outside new training releases until a separate, authorized review resolves it.

## Model Approaches

| | DINOv3 | Qwen |
|---|---|---|
| Approach | Frozen visual backbone with trainable CNN detection head | Vision-language model with structured JSON predictions |
| Model | Configurable DINOv3 backbone | Qwen3.5-9B by default, configurable |
| Training | Focal Loss and Smooth L1 regression | LoRA or 4-bit QLoRA (NF4 on the CUDA baseline) |
| Image input | Prefer 2400 × 1200 pixels | Original image, configurable pixel budget of 2,880,000 by default |
| Inference | Class scores and bounding boxes | Pattern labels and normalized bounding boxes |

DINOv3 features are computed at runtime; caching is introduced only when justified by measured performance. Qwen experiments include zero-shot, few-shot, fine-tuned and matched adapter-off control conditions. The preferred fine-tuning stack is Transformers, PEFT and TRL, with bitsandbytes for the CUDA NF4 baseline. Unsloth remains an optional alternative.

Both approaches use the same reviewed dataset and return predictions in original PNG pixel coordinates, with the origin at the top left and boxes represented as `[x_min, y_min, x_max, y_max]`. Qwen grounding coordinates on the 0–1000 scale are converted back to original pixels using the effective image transformation.

### Hardware and Training

Device configuration is designed around `auto`, `cuda`, `mps` and `cpu`.

- **NVIDIA CUDA:** DINOv3 training and inference, Qwen inference, LoRA and NF4 QLoRA.
- **Apple Silicon (Metal/MPS):** DINOv3 training and inference, Qwen inference, LoRA and QLoRA using a compatible backend.
- **CPU:** Development, data processing and small tests.

Apple Silicon QLoRA support is an implementation target and must be verified for the concrete model, quantization method and installed library versions. An MLX-based alternative may be considered if necessary. Backend or quantization differences must be documented rather than silently substituted.

Training uses configurable epochs, optional step limits, batch size, gradient accumulation, learning rate and precision. LoRA rank, alpha and target modules are configurable. The best and last checkpoints are retained. Single-device training is the default; native multi-GPU support may be added when needed.

## Evaluation and Experiment Tracking

The same reviewed evaluation samples and evaluation protocol are used for both model approaches.

- **Chart-level:** Class-wise precision, recall and F1, independent of localization quality.
- **Instance-level:** Class-wise precision, recall and F1 at IoU thresholds of 0.50 and 0.75, using one-to-one matching.
- **Checkpoint selection:** Instance-level macro-F1 (equal weight per pattern class) at IoU ≥ 0.50 on the validation split.
- **Baselines:** Always-positive and always-negative chart-level classifiers.
- **Error analysis:** False positives on negative charts and hard-negative regions, invalid model responses and qualitative bounding-box comparisons.

Test data is reserved for final evaluation and must not influence training, few-shot selection, hyperparameters or checkpoint selection. Invalid model responses are scored as empty predictions and reported separately; missing or duplicate sample IDs are evaluation errors. Saved predictions can be evaluated again without rerunning inference.

**Weights & Biases** is the experiment tracking service. Training, inference and evaluation use separate, linked runs in a shared private project. Runs record dataset and model revisions, Git commit, effective configuration, metrics, hardware and selected artifacts.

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
│       │   └── dataset.py
│       ├── rendering/
│       │   ├── charts.py
│       │   └── annotations.py
│       ├── review/
│       │   ├── app.py
│       │   └── annotations.py
│       ├── models/
│       │   ├── dino.py
│       │   ├── qwen.py
│       │   ├── image_space.py
│       │   └── predictions.py
│       ├── evaluation.py
│       └── tracking.py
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
