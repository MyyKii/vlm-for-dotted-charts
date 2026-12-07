# Dotted Chart Training and Evaluation

## File map

```text
scripts/
├── prepare_event_log.py    Standardize source logs and save Parquet with provenance
├── inject_patterns.py      Create controlled variants and record candidate regions
├── render_charts.py        Export clean chart.png and rendering.json pairs
└── run_chart_experiment.py    Validate datasets, train models, predict, and evaluate
src/
├── data/
│   ├── event_logs/         Load, validate, and store event logs
│   └── pattern_injection/ Create variants and preserve injection provenance
├── rendering/
│   ├── views.py            Select full charts, neutral windows, or focused views
│   ├── renderer.py         Draw the Dotted Chart
│   ├── export.py           Publish the PNG and rendering sidecar with its checksum
│   ├── geometry.py         Map times and case rows into original chart pixels
│   └── overlays.py         Draw ground-truth and prediction boxes on a copy
├── training/
│   ├── __init__.py         Declare the training package
│   ├── dataset.py          Draft and load reviewed manifests and select samples
│   ├── image_space.py      Map boxes through crop, resize, and padding
│   ├── dinov3.py           Load the encoder, train the detection head, decode boxes
│   ├── qwen.py             Load model assets, prepare inputs, and parse grounding
│   ├── qwen_lora.py        Build supervised batches and configure or restore QLoRA
│   ├── predictions.py     Define and validate original-pixel detections
│   ├── runs.py             Configure, train, predict, score, and save run artifacts
│   └── tracking.py        Log run metadata and scalars to MLflow when configured
└── evaluation/
    ├── __init__.py         Declare the evaluation package
    └── metrics.py          Match detections and calculate class-level metrics
tests/experiments/
├── conftest.py             Supply synthetic charts and tiny offline checkpoints
├── test_chart_dataset.py  Check manifests, image binding, and split isolation
├── test_chart_adapters.py Check preprocessing, box conversion, and adapter behavior
├── test_chart_final_training.py
│                           Check training, checkpoint compatibility, and held-out evaluation
├── test_chart_experiment.py
│                           Exercise the CLI, artifact provenance, overlays, and tracking
└── test_chart_metrics.py  Verify matching and metric calculations
```

The workflow detects and localizes `temporal_gap` and `batching`. Both model families
consume the same reviewed PNGs and use the same evaluator. Keep the saved PNG as
the canonical coordinate space throughout annotation, training, and evaluation.

```text
Source log → standardized Parquet → injected or control variant → chart PNG + sidecar
    → reviewed dataset.json → train or predict → predictions.json → metrics + overlays
```

Run the examples from the repository root in the project environment. Install the
package with `python -m pip install -e .`. DINOv3 needs access to its checkpoint
or a compatible local copy. Qwen zero-shot inference needs enough memory to load
its checkpoint. Qwen QLoRA training and inference with the saved QLoRA adapter
require CUDA and a working bitsandbytes installation.
[Repository setup](../README.md#getting-started) ·
[DINOv3 model access](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)

## 1. Prepare and render the charts

1. **Prepare the source log.** Run `prepare_event_log.py` with a local XES or CSV.
   Assign a `dataset_id` and a `split_group_id` for the highest shared source
   process. Reuse that group for related extracts, variants, and renderings.
2. **Create variants.** Run `inject_patterns.py` on the prepared Parquet file.
   The variant directory contains the modified events and a manifest of candidate
   regions. Use control variants and alternate views to build a mix of positive,
   negative, and multi-instance charts.
3. **Render neutral windows.** Define window boundaries on the unmodified logs,
   using the same rule for each class and control. Choose a window duration with
   training data so dots and the context around a potential gap stay visible.
   `time_window` takes an inclusive UTC start and exclusive UTC end. Use `focused`
   views for inspection around known injections. Full charts can be evaluated as
   separate views under the same box contract.

This example uses a local XES and the Temporal Gap preset. Substitute your log,
UTC interval, and the variant directory printed by the injection command.

```bash
python scripts/prepare_event_log.py \
  --input data/raw/process-a.xes --output data/processed/process-a.parquet \
  --dataset-id process-a --split-group-id process-a

python scripts/inject_patterns.py \
  --input data/processed/process-a.parquet --preset gap_medium --seed 42

python scripts/render_charts.py \
  --variant "data/processed/injected/process-a/<variant-id>" \
  --view time_window --start-utc 2026-01-01T00:00:00Z \
  --end-utc 2026-01-02T00:00:00Z --role both
```

The exporter writes `chart.png` and `rendering.json` under
`data/generated/charts/<dataset>/<variant>/<chart>/`. The sidecar supplies
`chart_id`, `split_group_id`, image dimensions, the PNG checksum, and the geometry
and provenance needed during review.
[Event log preparation](event_log_preparation.md) · [Injection presets and controls](pattern_injection.md) ·
[Rendering commands and geometry](dotted_chart_rendering.md#explicit-png-and-metadata-export)

### Generate a chart series

The [BPIC2012 pilot plan](../configs/series/bpic2012-pilot-20.json) records the source
log, case sampling, seeds, injection recipes, UTC view windows, and export roles.
Each job produces one variant. A job with `role: "both"` exports the modified
chart and its matched baseline. Each job specifies either an inline `recipe`
or a `recipe_file` such as a saved mixed recipe. Paths resolve from the
repository root.

```bash
python scripts/generate_chart_series.py --config configs/series/bpic2012-pilot-20.json --dry-run
python scripts/generate_chart_series.py --config configs/series/bpic2012-pilot-20.json
```

The dry run checks the plan structure and prints the planned counts without
writing variants or charts. The pilot plans 16 variants and 20 chart exports.
Injection feasibility and PNG export are checked during generation. The plan
records the requested settings, and each variant and rendering manifest records
the resolved settings and provenance. Set the notebook's `chart_root` to
`data/generated/charts/bpic2012-pilot-20/bpic2012` and assign the `bpic2012`
source group to `train` for this pilot.

For a new cohort, copy [the BPIC source split plan](../configs/series/bpic-splits-v1.cohort.json)
and replace its group names with the `split_group_id` values from your prepared
event logs. Set `target_train_charts` to the desired number of training charts.
Pass the same cohort file to the generator and to the notebook's `cohort_plan`
setting when creating a draft.

```bash
python scripts/generate_chart_series.py --cohort cohort.json \
  --config train-series.json --config validation-series.json --config test-series.json --dry-run
```

The generator checks every supplied plan before rendering and reports planned
exports by source group and the difference from each split target. Each role
in a `both` job counts separately. Pass the applicable subset of plans when
generating additional charts. A shortfall in planned charts is reported so
you can adjust the series without changing group assignments.

### Plan 500 new BPIC2012 training charts

The [BPIC2012 Temporal Gap and Batching plan](../configs/series/bpic2012-temporal-gap-batching-v1.json) uses
the prepared BPIC2012 log and the pilot's 2400 × 1200 pixel rendering style.
It spreads seeded samples of 2,400, 3,000, or 3,600 complete cases across 50
weekdays with enough activity for the planned time windows. The 325 jobs plan
500 exports across these views.

| View | Planned exports |
| --- | ---: |
| Injected Temporal Gap | 100 |
| Injected Batching | 100 |
| Combined Batching and Temporal Gap | 50 |
| Matched baseline | 175 |
| Unmodified control | 75 |

Check the training budget from the repository root.

```bash
python scripts/generate_chart_series.py \
  --cohort configs/series/bpic-splits-v1.cohort.json \
  --config configs/series/bpic2012-temporal-gap-batching-v1.json --dry-run
```

The command reports `train: 500 planned / 500 target (+0)`. Validation and test
show zero planned until their series plans are passed. Remove `--dry-run` to
export the BPIC2012 charts under
`data/generated/charts/bpic2012-temporal-gap-batching-v1/bpic2012`.
Use `data/generated/charts/bpic2012-temporal-gap-batching-v1` as the notebook's
`chart_root` and the same cohort plan as `cohort_plan`. The notebook opens
`data/generated/annotations/bpic2012-temporal-gap-batching-v2/draft.json`
and uses the earlier v1 dataset to carry forward compatible reviews.
The [DINOv3 smoke configuration](../configs/experiments/dino-bpic2012-temporal-gap-batching-v1-smoke.json)
and the [Qwen zero-shot pilot configuration](../configs/experiments/qwen-bpic2012-temporal-gap-batching-v1-zero-shot-smoke.json)
both read the v1 `dataset.json` and use its `train` split for smoke
runs. The DINOv3 config starts a new head and uses 100 steps at one chart per
step for one pass through the initial set of 100 reviewed charts. Use a
held-out `validation` split for model comparison. The training
budget covers 500 new exports. Including the 20 original pilot exports brings
the planned training total to 520.
During review, confirm the visible patterns in the injected charts and inspect
controls and baselines for naturally occurring patterns before confirming any
negatives.

### Plan 63 BPIC2013 validation charts

The [BPIC2013 Incidents validation plan](../configs/series/bpic2013-incidents-temporal-gap-batching-v1.json)
sets `input` to `data/processed/BPI_Challenge_2013_incidents.parquet`. The
generator reads the events from Parquet and finds the required same-stem JSON
sidecar automatically. The sidecar records the source group `bpic2013`, which
the comparison cohort assigns to `validation`.

The 41 jobs cover 16 weekdays with the same rendering style as BPIC2012.
They plan 13 Temporal Gap, 13 Batching, six combined, 22 matched baseline,
and nine unmodified control exports. Use the existing review rules to confirm
visible patterns and negatives.

```bash
python scripts/generate_chart_series.py \
  --cohort configs/series/bpic-splits-v1.cohort.json \
  --config configs/series/bpic2012-temporal-gap-batching-v1.json \
  --config configs/series/bpic2013-incidents-temporal-gap-batching-v1.json --dry-run
```

The dry run reports 500 planned training exports and 63 planned validation
exports. To render validation, pass only the BPIC2013 plan and remove
`--dry-run`. Its charts go to
`data/generated/charts/bpic2013-incidents-temporal-gap-batching-v1/bpic2013-incidents`.
For a combined review manifest, create a new draft that includes the BPIC2012
and BPIC2013 exports and point `previous_dataset` at the reviewed BPIC2012
manifest to carry forward its matching reviews.

### Verify and regenerate batches with stable case starts

A local smoke run rendered five jobs from each series as baseline/modified
pairs in temporary directories, using the original recipes, seeds, views,
and dimensions. It compared each case's first event ID and time immediately
before and after each batch, and checked that proposal boxes enclosed the
rendered batch events. The BPIC2013 check included a one-event case.

| Series | One-based job numbers | Moved events / target in job order |
| --- | --- | --- |
| BPIC2012 | 2, 3, 120, 184, 323 | 18/18, 22/22, 14/22, 14/34, 21/30 |
| BPIC2013 Incidents | 2, 4, 7, 37, 40 | 18/18, 18/18, 26/26, 26/26, 30/30 |

Each tested job met its 12-event minimum. For BPIC2012 jobs 120, 184, and
323, the sampled time windows contained only 14, 14, and 21 distinct cases
with eligible events. These jobs used the existing reduced-batch behavior.
`--dry-run` counts exports. Batch feasibility is checked during generation.

To regenerate a cohort, copy the series configurations and set fresh
`variant_root` and `chart_root` paths. Keep the existing source-group split
assignments. Use a new `draft_path` for the resulting dataset version and
point `previous_dataset` at the earlier manifest to retain compatible
reviews. Charts with changed PNGs or sample IDs enter review as pending.
Keep earlier variant, chart, and annotation directories for reproducing
previous experiments.

## 2. Build the reviewed dataset

### Draft and review a manifest

Install the notebook dependencies in the project environment.

```bash
python -m pip install --group notebook
```

Open [review_charts.ipynb](../notebooks/review_charts.ipynb) in Jupyter or VS
Code with that environment as the kernel. Run the two cells to open the cohort
and start the interactive editor.

1. Set `draft_path` and `chart_root`, and assign each `split_group_id` to a
   split. The draft cell finds chart exports under `chart_root` by their
   `rendering.json` sidecars. Reopening an existing draft uses its saved chart
   list. Choose a new draft directory for a different set of charts. Keep
   the source variants accessible so the notebook can replay the saved views.
2. The editor opens the next pending chart. Choose a numbered instance to see
   its outline and proposal flags. **Confirm box visible** accepts the current
   class and box. Use **Visibility** for a clipped pattern (`partial`), a
   proposal with no plausible visual signs (`rejected`), or a lookalike
   that fails the visual criteria (`hard_negative`).
3. Use the toolbar's square **Zoom to rectangle** icon and drag over the
   region you want to inspect. Click the icon again to leave zoom mode, then
   drag a visible corner or edge handle to resize the box. You can zoom in on
   a single corner. A normal corner drag keeps the opposite corner fixed,
   and **Save and next** stores the complete box in original PNG pixels.
   Drag inside the box to move it and use **Home** to return to the full chart.
   To mark a missed pattern or a hard negative, choose **Add region**, select
   its class, draw a box, then choose its visibility.
4. Inspect the whole chart and click **Save and next**. Use **Confirm negative
   and next** when the chart has no instances or all instances are
   `rejected` or `hard_negative`. A confirmed pattern with a hard negative
   uses **Save and next**. Both buttons confirm the whole chart and advance after a
   successful save to `dataset.json` beside the draft. A validation error keeps
   your edits open.
5. Use **Skip** for uncertain cases to leave the chart open for another review.
   **Resume pending** starts another pass
   after the current pass ends. A new session starts with the first pending
   chart. **Previous reviewed** reopens saved class, visibility, and box
   values.

### Enable natural gap proposals

The notebook enables the fixed 30-minute rule for all groups in the BPIC
cohort, including train (BPIC2012), validation (BPIC2013), and test (BPIC2020).
Set `natural_gap_groups = ()` in the setup cell to
disable natural proposals, or pass source group IDs in `natural_gap_groups`
when creating a draft through the Python API. The rule covers baseline,
control, and modified charts. An injected gap with a valid box takes
precedence over a natural gap that overlaps it in UTC.
Select a suggested box to see its heuristic origin and duration. Review the
gap before confirming, correcting, or rejecting it.

An existing draft reopens with its saved proposals. To add suggestions to
the same PNGs, use a fresh draft directory and point `previous_dataset` to
the earlier `dataset.json`. Compatible verified annotations are carried
forward, and open charts show their new suggestions. The rule version,
threshold, and enabled groups appear under `proposal_settings` in
`draft.json`. Only review decisions go into `dataset.json`, with the same
annotation policy version.

The BPIC2012 v2 draft reuses the 500 v1 PNGs and carries forward both
verified reviews. On 144 open modified charts it adds 242 gap suggestions.

#### BPIC2012 pilot smoke check

The fixed rule was checked on four preselected jobs from the BPIC2012 training
series. The charts were exported to a temporary directory at the series'
original 2400 × 1200 resolution. The unannotated PNGs were inspected first,
then replayed in a new draft using the 30-minute threshold.

| One-based series job | Chart | Natural candidates |
| --- | --- | ---: |
| 2 | Matched baseline | 2 |
| 6 | Control | 0 |
| 11 | Matched baseline | 2 |
| 13 | Control | 1 |

All five boxes lined up with empty bands in the original PNGs, with visible
markers at both time boundaries. The two gaps in job 11 remained separate
across a 42-second separation between their bounds. This smoke check covered
proposal geometry. An independent reviewer pilot is still needed for
rejections, missed visible gaps, box corrections, and review time. Use
different reviewers or comparable disjoint chart sets for the timed passes.
Record the rule version and threshold before opening BPIC2013 validation
or BPIC2020 test charts.

### Expand a reviewed cohort

Set `draft_path` to a new version directory, point `chart_root` at the
expanded set of exports, and set `previous_dataset` to the earlier version's
`dataset.json`. Include the earlier exports you want to keep. The directory
name supplies the new dataset version. On first publication, the notebook
copies verified annotations with matching sample IDs, PNG checksums, source
groups, splits, and annotation policy. New charts and mismatches start pending.
The loader checks the expanded cohort's PNGs and split isolation before it is
published. Reopening the new version uses its existing reviews.

DINOv3 and Qwen read the reviewed `instances` in `dataset.json`. The example
has a confirmed gap and a batching lookalike. DINOv3 trains on the gap and
treats the marked region as negative for batching. Qwen's QLoRA target lists
only the gap. A chart with only hard negatives has an empty `patterns` list.
Reuse existing schema v2 reviews directly. The loader
accepts legacy `evidence` fields and reads each visible instance's positive-area
`bbox_xyxy` in original PNG pixels.

```json
{
  "schema_version": 2,
  "dataset_version": "charts-v2",
  "annotation_policy_version": "v1",
  "split_groups": {"process-a": "train"},
  "samples": [
    {
      "sample_id": "chart_demo_001",
      "chart_id": "chart_demo_001",
      "split_group_id": "process-a",
      "image_path": "data/generated/charts/process-a/variant_demo_001/chart_demo_001/chart.png",
      "rendering_path": "data/generated/charts/process-a/variant_demo_001/chart_demo_001/rendering.json",
      "image_sha256": "<copied from rendering.json by draft_dataset()>",
      "width_px": 2400,
      "height_px": 1200,
      "review_status": "verified",
      "instances": [
        {
          "instance_id": "gap_01",
          "label": "temporal_gap",
          "visibility": "visible",
          "bbox_xyxy": [720, 120, 840, 1080]
        },
        {
          "instance_id": "batch_01",
          "label": "batching",
          "visibility": "hard_negative",
          "bbox_xyxy": [1410, 340, 1440, 900]
        }
      ]
    }
  ]
}
```

`load_dataset()` verifies the PNG against both stored checksums, validates
references and boxes, and checks for shared source fingerprints across
splits. For manifests spanning multiple splits it also checks for identical
decoded RGB images, including differently encoded copies. A schema v1
manifest needs a new draft and review against the bound PNGs. Generate fresh
predictions for the new manifest.

`rendering.review` builds drafts, prepares proposals, and publishes reviews.
`training.dataset.load_dataset()` validates the resulting manifest for all
consumers. `ChartDataset.select()` returns fully resolved (`Sample.is_resolved`)
samples in manifest
order or the exact order of the supplied `sample_ids`. A `Sample` provides
`load_image()` for RGB pixels and `targets` for confirmed labels and boxes.
Use `partial` with a box when the class is certain and the box covers the
visible part. A hard negative records its class and region. A rejected
proposal drops its box. A fully resolved review with no positive targets is
a confirmed negative.

Existing schema v2 manifests remain usable. Legacy `not_visible` is read as
`rejected`. Legacy `ambiguous` and `partial` without a box return to the
notebook's review queue with their previous boxes where available. Confirmed
annotations on those charts stay intact. Until re-reviewed, the charts remain
eligible for DINOv3 with their legacy ignore masks and are excluded from QLoRA
and evaluation. The boxes follow
`[xmin, ymin, xmax, ymax]` with a top-left origin. Each rendered view has its
own geometry. [Dataset code](../src/training/dataset.py) ·
[Pixel mapping](dotted_chart_rendering.md#phase-4-geometry-and-event-inclusion) ·
[Annotation policy](blueprint.md#phase-4--ground-truth-annotation--quality-control)

Use a 50–100-chart pilot to measure review time, correction frequency, box
quality, and missed natural patterns. For an initial 500-chart training set,
a planning budget of 250 positives, 175 hard negatives, and 75 simple
negatives gives both classes and near misses deliberate coverage. Include
positive charts with different pattern sizes, positions, event densities, and
multiple instances. A sparse interval or a group of nearly aligned events is
a hard negative only after review confirms it contains no target pattern.
Use verified counts to adjust the budget after the pilot.

### Assign splits by source process

| Split | Use |
| --- | --- |
| `train` | Fit the detection head or LoRA adapter. Select a small subset from here for a technical smoke test. |
| `validation` | Tune settings and compare candidate models on identical charts from new cohorts. |
| `selection` | Compare candidate models in existing experiments with a dedicated selection split. |
| `test` | Score the selected configuration on held-out sources after model selection. |

Assign every variant, control, crop, and re-rendering of a source process to
that process's split. A BPIC2012-only dataset can support a technical pilot.
An 80/10/10 cohort needs at least three independent groups and targets
chart counts across those groups. For 500 training charts the targets are
500 train, 63 validation, and 62 test. For 5,000 training charts they are
5,000 train, 625 validation, and 625 test. An odd held-out budget gives the
extra chart to validation.

## 3. Configure and run experiments

The CLI provides `validate`, `train`, `predict`, and `evaluate`. `RunConfig.read()`
loads the JSON configuration and `RunConfig.load()` validates the manifest.
Paths in the configuration resolve from the working directory. Image and sidecar
paths within the manifest resolve from `root`. Each training, prediction, or
evaluation command takes a new output directory. `evaluate` additionally takes
the saved `predictions.json`.

| Configuration key | Meaning |
| --- | --- |
| `dataset`, `root` | Manifest path and the directory for resolving its references. `root` defaults to `"."`. |
| `split`, `sample_ids` | Split and optional ordered list of sample IDs. The default split is `train`. |
| `model`, `model_options` | `dinov3` or `qwen`, and the options for that adapter. The default model is `dinov3`. |
| `checkpoint` | DINOv3 head file or Qwen LoRA adapter directory. The command determines how it is used. |
| `device`, `seed` | PyTorch device and seed, defaulting to `cpu` and `42`. |
| `steps` | Positive number of optimizer updates. Required for `train`, which uses `split: "train"`. |
| `learning_rate`, `gradient_accumulation_steps` | AdamW learning rate and microbatches per update. Defaults are `0.001` and `1`. |
| `microbatch_size` | Charts per device in each training forward pass. Defaults to `1`. Qwen training uses `1`. |
| `dino_feature_cache_mib` | DINOv3 feature tensor budget in MiB of host RAM per rank. The default `0` disables the cache. Use a positive integer to enable it for CPU or GPU training. |
| `distributed` | Enable DINOv3 distributed training under `torchrun`. Defaults to `false`. |
| `validation_ids` | Optional list of eligible validation samples for one final mean-loss calculation after training. |
| `overlay_limit` | Maximum number of error images written by evaluation. The default is `16`. Set `0` to skip them. |
| `tracking_uri`, `experiment_name` | Optional MLflow destination and experiment name. The default experiment name is `dotted-chart-detection`. |

For a smoke run, start with 12–20 verified training charts covering both
classes, negatives, and multiple instances. Use identical ordered
`sample_ids` for the inference and evaluation configs of both models.
`validate` and the notebook setup report target, present, reviewed, and usable
charts per split. Usable charts have fully resolved reviews and are eligible
for QLoRA and common evaluation. DINOv3 can also use verified training charts
with unresolved instances.

### Train and score DINOv3

Save as `dino-train.json`. Omit `sample_ids` to select every verified training chart,
or add your reviewed smoke subset.

```json
{
  "dataset": "data/generated/annotations/charts-v2/dataset.json",
  "split": "train",
  "model": "dinov3",
  "device": "cpu",
  "steps": 16,
  "model_options": {"width_px": 1024, "height_px": 512}
}
```

```bash
python scripts/run_chart_experiment.py validate --config dino-train.json
python scripts/run_chart_experiment.py train --config dino-train.json --output outputs/dino-head
```

Save the prediction config as `dino-predict.json`. For a comparison run,
set `split` to `validation` for a new 80/10/10 cohort and use the same chart IDs as Qwen.

```json
{
  "dataset": "data/generated/annotations/charts-v2/dataset.json",
  "split": "train",
  "model": "dinov3",
  "device": "cpu",
  "checkpoint": "outputs/dino-head/head.pt",
  "model_options": {"width_px": 1024, "height_px": 512}
}
```

```bash
python scripts/run_chart_experiment.py predict --config dino-predict.json \
  --output outputs/dino-predictions

python scripts/run_chart_experiment.py evaluate --config dino-predict.json \
  --predictions outputs/dino-predictions/predictions.json --output outputs/dino-scores
```

`load_dino()` loads the ViT-B/16 encoder and normalization settings from the
same pretrained revision. `DinoConfig` defaults to `1024 × 512`,
`score_threshold: 0.3`, and `nms_iou: 0.5`. Width and height must be multiples
of the loaded encoder's patch size. Use `model_id` and `revision` to choose
other compatible weights. A saved `head.pt` can initialize another training
run or supply the required head for prediction. The loader checks model
ID, revision, and class mapping. [Pinned DINOv3 weights](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/tree/5931719e67bbdb9737e363e781fb0c67687896bc)

### Select a DINOv3 device and precision

Set `device` in the training or prediction configuration. On a local CUDA
machine, `CUDA_VISIBLE_DEVICES=2` exposes physical GPU 2 as `cuda:0`. Under
Slurm, request GPUs from the scheduler and use indices from its visible
allocation. [Slurm GPU allocation](https://slurm.schedmd.com/gres.html#GPU_Management)

Set `model_options.backbone_dtype` to `float32` (the default), `float16`, or
`bfloat16`. The loader checks the selected device and precision before loading
the weights. CUDA bfloat16 requires native support on the selected GPU. Image
normalization, the detection head, and loss stay in FP32. Training and prediction
record the backbone dtype and actual device. A head can be loaded on a different
device or at a different backbone precision for the same model revision.
[PyTorch bfloat16 support check](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.is_bf16_supported.html)

A DINOv3 microbatch shares one encoder forward pass. For example,
`"microbatch_size": 2` and `"gradient_accumulation_steps": 2` process four
charts per optimizer update on one device. The training loop shuffles the
selected cohort with the run seed and skips any tail that cannot fill a
microbatch. Select at least one full microbatch. Final validation processes
every selected chart and computes a mean weighted by chart count.

### Smoke-test ViT-L/16 at the intended resolution

Start with one optimizer update and one chart per GPU in each forward pass.
Save as `dino-vitl-smoke.json` and use a reviewed training subset with at least
four charts for this example. The Hub checkpoint requires approved access.
[Pinned ViT-L/16 checkpoint](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/ea8dc2863c51be0a264bab82070e3e8836b02d51)

```json
{
  "dataset": "data/generated/annotations/charts-v2/dataset.json",
  "split": "train",
  "model": "dinov3",
  "device": "cuda:0",
  "steps": 1,
  "microbatch_size": 1,
  "gradient_accumulation_steps": 4,
  "model_options": {
    "model_id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "revision": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
    "backbone_dtype": "bfloat16",
    "width_px": 2048,
    "height_px": 1024
  }
}
```

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/run_chart_experiment.py train \
  --config dino-vitl-smoke.json --output outputs/dino-vitl-smoke
```

The example processes four charts per optimizer update. If memory is tight,
keep the microbatch size at one and try a supported lower-precision dtype.
If `2048 × 1024` exceeds the job budget, retry with `1536 × 768`. Use a new
output directory for each completed comparison. If a repeat-heavy run spends
most of its time in the encoder, profile those repeated passes before changing
the feature cache. The ViT-L CUDA smoke is pending a suitable device and
reviewed dataset. A tiny local DINOv3 checkpoint verified the CLI at
`2048 × 1024` in bfloat16 on CPU.

### Train one DINOv3 head across devices

Set `"distributed": true` and `"device": "cuda"` in `dino-ddp.json`. Launch one
`torchrun` process per GPU in the allocation. Each worker uses the visible
GPU identified by `LOCAL_RANK` and holds a frozen copy of the backbone. DDP
synchronizes the trainable head at each optimizer update. On a local two-GPU
allocation, use the following command. [PyTorch torchrun](https://docs.pytorch.org/docs/2.15/elastic/run.html) · [PyTorch DDP](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)

```bash
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc-per-node=2 \
  scripts/run_chart_experiment.py train --config dino-ddp.json --output outputs/dino-ddp
```

Under Slurm, request the GPUs for the task and launch `torchrun` inside the
allocation. For multiple nodes, let the cluster launcher supply the node
count and rendezvous settings. Use `"device": "cpu"` with the same
single-node `torchrun` command for a local Gloo check.

The global microbatch contains `microbatch_size × world_size` charts. Select
at least that many verified training charts. Each seeded shuffle drops an
incomplete global microbatch. Multiplying the global microbatch size by
`gradient_accumulation_steps` gives the effective batch size per optimizer
step. Each rank processes its slice and reports training statistics. Rank zero
merges the transforms, unwraps the head, runs final validation, writes
`head.pt` and `run.json`, and logs to MLflow. Use
`outputs/dino-ddp/head.pt` with the regular single-device `predict` command.

### Run Qwen zero-shot

Save as `qwen-zero-shot.json`. Use an available device with enough memory
to load the configured checkpoint. The example uses CUDA.

```json
{
  "dataset": "data/generated/annotations/charts-v2/dataset.json",
  "split": "train",
  "model": "qwen",
  "device": "cuda:0",
  "model_options": {"max_pixels": 524288, "max_new_tokens": 384}
}
```

```bash
python scripts/run_chart_experiment.py predict --config qwen-zero-shot.json \
  --output outputs/qwen-zero-shot

python scripts/run_chart_experiment.py evaluate --config qwen-zero-shot.json \
  --predictions outputs/qwen-zero-shot/predictions.json --output outputs/qwen-zero-shot-scores
```

A Qwen prediction config without `checkpoint` loads the base model for
zero-shot inference. `QwenConfig` defaults to `Qwen/Qwen3.5-9B`, a pixel
budget of `1024 × 512`, `384` new tokens, and `explanations: false`.
Use `model_options.explanations: true` to request a short explanation of
visible evidence per prediction. The processor determines the effective
raster size. Review overlays and image dimensions when choosing a pixel
budget. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B)

### Train and score Qwen with QLoRA

Save as `qwen-train.json`. Start with one optimizer update on the intended
GPU to verify CUDA and bitsandbytes compatibility, gradient flow, effective
image size, and peak VRAM before increasing the budget.

```json
{
  "dataset": "data/generated/annotations/charts-v2/dataset.json",
  "split": "train",
  "model": "qwen",
  "device": "cuda:0",
  "steps": 1,
  "learning_rate": 0.0001,
  "gradient_accumulation_steps": 1,
  "model_options": {
    "max_pixels": 524288,
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_targets": ["q_proj", "v_proj"]
  }
}
```

```bash
python scripts/run_chart_experiment.py train --config qwen-train.json --output outputs/qwen-qlora
```

To score the result, save the zero-shot configuration above as
`qwen-adapter.json` and add `"checkpoint": "outputs/qwen-qlora/adapter"`.
Use the same base model and image settings as training. Then run the same
prediction and evaluation actions with the adapter config.

```bash
python scripts/run_chart_experiment.py predict --config qwen-adapter.json \
  --output outputs/qwen-adapter-predictions

python scripts/run_chart_experiment.py evaluate --config qwen-adapter.json \
  --predictions outputs/qwen-adapter-predictions/predictions.json \
  --output outputs/qwen-adapter-scores
```

QLoRA selects fully resolved charts and derives assistant targets with
`label` and `bbox_2d` from `Sample.targets`. This includes confirmed
`partial` boxes and empty pattern lists for confirmed negatives. Use
`model_options.explanations: true` only for prediction.
For Hub checkpoints, `load_qwen_assets()` resolves one commit for the model and
processor and records it in the adapter configuration. For repeat runs,
set `model_options.revision` to the intended SHA. During adapter loading,
omitting the revision uses the stored base commit. An explicit branch or tag
must resolve to the stored SHA. A local checkpoint uses its directory as
`model_options.model_id`. [Hub revision resolution](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.resolve_revision)

## 4. How the training and inference functions fit together

### Shared runner and coordinates

`train()` selects verified training charts for DINOv3 and fully resolved
training charts for QLoRA. Optional validation uses fully resolved charts.
The runner loads the chosen model and sends a microbatch loss function to
the AdamW loop. The loop shuffles with the run seed, accumulates gradients
over microbatches, checks finite losses and first-step gradients,
and saves the head or adapter. `steps` counts optimizer updates. A nonfinite
final validation loss aborts before the output directory or checkpoint is
created, so the same output path can be retried.

`ImageTransform` records the original dimensions, retained crop, effective
input dimensions, and the content rectangle inside any padding. `to_input()`
maps original boxes into the raster used by the model. `to_original()` clips
against the content rectangle and maps the surviving boxes back. Prediction
artifacts and evaluation always use original PNG pixels. Applying a transform
returns an independently owned image, including an identity transform.

### DINOv3 detection head

`DinoDetector.preprocess_image()` keeps the aspect ratio with white padding and
normalizes the RGB tensor. `extract_features()` runs the frozen encoder in
evaluation mode and removes the CLS and register tokens. At the default
resolution, the ViT-B/16 spatial grid is `32 × 64`. The same batch path
prepares one or more charts and passes each transform to `loss_from_features()`.
The runner records image transformations by sample ID, including across ranks.
The loss trains the head
using a class score, center offsets, and log box dimensions per patch slot.
It assigns nearby free slots for confirmed same-class boxes. For a legacy
ambiguous box, it omits negative focal-loss targets of that class on patches that
overlap the transformed box. Without a box, an unresolved instance omits
all unmatched negatives for its class on that chart. Confirmed assignments
still contribute to focal loss and smooth L1 box regression. Hard negatives
keep focal loss active with a negative target in the marked region, except
where a confirmed positive already occupies the slot. Hard-negative boxes
add no box-regression targets. Focal loss is
normalized by the number of confirmed assignments, with a minimum divisor
of one.

The 20-step pilot config uses `dino_feature_cache_mib: 0` and passes fresh features
directly to the head. Set `"dino_feature_cache_mib": 64` in older CPU configs
to retain the previous automatic budget. A budget of `1024` with two DDP
ranks allows up to 2 GiB of feature tensors in host RAM. The cache stores
independent CPU tensors in the encoder's original precision and their
transforms by image hash. Each run starts empty. Cache misses share one
encoder pass per batch. Final validation can reuse entries. Only training
adds them. The `feature_cache` record contains training-only hits, misses,
tensor bytes, encoder forwards, and encoder chart visits, with totals and
per-rank counts. These numbers share the scope of `training_seconds` and
`charts_per_second`.
`DinoDetector.predict()`
runs the detector and `decode()` applies the score threshold and per-class
non-maximum suppression before returning boxes in original pixels.
[CPU cache profile](change_logs/2026-12-04T09-41-04Z_cache-repeated-dinov3-features.md)

### Qwen grounding and supervised loss

`prepare_qwen()` sends one RGB image and the `dotted-patterns-v1` prompt through
the checkpoint's chat template. It derives effective image dimensions from
`image_grid_thw` and passes the processor's `BatchFeature` tensors to the
device. `generate_qwen()` decodes the assistant continuation. `parse_qwen()`
validates its `patterns` list and maps each `bbox_2d` from the `0–1000` input
grid back to original pixels. A verified negative has the target
`{"patterns": []}`. For a box `[720, 120, 840, 1080]` on a `2400 × 1200`
PNG, `build_target_json()` generates `bbox_2d: [300, 100, 350, 900]` for the full
image framing.

`load_qlora()` loads the base in double-quantized NF4 and trains LoRA on the
requested language projections, defaulting to `q_proj` and `v_proj` with
rank `8` and alpha `16`. Compute precision is bfloat16 if CUDA reports
support and float16 otherwise. `prepare_training_inputs()` appends the answer
tokens and EOS to the full prompt and image inputs. The language-model head
projects the answer suffix plus the preceding prompt position, which predicts
the first answer token. The training loss supervises the assistant answer
through EOS. The training artifact is a PEFT `adapter/` directory.
[Qwen forward API](https://huggingface.co/docs/transformers/model_doc/qwen3_5) ·
[Transformers quantization](https://huggingface.co/docs/transformers/main/quantization/bitsandbytes)

## 5. Evaluate, compare, and record results

| Action | Artifacts |
| --- | --- |
| `validate` | Per-split target, present, reviewed, and usable chart counts on stdout. |
| `train` | `run.json`, plus `head.pt` for DINOv3 or `adapter/` for Qwen. The run records losses, validation loss if requested, and image transforms. |
| `predict` | `run.json` and `predictions.json` with the ordered sample IDs, transforms, elapsed times, and detections. Qwen rows retain the generated reply for inspection. |
| `evaluate` | `metrics.json`, `run.json`, and up to `overlay_limit` original-size error overlays in `errors/`. Confirmed boxes are green, predictions are red, and hard negatives are amber. |

Use a new output directory for each run. Train, predict, and evaluate check
the output path before validating the manifest.

`evaluate_run()` requires the same dataset version, annotation policy, manifest
checksum, split, ordered sample IDs, and target policy as the prediction run.
The run identity records `target_policy_version: "confirmed-boxes-hard-negatives-v2"`.
Regenerate predictions made with an older target policy. Evaluation takes model
settings, device, checkpoint, and seed from the saved predictions. Overlays
for invalid replies show the ground truth. Invalid Qwen replies keep their
raw text and image transform in `predictions.json` for diagnosis.
`metrics.evaluate()` reports
per-class precision, recall and F1 for chart presence and instance
localization. The primary localization result is `instance_level` at
IoU ≥ 0.5. The same saved predictions also produce `instance_level_iou_75`
at IoU ≥ 0.75. Both use one-to-one matches within each chart and class,
maximizing valid matches before total IoU. Overlays use the primary threshold.
The report also records invalid replies and false positives on confirmed
negatives. The run's `verified_negatives` count includes only fully resolved
charts with an empty target list.

Set `tracking_uri` and optionally `experiment_name` to record runs in MLflow.
For example, `"tracking_uri": "sqlite:///outputs/experiments.db"` uses a local
SQLite store once the `outputs/` parent exists. The logger batches parameters
and scalars and stores the run record with references to local artifacts.
For training, check `effective_model.backbone_dtype`, `effective_batch_size`,
`training_seconds`, and `charts_per_second` in `run.json`. Throughput counts
all training chart visits and uses the slowest rank's training time in DDP.
MLflow takes the batch sizes, rank count, elapsed time, and throughput from
the same record.
The `hardware.per_rank` entries identify each worker's device and its peak
PyTorch CUDA allocation in bytes. Rank zero's peak includes final validation
when configured. A tracking failure leaves local results
and adds `tracking_error` to the run record.

For new 80/10/10 cohorts, compare DINOv3 and zero-shot Qwen on identical ordered
lists of fully resolved `validation` IDs, including hard negatives and
confirmed partial boxes. Set `validation_ids` explicitly to compute validation
loss during training. Lock the chosen settings before using identical fully
resolved `test` IDs for a final comparison. Existing runs can still use
`selection` as the comparison split.

On the shared BPIC2013 validation subset, compare `hard_negative_by_class`
in each model's `metrics.json`. A false alarm is an unmatched prediction of
the marked class with IoU ≥ 0.5 against a hard-negative region. Each detection
counts once, even if it overlaps multiple marked regions. The report also gives
the number of regions with a false alarm and their share of all marked regions
in the evaluated subset. The rate is `null` for a class with no marked regions.
Per-chart results link prediction indices to the affected annotation IDs.
Invalid model replies are reported separately.

For a pilot, aim for enough visible instances of both classes and confirmed
negatives to make per-class metrics interpretable. For a later QLoRA
comparison, report each model's selected training IDs from `run.json`. The
training cohorts can differ. Keep the validation and comparison IDs fixed.
Report counts for charts, instances, negatives, and source groups
alongside metrics. `run.json` records the selected cohort's hard-negative
instance counts under `cohort.hard_negatives_by_class`. Review explanations
for consistency with visible evidence.
[Evaluation code](../src/evaluation/metrics.py) · [Tracking code](../src/training/tracking.py)

### Call the same entry points from Python

```python
from dataclasses import replace
from pathlib import Path

from training.runs import RunConfig, evaluate_run, predict, train

training_output = Path("outputs/dino-api-head")
run = train(RunConfig.read(Path("dino-train.json")), training_output)
prediction_config = replace(
    RunConfig.read(Path("dino-predict.json")),
    checkpoint=str(training_output / run["checkpoint"]),
)
predict(prediction_config, Path("outputs/dino-api-predictions"))
scores = evaluate_run(
    prediction_config,
    Path("outputs/dino-api-predictions/predictions.json"),
    Path("outputs/dino-api-scores"),
)
print(scores["instance_level"])
```

For in-memory scoring, `evaluation.metrics.evaluate(samples, rows)` accepts
eligible `Sample` objects and one prediction row per sample. Each successful
row contains `sample_id`, `status: "ok"`, and a `predictions` list with `label`
and original-pixel `bbox_xyxy`, optionally with confidence or explanation.
For a saved run, `evaluate_run()` also verifies artifact identity and
produces the report files.

## Verify the pipeline locally

```bash
python -m pytest -q tests/experiments
```

The offline suite uses synthetic reviewed charts and tiny local checkpoints.
It covers loading, model targets and gradients, predictions, scoring,
split isolation, and local MLflow tracking. Use reviewed source data and
the intended hardware for pretrained-model quality, CUDA QLoRA smoke
tests, and final performance measurements.
