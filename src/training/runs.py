"""Regular entry points for chart training, inference, and evaluation."""

import hashlib
import json
import math
import os
import platform
import subprocess
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from random import Random
from time import perf_counter
from typing import TYPE_CHECKING

from training.dataset import (
    LABELS,
    SPLITS,
    TARGET_POLICY_VERSION,
    ChartDataset,
    Sample,
    Split,
    load_dataset,
)
from training.tracking import log_run

if TYPE_CHECKING:
    import torch

    from training.dinov3 import DinoDetector
    from training.image_space import ImageTransform


@dataclass(frozen=True)
class RunConfig:
    dataset: str
    root: str = "."
    split: Split = "train"
    sample_ids: list[str] | None = None
    model: str = "dinov3"
    model_options: dict = field(default_factory=dict)
    checkpoint: str | None = None
    device: str = "cpu"
    seed: int = 42
    steps: int | None = None
    learning_rate: float = 0.001
    gradient_accumulation_steps: int = 1
    microbatch_size: int = 1
    distributed: bool = False
    dino_feature_cache_mib: int = 0
    validation_ids: list[str] | None = None
    overlay_limit: int = 16
    tracking_uri: str | None = None
    experiment_name: str = "dotted-chart-detection"

    def __post_init__(self) -> None:
        if self.model not in ("dinov3", "qwen") or not isinstance(self.model_options, dict):
            raise ValueError("Choose dinov3 or qwen and supply model_options as an object")
        if self.split not in SPLITS:
            raise ValueError(f"Unknown split {self.split!r}")
        for ids in (self.sample_ids, self.validation_ids):
            if ids is not None and (
                not isinstance(ids, list) or not all(isinstance(s, str) for s in ids)
            ):
                raise ValueError("Sample subsets must be lists of ID strings")
        positive = ("steps", "gradient_accumulation_steps", "microbatch_size")
        for name in (*positive, "seed", "overlay_limit", "dino_feature_cache_mib"):
            value = getattr(self, name)
            if value is None and name == "steps":
                continue
            minimum = 1 if name in positive else 0
            if type(value) is not int or value < minimum:
                requirement = "positive" if minimum else "nonnegative"
                raise ValueError(f"{name} must be a {requirement} integer")
        if type(self.distributed) is not bool:
            raise ValueError("distributed must be a boolean")
        if (
            type(self.learning_rate) not in (int, float)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive and finite")

    @classmethod
    def read(cls, path: Path) -> "RunConfig":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def load(self) -> ChartDataset:
        return load_dataset(self.dataset, root=self.root)


def _write_json(path: Path, record: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")


def _check_output(output: Path) -> None:
    if os.path.lexists(output):
        raise FileExistsError(f"Run output already exists: {output}")


def _dataset_identity(
    dataset: ChartDataset, config: RunConfig, samples: tuple[Sample, ...]
) -> dict:
    return {
        "schema_version": 1,
        "dataset_version": dataset.dataset_version,
        "annotation_policy_version": dataset.annotation_policy_version,
        "dataset_sha256": dataset.manifest_sha256,
        "split": config.split,
        "sample_ids": [sample.sample_id for sample in samples],
        "target_policy_version": TARGET_POLICY_VERSION,
    }


def _build_run_metadata(
    identity: dict, config: RunConfig, samples: tuple[Sample, ...], output: Path
) -> dict:
    recorded_config = asdict(config)
    recorded_config.pop("tracking_uri")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    images, source_groups = set(), set()
    instance_counts = Counter()
    hard_negative_counts = Counter()
    verified_negatives = 0
    for sample in samples:
        images.add(sample.image_sha256)
        source_groups.add(sample.split_group_id)
        targets = sample.targets
        verified_negatives += not targets and sample.is_resolved
        instance_counts.update(item.label for item in targets)
        hard_negative_counts.update(item.label for item in sample.hard_negatives)
    return identity | {
        "config": recorded_config,
        "output": str(output.resolve()),
        "git_commit": commit,
        "software_versions": {
            name: version(name)
            for name in ("torch", "torchvision", "transformers", "pillow", "scipy")
        },
        "cohort": {
            "charts": len(samples),
            "image_hashes": len(images),
            "source_groups": sorted(source_groups),
            "verified_negatives": verified_negatives,
            "instances_by_class": {label: instance_counts[label] for label in LABELS},
            "hard_negatives_by_class": {label: hard_negative_counts[label] for label in LABELS},
        },
    }


def _resolve_device(name: str):
    import torch

    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device cuda:{index} is outside the visible GPU allocation")
        device = torch.device("cuda", index)
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return device


@contextmanager
def _training_process(config: RunConfig) -> Iterator[tuple["torch.device", int, int]]:
    import torch

    if not config.distributed:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise ValueError("Set distributed to true for training with multiple torchrun workers")
        yield _resolve_device(config.device), 0, 1
        return

    environment = ("LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    if not all(name in os.environ for name in environment):
        raise ValueError("Launch distributed DINOv3 training with torchrun")
    device_type = torch.device(config.device).type
    if device_type not in ("cuda", "cpu"):
        raise ValueError("Distributed DINOv3 training requires CUDA or CPU")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = _resolve_device(f"cuda:{local_rank}" if device_type == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    backend = "nccl" if device.type == "cuda" else "gloo"
    torch.distributed.init_process_group(
        backend, device_id=device if device.type == "cuda" else None
    )
    try:
        yield device, torch.distributed.get_rank(), torch.distributed.get_world_size()
    finally:
        torch.distributed.destroy_process_group()


def _hardware_info(device) -> dict:
    import torch

    hardware = {
        "device": str(device),
        "platform": platform.platform(),
        "cuda": torch.version.cuda,
        "peak_vram_bytes": None,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        hardware.update(
            gpu=properties.name,
            gpu_memory_bytes=properties.total_memory,
            peak_vram_bytes=torch.cuda.max_memory_allocated(device),
        )
    return hardware


def _synchronize(device: "torch.device") -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _iter_training_batches(
    samples: tuple[Sample, ...], size: int, seed: int
) -> Iterator[list[Sample]]:
    order = list(samples)
    rng = Random(seed)
    while True:
        rng.shuffle(order)
        for start in range(0, len(order) - size + 1, size):
            yield order[start : start + size]


def _train_steps(
    model, batches: Iterator[list[Sample]], batch_loss, config: RunConfig, world_size: int
) -> list[float]:
    import torch

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
    losses = []
    model.train()
    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=trainable[0].device)
        for batch_index in range(config.gradient_accumulation_steps):
            sync = world_size == 1 or batch_index + 1 == config.gradient_accumulation_steps
            with nullcontext() if sync else model.head.no_sync():
                loss = batch_loss(next(batches)) / config.gradient_accumulation_steps
                if world_size == 1 and not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite training loss at step {step + 1}")
                loss.backward()
            step_loss += loss.detach()
        if world_size > 1:
            torch.distributed.all_reduce(step_loss)
            step_loss /= world_size
        loss_value = float(step_loss)
        if not math.isfinite(loss_value):
            raise ValueError(f"Nonfinite training loss at step {step + 1}")
        if step == 0:
            gradients = [p.grad for p in trainable if p.grad is not None]
            # A fully masked DINOv3 step can legitimately have zero loss and gradients.
            requires_signal = config.model != "dinov3" or loss_value != 0
            if (
                not gradients
                or any(not torch.isfinite(g).all() for g in gradients)
                or (requires_signal and not any(g.ne(0).any() for g in gradients))
            ):
                raise ValueError(
                    "The first training step produced missing, zero, or nonfinite gradients"
                )
        optimizer.step()
        losses.append(loss_value)
    return losses


def train(config: RunConfig, output: Path) -> dict | None:
    """Train on the selected subset and return the run record on rank zero."""
    if config.split != "train" or config.steps is None:
        raise ValueError("Training requires the train split and an explicit step budget")
    if config.model == "qwen":
        if config.distributed:
            raise ValueError("Distributed training is supported for DINOv3")
        if config.model_options.get("explanations") is True:
            raise ValueError("Qwen training has no explanation targets. Set explanations to false.")
        if config.device.split(":")[0] != "cuda":
            raise ValueError("Qwen QLoRA requires a CUDA device with bitsandbytes support")
        if config.checkpoint is not None:
            raise ValueError(
                "Set the Qwen base in model_options for training and the adapter for predict"
            )
        if config.microbatch_size != 1:
            raise ValueError("Qwen training requires microbatch_size 1")
    _check_output(output)
    dataset = config.load()
    with _training_process(config) as (device, rank, world_size):
        return _train(config, output, dataset, device, rank, world_size)


def _load_run_dino(config: RunConfig, device):
    from training.dinov3 import DinoConfig, load_dino

    model_config = DinoConfig(**config.model_options)
    model = load_dino(model_config, device, Path(config.checkpoint) if config.checkpoint else None)
    metadata = asdict(model_config) | model.base_identity | {"mean": model.mean, "std": model.std}
    return model, metadata


def _load_run_qwen(config: RunConfig, device, *, training: bool = False):
    from training.qwen import PROMPT_VERSION, QwenConfig, load_qwen_assets, task_prompt

    if training or config.checkpoint is not None:
        from training.qwen_lora import QLoRAConfig, load_qlora

        model_config = QLoRAConfig(**config.model_options)
        adapter = Path(config.checkpoint) if config.checkpoint is not None else None
        model, processor, metadata = load_qlora(model_config, device, adapter)
    else:
        model_config = QwenConfig(**config.model_options)
        model, processor, revision = load_qwen_assets(model_config, dtype="auto")
        model.to(device).eval()
        metadata = {"revision": revision}
    model_metadata = asdict(model_config) | metadata
    model_metadata["prompt_version"] = PROMPT_VERSION
    model_metadata["prompt"] = task_prompt(model_config.explanations)
    return model, processor, model_config, model_metadata


def _dino_batch_loss(
    batch: list[Sample],
    *,
    model: "DinoDetector",
    device,
    transforms,
    cache,
    cache_budget: int,
    cache_stats: dict[str, int],
) -> "torch.Tensor":
    import torch

    feature_entries = [cache.get(sample.image_sha256) if cache else None for sample in batch]
    missing_indices = [index for index, entry in enumerate(feature_entries) if entry is None]
    missing_count = len(missing_indices)
    cache_stats["misses"] += missing_count
    cache_stats["hits"] += len(batch) - missing_count
    if missing_indices:
        pixel_batch, missing_transforms = [], []
        for sample_idx in missing_indices:
            with batch[sample_idx].load_image() as image:
                pixel_values, transform = model.preprocess_image(image)
            pixel_batch.append(pixel_values)
            missing_transforms.append(transform)
        features = model.extract_features(torch.cat(pixel_batch))
        cache_stats["encoder_forwards"] += 1
        cache_stats["encoder_charts"] += missing_count
        for sample_idx, feature, transform in zip(
            missing_indices, features, missing_transforms, strict=True
        ):
            feature_entries[sample_idx] = feature, transform
            remaining_bytes = cache_budget - cache_stats["bytes"]
            feature_bytes = feature.nbytes if model.training and remaining_bytes > 0 else 0
            image_sha256 = batch[sample_idx].image_sha256
            if 0 < feature_bytes <= remaining_bytes and image_sha256 not in cache:
                cache[image_sha256] = (feature.to("cpu", copy=True), transform)
                cache_stats["bytes"] += feature_bytes
    feature_grids, batch_transforms = zip(*feature_entries, strict=True)
    if missing_count != len(batch):
        features = torch.stack([grid.to(device) for grid in feature_grids])
    for sample, transform in zip(batch, batch_transforms, strict=True):
        transforms[sample.sample_id] = transform
    return model.loss_from_features(
        features,
        batch_transforms,
        [sample.targets for sample in batch],
        [sample.unresolved_instances for sample in batch],
        hard_negatives=[sample.hard_negatives for sample in batch],
    )


def _qwen_batch_loss(
    batch: list[Sample], *, model, processor, model_config, device, transforms
) -> "torch.Tensor":
    from training.qwen_lora import prepare_training_inputs

    (sample,) = batch
    with sample.load_image() as image:
        inputs, transforms[sample.sample_id] = prepare_training_inputs(
            processor, image, sample, model_config
        )
    return model(
        **inputs.to(device), logits_to_keep=inputs["labels"].shape[-1], use_cache=False
    ).loss


def _train(
    config: RunConfig,
    output: Path,
    dataset: ChartDataset,
    device: "torch.device",
    rank: int,
    world_size: int,
) -> dict | None:
    import torch

    samples = dataset.select("train", config.sample_ids, allow_unresolved=config.model == "dinov3")
    microbatch_size = config.microbatch_size
    global_microbatch_size = microbatch_size * world_size
    effective_batch_size = global_microbatch_size * config.gradient_accumulation_steps
    if len(samples) < global_microbatch_size:
        raise ValueError(
            f"Training requires at least {global_microbatch_size} eligible charts "
            "per global microbatch"
        )
    validation_ids = config.validation_ids
    validation = dataset.select("validation", validation_ids) if validation_ids is not None else ()
    torch.manual_seed(config.seed)
    transforms: dict[str, ImageTransform] = {}
    cache_stats = None
    if config.model == "dinov3":
        model, model_metadata = _load_run_dino(config, device)
        if world_size > 1:
            model.head = torch.nn.parallel.DistributedDataParallel(
                model.head,
                device_ids=[device.index] if device.type == "cuda" else None,
                broadcast_buffers=False,
            )
        cache_stats = dict.fromkeys(
            ("hits", "misses", "bytes", "encoder_forwards", "encoder_charts"), 0
        )
        batch_loss = partial(
            _dino_batch_loss,
            model=model,
            device=device,
            transforms=transforms,
            cache={},
            cache_budget=config.dino_feature_cache_mib * 1024**2,
            cache_stats=cache_stats,
        )
        checkpoint, save_checkpoint = "head.pt", model.save_head
    else:
        model, processor, model_config, model_metadata = _load_run_qwen(
            config, device, training=True
        )
        batch_loss = partial(
            _qwen_batch_loss,
            model=model,
            processor=processor,
            model_config=model_config,
            device=device,
            transforms=transforms,
        )
        checkpoint = "adapter"
        save_checkpoint = partial(model.save_pretrained, save_embedding_layers=False)

    rank_slice = slice(rank * microbatch_size, (rank + 1) * microbatch_size)
    global_batches = _iter_training_batches(samples, global_microbatch_size, config.seed)
    batches = (batch[rank_slice] for batch in global_batches)
    _synchronize(device)
    started = perf_counter()
    losses = _train_steps(model, batches, batch_loss, config, world_size)
    _synchronize(device)
    local_worker = {
        "transforms": transforms,
        "training_seconds": perf_counter() - started,
        "hardware": _hardware_info(device) | {"rank": rank},
        "feature_cache": cache_stats.copy() if cache_stats is not None else None,
    }
    if world_size > 1:
        workers = [None] * world_size if rank == 0 else None
        torch.distributed.gather_object(local_worker, workers)
        if rank != 0:
            return None
        for worker in workers[1:]:
            transforms.update(worker["transforms"])
        model.head = model.head.module
    else:
        workers = [local_worker]

    # Rank zero validates the unwrapped model and publishes the run.
    model.eval()
    metrics = {"train_loss_first": losses[0], "train_loss_last": losses[-1]}
    validation_loss = None
    if validation:
        validation_batches = (
            validation[start : start + microbatch_size]
            for start in range(0, len(validation), microbatch_size)
        )
        with torch.inference_mode():
            total_loss = sum(float(batch_loss(batch)) * len(batch) for batch in validation_batches)
        validation_loss = total_loss / len(validation)
        if not math.isfinite(validation_loss):
            raise ValueError("Nonfinite final validation loss")
        metrics["validation_loss"] = validation_loss
        if device.type == "cuda":
            workers[0]["hardware"]["peak_vram_bytes"] = torch.cuda.max_memory_allocated(device)
    per_rank = [entry["hardware"] for entry in workers]
    training_seconds = max(entry["training_seconds"] for entry in workers)
    output.mkdir(parents=True, exist_ok=False)
    save_checkpoint(output / checkpoint)
    identity = _dataset_identity(dataset, config, samples)
    record = _build_run_metadata(identity, config, samples, output) | {
        "action": "train",
        "effective_model": model_metadata,
        "hardware": per_rank[0] | {"per_rank": per_rank},
        "losses": losses,
        "validation_loss": validation_loss,
        "validation_ids": [sample.sample_id for sample in validation],
        "transforms": {sample_id: asdict(transform) for sample_id, transform in transforms.items()},
        "microbatch_size": microbatch_size,
        "world_size": world_size,
        "effective_batch_size": effective_batch_size,
        "training_seconds": training_seconds,
        "charts_per_second": len(losses) * effective_batch_size / training_seconds,
        "seconds": perf_counter() - started,
        "checkpoint": checkpoint,
    }
    metrics.update(seconds=record["seconds"], charts_per_second=record["charts_per_second"])
    if workers[0]["feature_cache"] is not None:
        per_rank_cache = [entry["feature_cache"] for entry in workers]
        record["feature_cache"] = {
            key: sum(stats[key] for stats in per_rank_cache) for key in per_rank_cache[0]
        } | {"per_rank": per_rank_cache}
    record.update(log_run(config.tracking_uri, config.experiment_name, record, metrics))
    _write_json(output / "run.json", record)
    return record


def predict(config: RunConfig, output: Path) -> dict:
    """Run one model and save its canonical predictions, including invalid replies."""
    import torch

    _check_output(output)
    dataset = config.load()
    samples = dataset.select(config.split, config.sample_ids)
    if config.model == "dinov3" and config.checkpoint is None:
        raise ValueError("DINOv3 inference requires a trained head checkpoint")
    device = _resolve_device(config.device)
    torch.manual_seed(config.seed)

    if config.model == "dinov3":
        model, model_metadata = _load_run_dino(config, device)
        predict_image = model.eval().predict
        model_metadata["head_sha256"] = hashlib.sha256(
            Path(config.checkpoint).read_bytes()
        ).hexdigest()
    else:
        from training.qwen import generate_qwen, parse_qwen

        model, processor, model_config, model_metadata = _load_run_qwen(config, device)
        predict_image = partial(generate_qwen, model, processor, config=model_config, device=device)

    prediction_records = []
    for sample in samples:
        row = {"sample_id": sample.sample_id}
        start = perf_counter()
        try:
            with sample.load_image() as image:
                model_output, transform = predict_image(image)
            row["transform"] = asdict(transform)
            if isinstance(model_output, str):
                row["raw_output"] = model_output
                model_output = parse_qwen(model_output, transform)
            row.update(status="ok", predictions=[asdict(item) for item in model_output])
        except ValueError as error:
            row.update(status="invalid", error=str(error), predictions=[])
        _synchronize(device)
        row["seconds"] = perf_counter() - start
        prediction_records.append(row)

    duration = sum(row["seconds"] for row in prediction_records)
    timings = {"seconds": duration, "mean_seconds_per_image": duration / len(prediction_records)}
    identity = _dataset_identity(dataset, config, samples)
    record = _build_run_metadata(identity, config, samples, output)
    record.update(
        timings, action="predict", effective_model=model_metadata, hardware=_hardware_info(device)
    )
    output.mkdir(parents=True, exist_ok=False)
    record.update(log_run(config.tracking_uri, config.experiment_name, record, timings))
    _write_json(output / "predictions.json", record | {"samples": prediction_records})
    _write_json(output / "run.json", record)
    return record


def _write_error_overlays(
    output: Path, samples: tuple[Sample, ...], rows: list[dict], details: list[dict], limit: int
) -> list[str]:
    from rendering.overlays import draw_boxes

    if not limit:
        return []
    by_id = {row["sample_id"]: row for row in rows}
    errors = (
        (sample, detail)
        for sample, detail in zip(samples, details, strict=True)
        if detail["has_errors"]
    )
    overlays = []
    for sample, detail in islice(errors, limit):
        detections = by_id[sample.sample_id]["predictions"] if detail["error"] is None else ()
        boxes = [(item.bbox_xyxy, f"Truth {item.label}", "#00754a") for item in sample.targets]
        boxes += [
            (item.bbox_xyxy, f"Hard negative {item.label}", "#ad6800")
            for item in sample.hard_negatives
        ]
        boxes += [
            (item["bbox_xyxy"], f"Prediction {item['label']}", "#cc2244") for item in detections
        ]
        with sample.load_image() as image:
            overlay = draw_boxes(image, boxes)
        path = f"errors/{sample.sample_id}.png"
        if not overlays:
            (output / "errors").mkdir()
        overlay.save(output / path)
        overlays.append(path)
    return overlays


def evaluate_run(config: RunConfig, predictions: Path, output: Path) -> dict:
    """Score a saved run on its exact annotated subset and write error overlays."""
    from evaluation.metrics import evaluate

    _check_output(output)
    dataset = config.load()
    samples = dataset.select(config.split, config.sample_ids)
    prediction_bytes = predictions.read_bytes()
    record = json.loads(prediction_bytes)
    identity = _dataset_identity(dataset, config, samples)
    for key, value in identity.items():
        if record.get(key) != value:
            raise ValueError(f"Predictions differ from the requested evaluation in {key}")
    prediction_config = record.get("config")
    fields = ("model", "model_options", "checkpoint", "device", "seed")
    if not isinstance(prediction_config, dict) or not prediction_config.keys() >= set(fields):
        raise ValueError(f"Saved prediction config must include {', '.join(fields)}")
    config = replace(config, **{name: prediction_config[name] for name in fields})
    rows = record["samples"]
    metrics = evaluate(samples, rows)
    output.mkdir(parents=True, exist_ok=False)
    overlays = _write_error_overlays(
        output, samples, rows, metrics["samples"], config.overlay_limit
    )
    _write_json(output / "metrics.json", metrics)
    run = _build_run_metadata(identity, config, samples, output) | {
        "action": "evaluate",
        "predictions": str(predictions.resolve()),
        "predictions_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
        "prediction_run_id": record.get("mlflow_run_id"),
        "hardware": record.get("hardware", {}),
        "effective_model": record["effective_model"],
        "overlays": overlays,
        "metrics_path": "metrics.json",
    }
    scalar_metrics = {
        f"{level}.{label}.{name}": value
        for level in (
            "chart_level",
            "instance_level",
            "instance_level_iou_75",
            "hard_negative_by_class",
        )
        for label, scores in metrics[level].items()
        for name, value in scores.items()
        if value is not None
    }
    scalar_metrics.update(
        invalid_outputs=len(metrics["invalid_outputs"]),
        negative_charts_with_fp=metrics["negative_charts_with_fp"],
    )
    run.update(log_run(config.tracking_uri, config.experiment_name, run, scalar_metrics))
    _write_json(output / "run.json", run)
    return metrics
