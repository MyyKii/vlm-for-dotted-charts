"""Regular entry points for chart training, inference, and evaluation."""

import hashlib
import json
import math
import platform
import subprocess
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import version
from pathlib import Path
from random import Random
from time import perf_counter

from training.dataset import LABELS, SPLITS, ChartDataset, Sample, Split, load_dataset
from training.tracking import log_run

DINO_FEATURE_CACHE_BYTES = 64 * 1024**2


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
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.steps is not None and (type(self.steps) is not int or self.steps <= 0):
            raise ValueError("steps must be a positive integer")
        if (
            type(self.gradient_accumulation_steps) is not int
            or self.gradient_accumulation_steps <= 0
        ):
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        if (
            type(self.learning_rate) not in (int, float)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive and finite")
        if type(self.overlay_limit) is not int or self.overlay_limit < 0:
            raise ValueError("overlay_limit must be a nonnegative integer")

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
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Run output already exists: {output}")


def _identity(dataset: ChartDataset, config: RunConfig, samples: tuple[Sample, ...]) -> dict:
    return {
        "schema_version": 1,
        "dataset_version": dataset.dataset_version,
        "annotation_policy_version": dataset.annotation_policy_version,
        "dataset_sha256": dataset.manifest_sha256,
        "split": config.split,
        "sample_ids": [sample.sample_id for sample in samples],
    }


def _run_record(config: RunConfig, samples: tuple[Sample, ...], output: Path) -> dict:
    settings = asdict(config)
    settings.pop("tracking_uri")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        "config": settings,
        "output": str(output.resolve()),
        "git_commit": commit,
        "software_versions": {
            name: version(name)
            for name in ("torch", "torchvision", "transformers", "pillow", "scipy")
        },
        "cohort": {
            "charts": len(samples),
            "image_hashes": len({s.image_sha256 for s in samples}),
            "source_groups": sorted({s.split_group_id for s in samples}),
            "verified_negatives": sum(not s.targets for s in samples),
            "instances_by_class": {
                label: sum(i.label == label for s in samples for i in s.targets) for label in LABELS
            },
        },
    }


def _device(name: str):
    import torch

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return device


def _hardware(device) -> dict:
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


def _fit(model, samples: tuple[Sample, ...], loss_for, config: RunConfig) -> list[float]:
    import torch

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
    rng = Random(config.seed)
    order = list(samples)
    losses = []
    model.train()
    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for batch in range(config.gradient_accumulation_steps):
            index = step * config.gradient_accumulation_steps + batch
            if index % len(order) == 0:
                rng.shuffle(order)
            loss = loss_for(order[index % len(order)]) / config.gradient_accumulation_steps
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at step {step + 1}")
            loss.backward()
            step_loss += float(loss.detach())
        if step == 0:
            gradients = [p.grad for p in trainable if p.grad is not None]
            if not any(g.ne(0).any() for g in gradients) or any(
                not torch.isfinite(g).all() for g in gradients
            ):
                raise ValueError(
                    "The first training step produced missing, zero, or nonfinite gradients"
                )
        optimizer.step()
        losses.append(step_loss)
    return losses


def train(config: RunConfig, output: Path) -> dict:
    """Train a DINOv3 head or Qwen LoRA adapter on the selected training subset."""
    import torch

    if config.split != "train" or config.steps is None:
        raise ValueError("Training requires the train split and an explicit step budget")
    if config.model == "qwen" and config.device.split(":")[0] != "cuda":
        raise ValueError("Qwen QLoRA requires a CUDA device with bitsandbytes support")
    if config.model == "qwen" and config.checkpoint is not None:
        raise ValueError(
            "Set the Qwen base in model_options for training and the adapter for predict"
        )
    dataset = config.load()
    samples = dataset.select("train", config.sample_ids)
    validation = (
        dataset.select("validation", config.validation_ids)
        if config.validation_ids is not None
        else ()
    )
    device = _device(config.device)
    _check_output(output)
    torch.manual_seed(config.seed)
    if config.model == "dinov3":
        from training.dinov3 import DinoConfig, load_dino

        settings = DinoConfig(**config.model_options)
        model = load_dino(settings, device, Path(config.checkpoint) if config.checkpoint else None)
        effective = asdict(settings) | model.base_identity | {"mean": model.mean, "std": model.std}
    else:
        from training.qwen import PROMPT_VERSION, task_prompt
        from training.qwen_lora import QLoRAConfig, load_qlora, supervised_inputs

        settings = QLoRAConfig(**config.model_options)
        model, processor, lora = load_qlora(settings, device)
        effective = (
            asdict(settings)
            | lora
            | {"prompt_version": PROMPT_VERSION, "prompt": task_prompt(settings.explanations)}
        )

    transforms = {}
    cached_features = {}
    remaining_cache_bytes = (
        DINO_FEATURE_CACHE_BYTES
        if config.model == "dinov3"
        and device.type == "cpu"
        and config.steps * config.gradient_accumulation_steps
        > len({sample.image_sha256 for sample in samples})
        else 0
    )

    def loss_for(sample):
        nonlocal remaining_cache_bytes
        if config.model == "dinov3":
            encoded = cached_features.get(sample.image_sha256)
            if encoded is None:
                with sample.load_image() as image:
                    encoded = model.encode_image(image)
                if remaining_cache_bytes and model.training:
                    size = encoded[0].untyped_storage().nbytes()
                    if size <= remaining_cache_bytes:
                        cached_features[sample.image_sha256] = encoded
                        remaining_cache_bytes -= size
            features, transform = encoded
            loss = model.loss_from_features(features, transform, sample.targets)
        else:
            with sample.load_image() as image:
                inputs, transform = supervised_inputs(processor, image, sample, settings)
            loss = model(
                **inputs.to(device), logits_to_keep=inputs["labels"].shape[-1], use_cache=False
            ).loss
        transforms[sample.sample_id] = asdict(transform)
        return loss

    started = perf_counter()
    losses = _fit(model, samples, loss_for, config)
    model.eval()
    with torch.inference_mode():
        validation_loss = (
            sum(float(loss_for(sample)) for sample in validation) / len(validation)
            if validation
            else None
        )
    if validation_loss is not None and not math.isfinite(validation_loss):
        raise ValueError("Nonfinite final validation loss")
    checkpoint = "head.pt" if config.model == "dinov3" else "adapter"
    output.mkdir(parents=True, exist_ok=False)
    if config.model == "dinov3":
        model.save_head(output / checkpoint)
    else:
        model.save_pretrained(output / checkpoint, save_embedding_layers=False)
    record = (
        _identity(dataset, config, samples)
        | _run_record(config, samples, output)
        | {
            "action": "train",
            "effective_model": effective,
            "hardware": _hardware(device),
            "losses": losses,
            "validation_loss": validation_loss,
            "validation_ids": [sample.sample_id for sample in validation],
            "transforms": transforms,
            "microbatch_size": 1,
            "seconds": perf_counter() - started,
            "checkpoint": checkpoint,
        }
    )
    metrics = {
        "train_loss_first": losses[0],
        "train_loss_last": losses[-1],
        "seconds": record["seconds"],
    }
    if validation_loss is not None:
        metrics["validation_loss"] = validation_loss
    record.update(log_run(config.tracking_uri, config.experiment_name, record, metrics))
    _write_json(output / "run.json", record)
    return record


def predict(config: RunConfig, output: Path) -> dict:
    """Run one model and save its canonical predictions, including invalid replies."""
    import torch

    dataset = config.load()
    samples = dataset.select(config.split, config.sample_ids)
    if config.model == "dinov3" and config.checkpoint is None:
        raise ValueError("DINOv3 inference requires a trained head checkpoint")
    device = _device(config.device)
    _check_output(output)
    torch.manual_seed(config.seed)

    if config.model == "dinov3":
        from training.dinov3 import DinoConfig, load_dino

        settings = DinoConfig(**config.model_options)
        checkpoint = Path(config.checkpoint)
        model = load_dino(settings, device, checkpoint).eval()
        effective = (
            asdict(settings)
            | model.base_identity
            | {
                "mean": model.mean,
                "std": model.std,
                "head_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            }
        )
    else:
        from training.qwen import (
            PROMPT_VERSION,
            QwenConfig,
            generate_qwen,
            load_qwen_assets,
            parse_qwen,
            task_prompt,
        )

        if config.checkpoint is None:
            settings = QwenConfig(**config.model_options)
            model, processor, revision = load_qwen_assets(settings, dtype="auto")
            model.to(device).eval()
            resolved = {"revision": revision}
        else:
            from training.qwen_lora import QLoRAConfig, load_qlora

            settings = QLoRAConfig(**config.model_options)
            model, processor, resolved = load_qlora(settings, device, Path(config.checkpoint))
        effective = (
            asdict(settings)
            | resolved
            | {
                "prompt_version": PROMPT_VERSION,
                "prompt": task_prompt(settings.explanations),
            }
        )

    rows = []
    for sample in samples:
        row = {"sample_id": sample.sample_id}
        start = perf_counter()
        try:
            with sample.load_image() as image:
                if config.model == "dinov3":
                    detections, transform = model.predict(image)
                else:
                    text, transform = generate_qwen(model, processor, image, settings, device)
                    row["raw_output"] = text
                row["transform"] = asdict(transform)
                if config.model == "qwen":
                    detections = parse_qwen(text, transform)
            row.update(status="ok", predictions=[asdict(item) for item in detections])
        except ValueError as error:
            row.update(status="invalid", error=str(error), predictions=[])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row["seconds"] = perf_counter() - start
        rows.append(row)

    duration = sum(row["seconds"] for row in rows)
    timings = {"seconds": duration, "mean_seconds_per_image": duration / len(rows)}
    record = (
        _identity(dataset, config, samples)
        | _run_record(config, samples, output)
        | timings
        | {
            "action": "predict",
            "effective_model": effective,
            "hardware": _hardware(device),
        }
    )
    output.mkdir(parents=True, exist_ok=False)
    record.update(log_run(config.tracking_uri, config.experiment_name, record, timings))
    _write_json(output / "predictions.json", record | {"samples": rows})
    _write_json(output / "run.json", record)
    return record


def evaluate_run(config: RunConfig, predictions: Path, output: Path) -> dict:
    """Score a saved run on its exact annotated subset and write error overlays."""
    from evaluation.metrics import evaluate
    from rendering.overlays import draw_boxes

    dataset = config.load()
    samples = dataset.select(config.split, config.sample_ids)
    prediction_bytes = predictions.read_bytes()
    record = json.loads(prediction_bytes)
    identity = _identity(dataset, config, samples)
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
    by_id = {row["sample_id"]: row for row in rows} if config.overlay_limit else {}
    overlays = []
    for sample, detail in zip(samples, metrics["samples"], strict=True):
        if len(overlays) == config.overlay_limit:
            break
        if not detail["has_errors"]:
            continue
        detections = by_id[sample.sample_id]["predictions"] if detail["error"] is None else ()
        boxes = [(item.bbox_xyxy, f"Truth {item.label}", "#00754a") for item in sample.targets]
        boxes += [
            (item["bbox_xyxy"], f"Prediction {item['label']}", "#cc2244") for item in detections
        ]
        with sample.load_image() as image:
            overlay = draw_boxes(image, boxes)
        filename = f"{sample.sample_id}.png"
        (output / "errors").mkdir(exist_ok=True)
        overlay.save(output / "errors" / filename)
        overlays.append(f"errors/{filename}")

    _write_json(output / "metrics.json", metrics)
    run = (
        identity
        | _run_record(config, samples, output)
        | {
            "action": "evaluate",
            "predictions": str(predictions.resolve()),
            "predictions_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
            "prediction_run_id": record.get("mlflow_run_id"),
            "hardware": record.get("hardware", {}),
            "effective_model": record["effective_model"],
            "overlays": overlays,
            "metrics_path": "metrics.json",
        }
    )
    scalars = {
        f"{level}.{label}.{name}": value
        for level in ("chart_level", "instance_level")
        for label, scores in metrics[level].items()
        for name, value in scores.items()
    }
    scalars.update(
        invalid_outputs=len(metrics["invalid_outputs"]),
        negative_charts_with_fp=metrics["negative_charts_with_fp"],
    )
    run.update(log_run(config.tracking_uri, config.experiment_name, run, scalars))
    _write_json(output / "run.json", run)
    return metrics
