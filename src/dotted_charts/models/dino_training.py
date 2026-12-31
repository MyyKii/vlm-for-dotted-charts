"""Direct PyTorch training, validation and checkpoints for the DINOv3 head."""

import json
import os
import random
import resource
import sys
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from hashlib import file_digest
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader
from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

from dotted_charts.data.patterns import PATTERN_KINDS
from dotted_charts.data.samples import Sample, load_sample_image
from dotted_charts.evaluation import PRIMARY_IOU, evaluate
from dotted_charts.models.dino import (
    Backbone,
    DetectionConfig,
    DinoConfig,
    LossConfig,
    PatchHead,
    _positive_int,
    assign_targets,
    build_head,
    load_backbone,
    loss_sums,
    predict_chart,
    prepare_image,
)
from dotted_charts.models.image_space import ImageTransform
from dotted_charts.models.predictions import ChartPrediction


@dataclass(frozen=True)
class ExecutionConfig:
    device: str = "auto"
    precision: str = "fp32"
    quantization: str = "none"

    def __post_init__(self):
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("device must be auto, cpu, cuda or mps")
        if self.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError("precision must be fp32, bf16 or fp16")
        if self.quantization != "none":
            raise ValueError("DINOv3 requires quantization=none")

    def resolve(self) -> torch.device:
        name = self.device
        if name == "auto":
            name = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        if name == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch environment")
        if name == "mps":
            if not torch.backends.mps.is_available():
                raise ValueError("MPS is unavailable in this PyTorch environment")
            if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
                raise ValueError("DINOv3 requires PYTORCH_ENABLE_MPS_FALLBACK to be unset or 0")
        if self.precision != "fp32" and name != "cuda":
            raise ValueError("Mixed precision is currently configured only for CUDA")
        if self.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("Native CUDA BF16 is unavailable")
        return (
            torch.device(name, torch.cuda.current_device())
            if name == "cuda"
            else torch.device(name)
        )

    def autocast(self):
        if self.precision == "fp32":
            return nullcontext()
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        return torch.autocast("cuda", dtype=dtype)


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    epochs: int = 1
    max_steps: int | None = None
    batch_size: int = 1
    accumulation: int = 1
    learning_rate: float = 0.0001
    scheduler: str = "constant"
    warmup_steps: int = 0
    weight_decay: float = 0.01
    gradient_clip: float | None = 1.0
    patience: int | None = None

    def __post_init__(self):
        for name in ("epochs", "batch_size", "accumulation"):
            _positive_int(getattr(self, name), name)
        for name in ("max_steps", "patience"):
            if (value := getattr(self, name)) is not None:
                _positive_int(value, name)
        for name in ("seed", "warmup_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.seed >= 2**64:
            raise ValueError("seed must fit in an unsigned 64-bit integer")
        if self.scheduler not in ("constant", "cosine"):
            raise ValueError("scheduler must be constant or cosine")
        for name in ("learning_rate", "weight_decay", "gradient_clip"):
            value = getattr(self, name)
            if name == "gradient_clip" and value is None:
                continue
            if (
                type(value) not in (int, float)
                or not isfinite(value)
                or value < 0
                or (value == 0 and name != "weight_decay")
            ):
                raise ValueError(f"Invalid {name}")


@dataclass(frozen=True)
class TrainingPlan:
    model: DinoConfig
    execution: ExecutionConfig
    training: TrainingConfig
    loss: LossConfig
    detection: DetectionConfig


@dataclass
class Measurements:
    device: torch.device
    started: float = field(default_factory=perf_counter)
    feature_seconds: float = 0.0
    mps_tensor_peak: int = 0
    mps_driver_peak: int = 0

    def __post_init__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
            self.mps_tensor_peak = max(self.mps_tensor_peak, torch.mps.current_allocated_memory())
            self.mps_driver_peak = max(self.mps_driver_peak, torch.mps.driver_allocated_memory())

    def features(self, source: Callable[[Tensor], Tensor], pixels: Tensor) -> Tensor:
        self.synchronize()
        started = perf_counter()
        result = source(pixels)
        self.synchronize()
        self.feature_seconds += perf_counter() - started
        return result

    def report(self) -> dict:
        self.synchronize()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result = dict(
            wall_seconds=perf_counter() - self.started,
            feature_seconds=self.feature_seconds,
            process_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        )
        if self.device.type == "mps":
            result.update(
                mps_sampled_tensor_peak_bytes=self.mps_tensor_peak,
                mps_sampled_driver_peak_bytes=self.mps_driver_peak,
            )
        elif self.device.type == "cuda":
            result.update(
                cuda_peak_tensor_bytes=torch.cuda.max_memory_allocated(self.device),
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
            )
        return result


def _prepare(
    sample: Sample, image: Image.Image, backbone: Backbone, model: DinoConfig
) -> tuple[Tensor, ImageTransform]:
    if image.size != (sample.width, sample.height):
        raise ValueError(f"{sample.chart_id}: PNG dimensions differ from the sample manifest")
    return prepare_image(image, backbone.processor, model.input_size, backbone.patch_size)


def _forward(
    pixels: Sequence[Tensor],
    backbone: Backbone,
    head: PatchHead,
    execution: ExecutionConfig,
    measurements: Measurements,
) -> Tensor:
    batch = torch.stack(list(pixels)).to(measurements.device)
    with execution.autocast():
        return head(measurements.features(backbone.features, batch))


@torch.no_grad()
def infer(
    samples: Sequence[Sample],
    backbone: Backbone,
    head: PatchHead,
    model: DinoConfig,
    execution: ExecutionConfig,
    detection: DetectionConfig,
    measurements: Measurements,
    *,
    batch_size: int,
    rasters: set | None = None,
) -> list[ChartPrediction]:
    head.eval()
    records = {}
    for batch in DataLoader(samples, batch_size=batch_size, collate_fn=list):
        charts, pixels, transforms = [], [], []
        for sample in batch:
            try:
                image = load_sample_image(sample)
            except OSError as error:
                records[sample.chart_id] = ChartPrediction(sample.chart_id, errors=(str(error),))
                continue
            with image:
                tensor, transform = _prepare(sample, image, backbone, model)
            charts.append(sample)
            pixels.append(tensor)
            transforms.append(transform)
        if charts:
            if rasters is not None:
                rasters.update(transforms)
            output = _forward(pixels, backbone, head, execution, measurements).cpu()
            for sample, values, transform in zip(charts, output, transforms, strict=True):
                records[sample.chart_id] = predict_chart(
                    sample.chart_id,
                    values,
                    transform,
                    backbone.patch_size,
                    detection.confidence,
                    detection.nms_iou,
                )
    return [records[sample.chart_id] for sample in samples]


def checkpoint_contract(model: DinoConfig, backbone: Backbone) -> dict:
    return {
        "backend": "pytorch",
        "quantization": "none",
        "model": asdict(model),
        "processor": type(backbone.processor).__name__,
        "attention": "sdpa",
        "feature_layer": backbone.layer,
        "patch_size": backbone.patch_size,
        "channels": backbone.channels,
        "classes": PATTERN_KINDS,
    }


def _atomic_checkpoint(path: Path, payload: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        torch.save(payload, staged)
        staged.replace(path)


def _save_epoch(run_dir: Path, state: dict) -> None:
    with TemporaryDirectory(dir=run_dir) as scratch:
        staged = Path(scratch) / "training_metrics.json"
        staged.write_text(json.dumps(state["history"], allow_nan=False, indent=2) + "\n")
        staged.replace(run_dir / staged.name)
    _atomic_checkpoint(run_dir / "last.pt", state)


def read_checkpoint(path: Path, *, expected_sha256: str | None = None) -> dict:
    with path.open("rb") as stream:
        if expected_sha256 is not None:
            if file_digest(stream, "sha256").hexdigest() != expected_sha256:
                raise ValueError(f"Best checkpoint hash does not match the published run: {path}")
            stream.seek(0)
        state = torch.load(stream, weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or not {"contract", "head"} <= state.keys():
        raise ValueError(f"Invalid DINOv3 checkpoint: {path}")
    return state


def head_from_checkpoint(
    state: dict, model: DinoConfig, backbone: Backbone, device: torch.device
) -> PatchHead:
    if state["contract"] != checkpoint_contract(model, backbone):
        raise ValueError("The checkpoint does not match the DINOv3 model and head contract")
    head = build_head(backbone.channels, model.hidden_channels)
    head.load_state_dict(state["head"], strict=True)
    return head.to(device).eval()


def _rng_state(device: torch.device, sampler: torch.Generator) -> dict:
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "sampler": sampler.get_state(),
    }
    if device.type == "cuda":
        state["device"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["device"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state: dict, device: torch.device, sampler: torch.Generator) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    sampler.set_state(state["sampler"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["device"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["device"])


def fit(
    train_samples: Sequence[Sample],
    validation_samples: Sequence[Sample],
    plan: TrainingPlan,
    run_dir: Path,
    *,
    data_identity: dict,
    measurements: Measurements,
    offline: bool = False,
    resume: Path | None = None,
) -> dict:
    if not train_samples or any(sample.split != "train" for sample in train_samples):
        raise ValueError("Training requires a nonempty train split")
    if not validation_samples or any(sample.split != "validation" for sample in validation_samples):
        raise ValueError("Training requires a nonempty validation split")
    training = plan.training
    device = measurements.device
    random.seed(training.seed)
    torch.manual_seed(training.seed)
    sampler = torch.Generator().manual_seed(training.seed)
    loader = DataLoader(
        train_samples,
        batch_size=training.batch_size,
        shuffle=True,
        generator=sampler,
        collate_fn=list,
    )
    steps = training.epochs * ceil(len(loader) / training.accumulation)
    if training.max_steps is not None:
        steps = min(steps, training.max_steps)
    if training.warmup_steps > steps:
        raise ValueError("warmup_steps exceeds the planned number of optimizer updates")

    backbone = load_backbone(plan.model, device=device, offline=offline)
    contract = checkpoint_contract(plan.model, backbone)
    head = build_head(backbone.channels, plan.model.hidden_channels).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    if training.scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, training.warmup_steps, steps)
    else:
        scheduler = get_constant_schedule_with_warmup(optimizer, training.warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=plan.execution.precision == "fp16")

    condition = dict(plan=asdict(plan), data=data_identity, device=str(device), planned_steps=steps)
    epoch, step, stale = 0, 0, 0
    best, best_head = None, None
    history = []
    rasters = set()
    stop_reason = None
    if resume is not None:
        state = read_checkpoint(resume)
        if state.get("condition") != condition or state["contract"] != contract:
            raise ValueError("Resume requires the same model, dataset and training conditions")
        epoch, step, stale = state["epoch"], state["step"], state["stale"]
        best, best_head = state["best"], state["best_head"]
        history = state["history"]
        rasters.update(ImageTransform(**entry) for entry in state["rasters"])
        stop_reason = state["stop_reason"]
        if stop_reason is None:
            head.load_state_dict(state["head"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            _restore_rng(state["rng"], device, sampler)
        else:
            _save_epoch(run_dir, state)

    parameters = tuple(head.parameters())

    while stop_reason is None:
        epoch += 1
        head.train()
        updates, totals = [], [0.0, 0.0]
        positives, charts = 0, 0
        skipped_updates = 0
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(loader, start=1):
            prepared = []
            for sample in batch:
                with load_sample_image(sample) as image:
                    prepared.append(_prepare(sample, image, backbone, plan.model))
            pixels, transforms = zip(*prepared, strict=True)
            rasters.update(transforms)
            output = _forward(pixels, backbone, head, plan.execution, measurements)
            targets = [
                assign_targets(sample, transform, backbone.patch_size)
                for sample, transform in zip(batch, transforms, strict=True)
            ]
            classification, regression, count = loss_sums(output, targets, plan.loss)
            loss = classification + plan.loss.box_weight * regression
            if not loss.isfinite():
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, batch {index}")
            scaler.scale(loss).backward()
            totals[0] += classification.detach().item()
            totals[1] += regression.detach().item()
            positives += count
            charts += len(batch)

            if index % training.accumulation and index != len(loader):
                continue
            scaler.unscale_(optimizer)
            divisor = max(1, positives)
            for parameter in parameters:
                parameter.grad.div_(divisor)
            gradients = [parameter.grad for parameter in parameters]
            gradient_norm = torch.nn.utils.get_total_norm(gradients)
            finite_norm = bool(gradient_norm.isfinite())
            if finite_norm:
                if training.gradient_clip is not None:
                    torch.nn.utils.clip_grads_with_norm_(
                        parameters, training.gradient_clip, gradient_norm
                    )
            elif not scaler.is_enabled() or all(grad.isfinite().all() for grad in gradients):
                raise FloatingPointError(f"Nonfinite gradient norm at epoch {epoch}, batch {index}")

            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            new_scale = scaler.get_scale()
            if not isfinite(new_scale) or new_scale <= 0:
                raise FloatingPointError(f"Invalid loss scale at epoch {epoch}, batch {index}")
            if new_scale < old_scale:
                skipped_updates += 1
                totals, positives, charts = [0.0, 0.0], 0, 0
                continue
            if not finite_norm:
                raise FloatingPointError(f"Nonfinite gradients at epoch {epoch}, batch {index}")
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            step += 1
            updates.append(
                dict(
                    step=step,
                    charts=charts,
                    positives=positives,
                    learning_rate=lr,
                    classification_loss=totals[0] / divisor,
                    box_loss=totals[1] / divisor,
                    loss=(totals[0] + plan.loss.box_weight * totals[1]) / divisor,
                    gradient_norm=float(gradient_norm),
                )
            )
            totals, positives, charts = [0.0, 0.0], 0, 0
            if step == steps:
                break

        predictions = infer(
            validation_samples,
            backbone,
            head,
            plan.model,
            plan.execution,
            plan.detection,
            measurements,
            batch_size=training.batch_size,
            rasters=rasters,
        )
        result = evaluate(validation_samples, predictions, split="validation")
        score = result.instance_level[PRIMARY_IOU].macro.f1
        if updates:
            if score is not None and (best is None or score > best["score"]):
                best = dict(score=score, epoch=epoch, step=step)
                best_head = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in head.state_dict().items()
                }
                stale = 0
            elif best is not None:
                stale += 1

        metrics = asdict(replace(result, charts=()))
        del metrics["charts"]
        summary = dict(
            epoch=epoch,
            updates=updates,
            skipped_updates=skipped_updates,
            skipped_epoch=not updates,
            complete_epoch=index == len(loader),
            validation_macro_f1=score,
            validation=metrics,
            measurements=measurements.report(),
        )
        history.append(summary)
        if updates and training.patience is not None and stale >= training.patience:
            stop_reason = "early_stopping"
        elif step == steps or epoch == training.epochs:
            stop_reason = "max_steps" if step == training.max_steps else "epochs"
        _save_epoch(
            run_dir,
            dict(
                contract=contract,
                head=head.state_dict(),
                condition=condition,
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                rng=_rng_state(device, sampler),
                epoch=epoch,
                step=step,
                stale=stale,
                best=best,
                best_head=best_head,
                history=history,
                rasters=[asdict(transform) for transform in rasters],
                stop_reason=stop_reason,
            ),
        )

    if step == 0:
        raise FloatingPointError("No optimizer update completed before the end of training")
    if best is None:
        raise ValueError("Validation instance macro-F1 was undefined for every eligible checkpoint")
    _atomic_checkpoint(
        run_dir / "best.pt", dict(contract=contract, head=best_head, run_id=run_dir.name)
    )
    return dict(
        best=best,
        epochs=epoch,
        optimizer_steps=step,
        skipped_updates=sum(row["skipped_updates"] for row in history),
        planned_updates=steps,
        stopped=stop_reason,
        contract=contract,
        rasters=rasters,
    )
