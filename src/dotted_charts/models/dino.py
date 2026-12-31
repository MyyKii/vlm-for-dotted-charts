"""Frozen DINOv3 ViT features and patch-wise chart detection."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from re import fullmatch

import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import nms, sigmoid_focal_loss
from transformers import (
    AutoImageProcessor,
    DINOv3ViTBackbone,
    DINOv3ViTConfig,
    DINOv3ViTImageProcessor,
)

from dotted_charts.data.patterns import PATTERN_KINDS
from dotted_charts.data.samples import Sample
from dotted_charts.models.image_space import ImageTransform
from dotted_charts.models.predictions import ChartPrediction, validate_predictions


@dataclass(frozen=True)
class DinoConfig:
    model_id: str
    revision: str | None
    input_size: tuple[int, int] = (2400, 1200)
    feature_layer: int | None = None  # One-based transformer block; None selects the last.
    hidden_channels: int = 128

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be nonempty")
        if self.revision is None:
            if not Path(self.model_id).is_dir():
                raise ValueError("A Hub backbone requires a full immutable revision SHA")
        elif not isinstance(self.revision, str) or not fullmatch("[0-9a-f]{40}", self.revision):
            raise ValueError("Expected a full immutable backbone revision SHA")
        _positive_int(self.hidden_channels, "hidden_channels")
        if self.feature_layer is not None:
            _positive_int(self.feature_layer, "feature_layer")
        if not isinstance(self.input_size, (list, tuple)) or len(self.input_size) != 2:
            raise ValueError("input_size must contain width and height")
        for size in self.input_size:
            _positive_int(size, "input_size")
        object.__setattr__(self, "input_size", tuple(self.input_size))


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class LossConfig:
    alpha: float = 0.25
    gamma: float = 2.0
    beta: float = 1.0
    box_weight: float = 1.0

    def __post_init__(self):
        for name in ("alpha", "gamma", "beta", "box_weight"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.alpha > 1:
            raise ValueError("alpha must be between zero and one")


@dataclass(frozen=True)
class DetectionConfig:
    confidence: float = 0.3
    nms_iou: float = 0.5

    def __post_init__(self):
        for name in ("confidence", "nms_iou"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one")


@dataclass(frozen=True)
class Backbone:
    model: DINOv3ViTBackbone
    processor: DINOv3ViTImageProcessor
    patch_size: tuple[int, int]  # Width, height.
    channels: int
    layer: int

    @torch.no_grad()
    def features(self, pixels: Tensor) -> Tensor:
        (features,) = self.model(pixel_values=pixels).feature_maps
        width, height = self.patch_size
        expected = (
            pixels.shape[0],
            self.channels,
            pixels.shape[-2] // height,
            pixels.shape[-1] // width,
        )
        if features.shape != expected:
            raise ValueError(f"Expected spatial DINOv3 features {expected}, got {features.shape}")
        return features


def load_backbone(
    config: DinoConfig, *, device: str | torch.device = "cpu", offline: bool = False
) -> Backbone:
    options = dict(revision=config.revision, local_files_only=offline, trust_remote_code=False)
    processor = AutoImageProcessor.from_pretrained(config.model_id, **options)
    if not isinstance(processor, DINOv3ViTImageProcessor):
        raise ValueError("Expected the native DINOv3 ViT image processor")
    model_config = DINOv3ViTConfig.from_pretrained(config.model_id, **options)
    layer = config.feature_layer or model_config.num_hidden_layers
    if layer > model_config.num_hidden_layers:
        raise ValueError(f"DINOv3 has only {model_config.num_hidden_layers} transformer blocks")
    model_config.out_indices = [layer]
    model_config.reshape_hidden_states = True
    model_config.apply_layernorm = True
    model_config.return_class_token = False
    model, loading = DINOv3ViTBackbone.from_pretrained(
        config.model_id,
        **options,
        config=model_config,
        output_loading_info=True,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )
    if not isinstance(model, DINOv3ViTBackbone):
        raise ValueError("Expected a native DINOv3 ViT backbone")
    invalid = {
        name: loading[name]
        for name in ("missing_keys", "mismatched_keys", "unexpected_keys")
        if loading.get(name)
    }
    if invalid:
        raise ValueError(f"Incompatible DINOv3 weights: {invalid}")
    model.to(device).requires_grad_(False).eval()
    patch = model.config.patch_size
    height, width = (patch, patch) if isinstance(patch, int) else patch
    return Backbone(model, processor, (width, height), model.config.hidden_size, layer)


def prepare_image(
    image: Image.Image,
    processor: DINOv3ViTImageProcessor,
    input_size: tuple[int, int],
    patch_size: tuple[int, int],
) -> tuple[Tensor, ImageTransform]:
    width, height = image.size
    target_width, target_height = input_size
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    pixels = processor(
        images=image,
        size={"width": resized_width, "height": resized_height},
        do_resize=(resized_width, resized_height) != image.size,
        do_center_crop=False,
        return_tensors="pt",
    ).pixel_values[0]
    actual_height, actual_width = pixels.shape[-2:]
    if (actual_width, actual_height) != (resized_width, resized_height):
        raise ValueError("The DINOv3 processor changed the requested resize geometry")
    patch_width, patch_height = patch_size
    canvas_width = ceil(target_width / patch_width) * patch_width
    canvas_height = ceil(target_height / patch_height) * patch_height
    if (actual_width, actual_height) != (canvas_width, canvas_height):
        pixels = F.pad(pixels, (0, canvas_width - actual_width, 0, canvas_height - actual_height))
    transform = ImageTransform(
        image.size, (actual_width, actual_height), (canvas_width, canvas_height)
    )
    return pixels, transform


class PatchHead(nn.Sequential):
    def forward(self, features: Tensor) -> Tensor:
        values = super().forward(features).permute(0, 2, 3, 1)
        return values.unflatten(-1, (len(PATTERN_KINDS), 5))


def build_head(channels: int, hidden_channels: int) -> PatchHead:
    return PatchHead(
        nn.Conv2d(channels, hidden_channels, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(hidden_channels, len(PATTERN_KINDS) * 5, kernel_size=1),
    )


def _patch_geometry(
    transform: ImageTransform, patch_size: tuple[int, int]
) -> tuple[Tensor, Tensor]:
    """Return a CPU grid of patch centers and a mask of cells that intersect content."""
    width, height = transform.input_size
    patch_width, patch_height = patch_size
    if width % patch_width or height % patch_height:
        raise ValueError("Input raster must be divisible by the DINOv3 patch geometry")
    y, x = torch.meshgrid(
        torch.arange(height // patch_height), torch.arange(width // patch_width), indexing="ij"
    )
    x, y = x * patch_width, y * patch_height
    left, top = transform.padding
    resized_width, resized_height = transform.resized_size
    valid = (
        (x < left + resized_width)
        & (x + patch_width > left)
        & (y < top + resized_height)
        & (y + patch_height > top)
    )
    return torch.stack((x + patch_width / 2, y + patch_height / 2), dim=-1), valid


@dataclass(frozen=True)
class Targets:
    valid: Tensor
    positive: Tensor
    boxes: Tensor
    count: int


def assign_targets(
    sample: Sample, transform: ImageTransform, patch_size: tuple[int, int]
) -> Targets:
    centers, valid = _patch_geometry(transform, patch_size)
    template = (*valid.shape, len(PATTERN_KINDS))
    positive = torch.zeros(template, dtype=torch.bool)
    boxes = torch.zeros((*template, 4))
    patch = torch.tensor(patch_size)
    annotations = sorted(sample.positive_annotations, key=lambda a: a.bbox)
    for annotation in annotations:
        kind = PATTERN_KINDS.index(annotation.kind)
        available = valid & ~positive[..., kind]
        if not available.any():
            raise ValueError(f"{sample.chart_id}: no free patch for {annotation.kind}")
        x1, y1, x2, y2 = transform.to_input(annotation.bbox)
        center = torch.tensor(((x1 + x2) / 2, (y1 + y2) / 2))
        relative = (center - centers) / patch
        distance = relative.square().sum(dim=-1).masked_fill(~available, torch.inf)
        row, col = divmod(int(distance.argmin()), valid.shape[1])
        positive[row, col, kind] = True
        boxes[row, col, kind, :2] = relative[row, col]
        boxes[row, col, kind, 2:] = (torch.tensor((x2 - x1, y2 - y1)) / patch).log()
    return Targets(valid, positive, boxes, len(annotations))


def loss_sums(
    output: Tensor, targets: Sequence[Targets], config: LossConfig
) -> tuple[Tensor, Tensor, int]:
    valid = torch.stack([target.valid for target in targets]).to(output.device)
    positive = torch.stack([target.positive for target in targets]).to(output.device)
    boxes = torch.stack([target.boxes for target in targets]).to(output.device)
    logits = output[..., 0].float()
    classification = sigmoid_focal_loss(
        logits[valid],
        positive[valid].float(),
        alpha=config.alpha,
        gamma=config.gamma,
        reduction="sum",
    )
    regression = F.smooth_l1_loss(
        output[..., 1:].float()[positive],
        boxes[positive],
        beta=config.beta,
        reduction="sum",
    )
    return classification, regression, sum(target.count for target in targets)


def predict_chart(
    chart_id: str,
    output: Tensor,
    transform: ImageTransform,
    patch_size: tuple[int, int],
    confidence: float,
    nms_iou: float,
) -> ChartPrediction:
    """Postprocess one chart from the CPU batch output."""
    centers, valid = _patch_geometry(transform, patch_size)
    logits = output[..., 0].float()
    probabilities = logits.sigmoid()
    finite = logits.isfinite()
    valid = valid.unsqueeze(-1)
    errors = ["Nonfinite classification logit"] if (valid & ~finite).any() else []
    selected = (valid & finite & (probabilities >= confidence)).nonzero()
    row, col, kind = selected.unbind(dim=-1)
    regression = output[row, col, kind, 1:].double()
    finite_boxes = regression.isfinite().all(dim=-1).tolist()
    scores = probabilities[row, col, kind].tolist()
    patch = torch.tensor(patch_size)
    center = centers[row, col] + regression[:, :2] * patch
    half_size = regression[:, 2:].exp() * patch / 2
    decoded = torch.cat((center - half_size, center + half_size), dim=-1).tolist()
    candidates = []
    for index, (box, finite_box) in enumerate(zip(decoded, finite_boxes, strict=True)):
        if not finite_box:
            errors.append(f"Candidate {index + 1}: nonfinite box regression")
            continue
        candidates.append(
            dict(
                pattern_type=PATTERN_KINDS[int(kind[index])],
                bbox=transform.to_original(tuple(box)),
                confidence=scores[index],
            )
        )
    prediction = validate_predictions(
        chart_id,
        candidates,
        width=transform.original_size[0],
        height=transform.original_size[1],
        errors=errors,
    )
    kept = []
    for pattern in PATTERN_KINDS:
        same_class = sorted(
            (item for item in prediction.predictions if item.pattern_type == pattern),
            key=lambda item: -item.confidence,
        )
        if same_class:
            boxes = torch.tensor([item.bbox for item in same_class], dtype=torch.float64)
            # Strictly descending ranks preserve a stable tie break without changing the scores.
            ranks = torch.arange(len(same_class), 0, -1, dtype=boxes.dtype)
            kept.extend(same_class[index] for index in nms(boxes, ranks, nms_iou).tolist())
    return ChartPrediction(chart_id, tuple(kept), errors=prediction.errors)
