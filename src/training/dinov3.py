"""Frozen DINOv3 features and a compact spatial detection head."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from math import ceil, floor
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import nms, sigmoid_focal_loss
from torchvision.transforms.functional import normalize, pil_to_tensor

from training.dataset import LABELS, Instance
from training.image_space import ImageTransform
from training.predictions import Detection

DINO_MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINO_REVISION = "5931719e67bbdb9737e363e781fb0c67687896bc"
BACKBONE_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass(frozen=True)
class DinoConfig:
    model_id: str = DINO_MODEL_ID
    revision: str | None = None
    width_px: int = 1024
    height_px: int = 512
    score_threshold: float = 0.3
    nms_iou: float = 0.5
    backbone_dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.model_id == DINO_MODEL_ID and self.revision is None:
            object.__setattr__(self, "revision", DINO_REVISION)
        if any(type(n) is not int or n <= 0 for n in (self.width_px, self.height_px)):
            raise ValueError("DINOv3 input dimensions must be positive integers")
        if not 0 <= self.score_threshold <= 1 or not 0 < self.nms_iou <= 1:
            raise ValueError("DINOv3 score_threshold and nms_iou must be within [0, 1]")
        if not isinstance(self.backbone_dtype, str) or self.backbone_dtype not in BACKBONE_DTYPES:
            raise ValueError("DINOv3 backbone_dtype must be float32, float16, or bfloat16")


def _check_backbone_dtype(name: str, device: torch.device) -> torch.dtype:
    dtype = BACKBONE_DTYPES[name]
    message = f"DINOv3 backbone_dtype {name} is unsupported on {device}"
    if device.type == "cuda" and dtype == torch.bfloat16:
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(message)
    if device.type == "meta":
        raise ValueError(message)
    try:
        probe = torch.zeros((1, 1, 1, 8), device=device, dtype=dtype)
        F.conv2d(probe, probe)
        F.scaled_dot_product_attention(probe, probe, probe)
    except (RuntimeError, TypeError) as error:
        raise ValueError(message) from error
    return dtype


def _patch_centers(rows: int, columns: int, device: torch.device) -> Tensor:
    y = (torch.arange(rows, device=device, dtype=torch.float32) + 0.5) / rows
    x = (torch.arange(columns, device=device, dtype=torch.float32) + 0.5) / columns
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1).reshape(-1, 2)


class DinoDetector(nn.Module):
    """One class score, center offset and log size per class-and-patch slot."""

    def __init__(
        self, encoder: nn.Module, config: DinoConfig, mean: Sequence[float], std: Sequence[float]
    ):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.config = config
        self.mean, self.std = tuple(mean), tuple(std)
        self.patch_size = encoder.config.patch_size
        self.prefix_tokens = 1 + encoder.config.num_register_tokens
        if config.width_px % self.patch_size or config.height_px % self.patch_size:
            raise ValueError(
                f"DINOv3 input dimensions must be multiples of patch size {self.patch_size}"
            )
        hidden = encoder.config.hidden_size
        channels = min(hidden, 128)
        self.head = nn.Sequential(
            nn.Conv2d(hidden, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, len(LABELS) * 5, 1),
        ).float()
        with torch.no_grad():
            self.head[-1].bias.view(len(LABELS), 5)[:, 0].fill_(-4.6)

    def preprocess_image(self, image: Image.Image) -> tuple[Tensor, ImageTransform]:
        """Normalize one chart into a batched FP32 CPU tensor and its transform."""
        transform = ImageTransform.resize(
            image.size, (self.config.width_px, self.config.height_px), letterbox=True
        )
        with transform.apply(image) as prepared:
            pixels = normalize(pil_to_tensor(prepared).float().div_(255), self.mean, self.std)
        return pixels.unsqueeze(0), transform

    def extract_features(self, pixels: Tensor) -> Tensor:
        """Return the patch grid [batch, channels, rows, columns] with the prefix removed."""
        rows, columns = pixels.shape[-2] // self.patch_size, pixels.shape[-1] // self.patch_size
        self.encoder.eval()
        with torch.no_grad():
            pixels = pixels.to(
                device=next(self.encoder.parameters()).device,
                dtype=BACKBONE_DTYPES[self.config.backbone_dtype],
            )
            tokens = self.encoder(pixel_values=pixels).last_hidden_state[:, self.prefix_tokens :]
        if tokens.shape[1] != rows * columns:
            raise ValueError("DINOv3 patch tokens disagree with the input grid")
        return tokens.transpose(1, 2).reshape(len(pixels), -1, rows, columns)

    def forward(self, pixels: Tensor) -> Tensor:
        return self._head_outputs_from_features(self.extract_features(pixels))

    def _head_outputs_from_features(self, features: Tensor) -> Tensor:
        head_outputs = self.head(features.float())
        batch, _, rows, columns = head_outputs.shape
        return head_outputs.reshape(batch, len(LABELS), 5, rows, columns).permute(0, 1, 3, 4, 2)

    def loss_from_features(
        self,
        features: Tensor,
        transforms: Sequence[ImageTransform],
        targets: Sequence[Sequence[Instance]],
        unresolved: Sequence[Sequence[Instance]] | None = None,
        *,
        hard_negatives: Sequence[Sequence[Instance]] | None = None,
    ) -> Tensor:
        """Average the per-chart losses for a batch of frozen patch grids."""
        head_outputs = self._head_outputs_from_features(features)
        patch_centers = _patch_centers(*head_outputs.shape[2:4], head_outputs.device)
        if unresolved is None:
            unresolved = ((),) * len(head_outputs)
        if hard_negatives is None:
            hard_negatives = ((),) * len(head_outputs)
        return torch.stack(
            [
                self._chart_loss(chart, patch_centers, transform, instances, ignored, negatives)
                for chart, transform, instances, ignored, negatives in zip(
                    head_outputs, transforms, targets, unresolved, hard_negatives, strict=True
                )
            ]
        ).mean()

    @staticmethod
    def _chart_loss(
        head_outputs: Tensor,
        patch_centers: Tensor,
        transform: ImageTransform,
        targets: Sequence[Instance],
        unresolved: Sequence[Instance],
        hard_negatives: Sequence[Instance],
    ) -> Tensor:
        rows, columns = head_outputs.shape[1:3]
        head_outputs = head_outputs.reshape(len(LABELS), -1, 5)
        target_values = torch.zeros_like(head_outputs)
        width, height = transform.input_size
        for label, count in Counter(item.label for item in targets).items():
            if count > rows * columns:
                raise ValueError(f"Input patch grid has too few targets for {label}")
        for item in targets:
            x1, y1, x2, y2 = transform.to_input(item.bbox_xyxy)
            box = head_outputs.new_tensor(
                [
                    (x1 + x2) / (2 * width),
                    (y1 + y2) / (2 * height),
                    (x2 - x1) / width,
                    (y2 - y1) / height,
                ]
            )
            class_idx = LABELS.index(item.label)
            assigned_patches = target_values[class_idx, :, 0].bool()
            distance = (patch_centers - box[:2]).square().sum(dim=-1)
            patch_idx = distance.masked_fill(assigned_patches, torch.inf).argmin()
            target_values[class_idx, patch_idx, 0] = 1
            target_values[class_idx, patch_idx, 1:3] = box[:2] - patch_centers[patch_idx]
            target_values[class_idx, patch_idx, 3:] = box[2:].log()
        class_logits, class_targets = head_outputs[..., 0], target_values[..., 0]
        positive_mask = class_targets.bool()
        if unresolved:
            ignore_mask = torch.zeros(
                (len(LABELS), rows, columns), dtype=torch.bool, device=head_outputs.device
            )
            patch_width, patch_height = width / columns, height / rows
            # Hard-negative slots already have target zero unless assigned to a
            # confirmed positive. Restore any slots masked by legacy uncertainty.
            regions = chain(
                ((item, True) for item in unresolved), ((item, False) for item in hard_negatives)
            )
            for item, ignored in regions:
                class_idx = LABELS.index(item.label)
                if item.bbox_xyxy is None:
                    ignore_mask[class_idx] = ignored
                elif (box := transform.to_input(item.bbox_xyxy)) is not None:
                    x1, y1, x2, y2 = box
                    # Round outward to include every patch with positive-area overlap.
                    ignore_mask[
                        class_idx,
                        floor(y1 / patch_height) : ceil(y2 / patch_height),
                        floor(x1 / patch_width) : ceil(x2 / patch_width),
                    ] = ignored
            classification_mask = ~ignore_mask.flatten(1) | positive_mask
            class_logits = class_logits[classification_mask]
            class_targets = class_targets[classification_mask]
        loss = sigmoid_focal_loss(class_logits, class_targets, reduction="sum") / max(
            1, len(targets)
        )
        if targets:
            loss = loss + F.smooth_l1_loss(
                head_outputs[positive_mask][:, 1:], target_values[positive_mask][:, 1:]
            )
        return loss

    def decode(self, head_outputs: Tensor, transform: ImageTransform) -> tuple[Detection, ...]:
        if not torch.isfinite(head_outputs).all():
            raise ValueError("DINOv3 head returned nonfinite scores or offsets")
        rows, columns = head_outputs.shape[1:3]
        patch_centers = _patch_centers(rows, columns, head_outputs.device)
        width, height = transform.input_size
        detections = []
        for label, values in zip(LABELS, head_outputs.reshape(len(LABELS), -1, 5), strict=True):
            confidence = values[:, 0].sigmoid()
            keep = confidence >= self.config.score_threshold
            centers = patch_centers[keep] + values[keep, 1:3]
            radii = values[keep, 3:].clamp(-20, 0).exp() / 2
            boxes = torch.cat((centers - radii, centers + radii), dim=1) * head_outputs.new_tensor(
                [width, height, width, height]
            )
            mapped = []
            for box, score in zip(boxes.tolist(), confidence[keep].tolist(), strict=True):
                original = transform.to_original(tuple(box))
                if original is not None:
                    mapped.append((original, score))
            if mapped:
                boxes, confidences = zip(*mapped, strict=True)
                kept = nms(torch.tensor(boxes), torch.tensor(confidences), self.config.nms_iou)
                detections.extend(
                    Detection(label, boxes[index], confidences[index]) for index in kept.tolist()
                )
        return tuple(sorted(detections, key=lambda item: -item.confidence))

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> tuple[tuple[Detection, ...], ImageTransform]:
        pixels, transform = self.preprocess_image(image)
        return self.decode(self(pixels)[0], transform), transform

    @property
    def base_identity(self) -> dict:
        return {
            "model_id": self.config.model_id,
            "revision": getattr(self.encoder.config, "_commit_hash", None) or self.config.revision,
            "labels": list(LABELS),
        }

    def save_head(self, path: Path) -> None:
        """Save the trainable head and the encoder identity it requires."""
        torch.save({"base": self.base_identity, "state_dict": self.head.state_dict()}, path)


def load_dino(
    config: DinoConfig, device: torch.device, head_path: Path | None = None
) -> DinoDetector:
    """Load encoder and normalization settings from the same pretrained revision."""
    dtype = _check_backbone_dtype(config.backbone_dtype, device)
    from transformers import AutoImageProcessor, AutoModel

    encoder = AutoModel.from_pretrained(config.model_id, revision=config.revision, dtype=dtype)
    processor = AutoImageProcessor.from_pretrained(config.model_id, revision=config.revision)
    detector = DinoDetector(encoder, config, processor.image_mean, processor.image_std).to(device)
    if head_path is not None:
        checkpoint = torch.load(head_path, map_location=device, weights_only=True)
        if checkpoint["base"] != detector.base_identity:
            raise ValueError(
                "Detection head checkpoint requires a different encoder or class mapping"
            )
        detector.head.load_state_dict(checkpoint["state_dict"])
    return detector
