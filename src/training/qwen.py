"""Qwen chart prompts, supervised targets, and grounding conversion."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image

from training.dataset import LABELS, Box, Sample, checked_box
from training.image_space import ImageTransform
from training.predictions import Detection, parse_detections

if TYPE_CHECKING:
    from peft import PeftConfig
    from transformers import BatchFeature, PreTrainedModel, ProcessorMixin

QWEN_MODEL_ID = "Qwen/Qwen3.5-9B"
PROMPT_VERSION = "dotted-patterns-v1"
PROMPT = (
    "Find all visible patterns. temporal_gap is an unusually empty time interval between visible "
    "events. batching is a narrow band of events across multiple cases. Return a JSON object with "
    "patterns. For each match, give label and bbox_2d as [xmin, ymin, xmax, ymax] on a scale from "
    '0 to 1000 relative to the input image. If no patterns are visible, return {"patterns": []}.'
)


@dataclass(frozen=True)
class QwenConfig:
    model_id: str = QWEN_MODEL_ID
    revision: str | None = None
    max_pixels: int = 1024 * 512
    max_new_tokens: int = 384
    explanations: bool = False

    def __post_init__(self) -> None:
        if any(type(n) is not int or n <= 0 for n in (self.max_pixels, self.max_new_tokens)):
            raise ValueError("Qwen max_pixels and max_new_tokens must be positive integers")
        if type(self.explanations) is not bool:
            raise ValueError("explanations must be a boolean")


def task_prompt(explanations: bool = False) -> str:
    return PROMPT + (
        " Add one explanation of the visible evidence per pattern." if explanations else ""
    )


def user_messages(image: Image.Image, explanations: bool = False) -> list[dict]:
    """Use only the image and fixed task prompt in the user turn."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": task_prompt(explanations)},
            ],
        }
    ]


def normalized_box(box: Box, transform: ImageTransform) -> list[int]:
    """Convert a retained original box to integer coordinates on the 0–1000 grid."""
    mapped = transform.to_input(box)
    if mapped is None:
        raise ValueError("Target box falls outside the input view")
    width, height = transform.input_size
    x1, y1, x2, y2 = [
        round(1000 * p / size) for p, size in zip(mapped, (width, height) * 2, strict=True)
    ]
    # Keep narrow positive-area targets on the integer grounding grid.
    return [min(x1, 999), min(y1, 999), max(min(x1, 999) + 1, x2), max(min(y1, 999) + 1, y2)]


def answer_json(sample: Sample, explanations: bool = False) -> str:
    """Serialize the verified visible targets for the original full framing."""
    if not sample.eligible:
        raise ValueError(f"Sample {sample.sample_id} is ineligible for training targets")
    transform = ImageTransform.resize(sample.size, sample.size)
    patterns = []
    for item in sample.targets:
        row = {"label": item.label, "bbox_2d": normalized_box(item.bbox_xyxy, transform)}
        if explanations:
            row["explanation"] = item.evidence
        patterns.append(row)
    return json.dumps({"patterns": patterns}, ensure_ascii=False, separators=(",", ":"))


def parse_qwen(text: str, transform: ImageTransform) -> tuple[Detection, ...]:
    """Parse one structured Qwen reply and map normalized boxes back to the PNG."""
    text = re.sub(r"\A\s*<think>.*?</think>", "", text, count=1, flags=re.DOTALL).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    try:
        result = json.loads(fenced[1] if fenced else text)
    except json.JSONDecodeError as error:
        raise ValueError("Qwen response is not valid JSON") from error
    if not isinstance(result, dict) or not isinstance(result.get("patterns"), list):
        raise ValueError("Qwen response requires a patterns list")
    width, height = transform.input_size
    mapped = []
    for item in result["patterns"]:
        if not isinstance(item, dict) or item.get("label") not in LABELS:
            raise ValueError("Each Qwen pattern requires a supported label")
        box = checked_box(item.get("bbox_2d"), (1000, 1000), "bbox_2d")
        input_box = tuple(p * size / 1000 for p, size in zip(box, (width, height) * 2, strict=True))
        original = transform.to_original(input_box)
        if original is None:
            raise ValueError("Qwen box falls outside the retained image")
        mapped.append(item | {"bbox_xyxy": original})
    return parse_detections(mapped, transform.original_size)


def prepare_qwen(
    processor: ProcessorMixin, image: Image.Image, config: QwenConfig
) -> tuple[BatchFeature, ImageTransform]:
    """Use the checkpoint chat and image processor and record its actual raster size."""
    minimum = processor.image_processor.size["shortest_edge"]
    if minimum > config.max_pixels:
        raise ValueError("Qwen max_pixels is below the checkpoint processor minimum")
    inputs = processor.apply_chat_template(
        user_messages(image, config.explanations),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={
            "images_kwargs": {"size": {"shortest_edge": minimum, "longest_edge": config.max_pixels}}
        },
    )
    _, grid_height, grid_width = inputs["image_grid_thw"][0].tolist()
    patch = processor.image_processor.patch_size
    transform = ImageTransform.resize(image.size, (grid_width * patch, grid_height * patch))
    return inputs, transform


def load_qwen_assets(
    config: QwenConfig, *, adapter_config: PeftConfig | None = None, **model_options
) -> tuple[PreTrainedModel, ProcessorMixin, str | None]:
    """Load the Qwen model and processor from a local directory or one Hub commit."""
    from huggingface_hub import resolve_revision
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if adapter_config is not None and adapter_config.base_model_name_or_path != config.model_id:
        raise ValueError(
            f"The Qwen adapter requires base {adapter_config.base_model_name_or_path!r}"
        )
    local = Path(config.model_id).is_dir()
    stored = adapter_config.revision if adapter_config is not None else None
    requested = config.revision if config.revision is not None else stored
    if local and stored is not None:
        raise ValueError(f"The Qwen adapter requires Hub commit {stored} for {config.model_id!r}")
    revision = None
    if not local:
        if adapter_config is not None and (
            not isinstance(stored, str) or re.fullmatch(r"[a-f0-9]{40}", stored) is None
        ):
            raise ValueError("The Qwen adapter must record a full base commit SHA")
        revision = resolve_revision(config.model_id, revision=requested).resolved
        if adapter_config is not None and revision != stored:
            raise ValueError(
                f"Qwen base revision {requested!r} resolves to {revision}, "
                f"but the adapter requires {stored}"
            )
    model = AutoModelForImageTextToText.from_pretrained(
        config.model_id, revision=revision, local_files_only=local, **model_options
    )
    processor = AutoProcessor.from_pretrained(
        config.model_id, revision=revision, local_files_only=local
    )
    return model, processor, revision


@torch.inference_mode()
def generate_qwen(
    model, processor, image: Image.Image, config: QwenConfig, device: torch.device
) -> tuple[str, ImageTransform]:
    """Generate and decode only the assistant continuation."""
    inputs, transform = prepare_qwen(processor, image, config)
    prompt_length = inputs["input_ids"].shape[1]
    continuation = model.generate(
        **inputs.to(device),
        do_sample=False,
        max_new_tokens=config.max_new_tokens,
    )[:, prompt_length:]
    return processor.batch_decode(
        continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0], transform
