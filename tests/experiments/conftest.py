"""Tiny offline charts and manifests for the experiment workflow."""

import hashlib
import json
import string

import pytest
from PIL import Image, ImageDraw


@pytest.fixture
def chart(tmp_path):
    def write(index, *, group="demo", status="verified", instances=(), pixels=None, size=(128, 64)):
        chart_id = f"chart_{index}"
        directory = tmp_path / "charts" / chart_id
        directory.mkdir(parents=True)
        image_path = directory / "chart.png"
        with Image.new("RGB", size, "white") as image:
            draw = ImageDraw.Draw(image)
            for x in range(8, size[0] - 8, 6):
                draw.point(
                    (x, 6 + (x * (index if pixels is None else pixels)) % (size[1] - 12)),
                    fill="black",
                )
            image.save(image_path, compress_level=index % 10)
        rendering = {
            "schema_version": 1,
            "chart_id": chart_id,
            "split_group_id": group,
            "geometry": {"width_px": size[0], "height_px": size[1]},
            "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        }
        rendering_path = directory / "rendering.json"
        rendering_path.write_text(json.dumps(rendering))
        return {
            "sample_id": chart_id,
            "chart_id": chart_id,
            "split_group_id": group,
            "width_px": size[0],
            "height_px": size[1],
            "review_status": status,
            "image_path": str(image_path.relative_to(tmp_path)),
            "rendering_path": str(rendering_path.relative_to(tmp_path)),
            "image_sha256": rendering["image_sha256"],
            "instances": list(instances),
        }

    return write


@pytest.fixture
def dataset_file(tmp_path):
    def write(samples, groups=None):
        manifest = {
            "schema_version": 2,
            "dataset_version": "test-v1",
            "annotation_policy_version": "v1",
            "split_groups": {"demo": "train"} if groups is None else groups,
            "samples": samples,
        }
        path = tmp_path / "dataset.json"
        path.write_text(json.dumps(manifest))
        return path

    return write


@pytest.fixture
def visible_instances():
    return [
        {
            "instance_id": "gap",
            "label": "temporal_gap",
            "visibility": "visible",
            "bbox_xyxy": [22, 8, 32, 54],
            "evidence": "Events bracket an empty interval.",
        },
        {
            "instance_id": "batch",
            "label": "batching",
            "visibility": "visible",
            "bbox_xyxy": [72, 12, 80, 48],
            "evidence": "Dots align across several cases.",
        },
    ]


@pytest.fixture
def tiny_dino(tmp_path):
    from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel

    path = tmp_path / "tiny-dino"
    config = DINOv3ViTConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=64,
        patch_size=16,
        num_register_tokens=2,
    )
    DINOv3ViTModel(config).save_pretrained(path)
    DINOv3ViTImageProcessor().save_pretrained(path)
    return path


@pytest.fixture
def tiny_qwen_processor():
    from transformers import (
        Qwen2VLImageProcessor,
        Qwen3_5Tokenizer,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    tokens = [
        "[PAD]",
        "[UNK]",
        "<|end|>",
        *string.ascii_letters,
        *string.digits,
        *string.punctuation,
        "Ġ",
    ]
    tokenizer = Qwen3_5Tokenizer(
        vocab={token: index for index, token in enumerate(tokens)},
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="<|end|>",
    )
    tokenizer.add_tokens(
        ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"],
        special_tokens=True,
    )
    return Qwen3VLProcessor(
        Qwen2VLImageProcessor(size={"shortest_edge": 1024, "longest_edge": 8192}, patch_size=16),
        tokenizer,
        Qwen3VLVideoProcessor(),
        chat_template="{% for item in messages[0].content %}{% if item.type == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ item.text }}"
        "{% endif %}{% endfor %}{% if not enable_thinking %}answer{% endif %}",
    )


@pytest.fixture
def tiny_qwen_model(tmp_path, tiny_qwen_processor):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    processor = tiny_qwen_processor
    config = Qwen3_5Config(
        text_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "vocab_size": len(processor.tokenizer),
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "layer_types": ["full_attention"],
            "pad_token_id": processor.tokenizer.pad_token_id,
            "eos_token_id": processor.tokenizer.eos_token_id,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 16,
            "num_position_embeddings": 64,
        },
        image_token_id=processor.image_token_id,
        video_token_id=processor.video_token_id,
        vision_start_token_id=processor.vision_start_token_id,
        vision_end_token_id=processor.vision_end_token_id,
    )
    path = tmp_path / "tiny-qwen"
    Qwen3_5ForConditionalGeneration(config).save_pretrained(path)
    processor.save_pretrained(path)
    return path
