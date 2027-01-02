import pytest
from PIL import Image

from dotted_charts.models.qwen_cuda import assistant_span, image_transforms, resolve_targets


def test_assistant_span_excludes_prefilled_thinking_and_trailing_newline():
    assert assistant_span([1, 2, 3, 4, 5, 6], [0, 0, 1, 1, 1, 1], [4, 5], 5) == (3, 5)
    with pytest.raises(ValueError):
        assistant_span([1, 2, 3, 4, 5, 6], [0, 0, 1, 1, 0, 0], [4, 5], 5)


def test_native_grid_maps_non_square_chart_to_original_pixels():
    (transform,) = image_transforms([Image.new("RGB", (2400, 1200))], [[1, 74, 148]], 16)
    assert transform.input_size == (2368, 1184)
    assert transform.to_original((0, 0, 2368, 1184)) == (0, 0, 2400, 1200)


def test_lora_suffixes_are_resolved_only_in_language_projections():
    language = "model.language_model.layers.0.self_attn.q_proj"
    vision = "model.visual.blocks.0.attn.q_proj"
    projector = "model.visual.merger.linear_fc1"
    assert resolve_targets([vision, projector, language], ["q_proj"]) == [language]
    assert resolve_targets([vision, projector, language], [projector]) == [projector]
    with pytest.raises(ValueError):
        resolve_targets([vision, projector, language], [vision])
