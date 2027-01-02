import pytest
import torch
from PIL import Image
from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel

from dotted_charts.data.patterns import PATTERN_KINDS
from dotted_charts.data.samples import Sample
from dotted_charts.models.dino import (
    DinoConfig,
    LossConfig,
    assign_targets,
    build_head,
    load_backbone,
    loss_sums,
    predict_chart,
    prepare_image,
)
from dotted_charts.models.image_space import ImageTransform
from dotted_charts.review.store import PatternAnnotation


def sample(*annotations):
    return Sample("chart", None, 48, 24, "train", "orders", annotations)


def test_native_processor_preserves_rectangular_resize_and_excludes_padding():
    processor = DINOv3ViTImageProcessor()
    pixels, transform = prepare_image(Image.new("RGB", (48, 24)), processor, (48, 48), (8, 8))
    assert pixels.shape == (3, 48, 48)
    assert transform == ImageTransform((48, 24), (48, 24), (48, 48))
    assert pixels[:, 24:].count_nonzero() == 0
    targets = assign_targets(sample(), transform, (8, 8))
    assert targets.valid.sum() == 18


@pytest.mark.parametrize("layer,channels", [(None, 48), (1, 32)])
def test_frozen_native_backbone_selects_one_spatial_stage(tmp_path, layer, channels):
    config = DINOv3ViTConfig(
        image_size=32,
        patch_size=8,
        hidden_size=channels,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_register_tokens=3,
    )
    model = DINOv3ViTModel(config).eval()
    model.save_pretrained(tmp_path)
    DINOv3ViTImageProcessor().save_pretrained(tmp_path)
    backbone = load_backbone(DinoConfig(str(tmp_path), None, feature_layer=layer), offline=True)
    pixels = torch.randn(1, 3, 24, 48)
    actual = backbone.features(pixels)
    with torch.no_grad():
        output = model(pixels, output_hidden_states=True)
        tokens = output.last_hidden_state if layer is None else model.norm(output.hidden_states[1])
    expected = tokens[:, 4:].reshape(1, 3, 6, channels).permute(0, 3, 1, 2)
    torch.testing.assert_close(actual, expected)
    assert not backbone.model.training
    assert not any(parameter.requires_grad for parameter in backbone.model.parameters())
    head = build_head(backbone.channels, 8)
    predictions = head(actual)
    assert predictions.shape[-2:] == (5, 5)
    predictions.sum().backward()
    assert all(parameter.grad is None for parameter in backbone.model.parameters())
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_collisions_keep_each_instance_and_round_trip_boxes():
    records = (
        PatternAnnotation("batching", "positive", (3, 2, 9, 8), "partial"),
        PatternAnnotation("batching", "positive", (2, 1, 10, 7), "visible"),
        PatternAnnotation("workload_change", "positive", (3, 2, 9, 8), "visible"),
        PatternAnnotation("cluster", "hard_negative", (2, 1, 10, 7)),
    )
    transform = ImageTransform((48, 24), (24, 12), (24, 24))
    targets = assign_targets(sample(*records), transform, (8, 8))
    reordered = assign_targets(sample(*reversed(records)), transform, (8, 8))
    torch.testing.assert_close(targets.positive, reordered.positive)
    torch.testing.assert_close(targets.boxes, reordered.boxes)
    assert targets.positive.sum() == 3
    assert targets.positive.sum(dim=-1).max() == 2
    workload = PATTERN_KINDS.index("workload_change")
    positive = targets.positive[..., workload]
    assert positive.sum() == 1

    logits = torch.zeros(1, 3, 3, len(PATTERN_KINDS), 5, requires_grad=True)
    classification, regression, positives = loss_sums(logits, [targets], LossConfig())
    assert positives == 3
    (classification + regression).backward()
    workload_gradients = logits.grad[0, ..., workload, :]
    assert workload_gradients[..., 0][positive].item() < 0
    assert workload_gradients[..., 0][targets.valid & ~positive].gt(0).all()
    assert workload_gradients[..., 1:][positive].count_nonzero() > 0

    output = torch.full((3, 3, len(PATTERN_KINDS), 5), -20.0)
    output[..., 0][targets.positive] = 20.0
    output[..., 1:] = targets.boxes
    prediction = predict_chart("chart", output, transform, (8, 8), 0.3, 1.0)
    assert prediction.status == "valid"
    assert len(prediction.predictions) == 3
    for kind in {"batching", "workload_change"}:
        actual = sorted(p.bbox for p in prediction.predictions if p.pattern_type == kind)
        expected = sorted(a.bbox for a in records if a.kind == kind)
        for actual_box, expected_box in zip(actual, expected, strict=True):
            assert actual_box == pytest.approx(expected_box, abs=1e-5)


def test_negative_chart_loss_masks_padding_and_has_zero_regression():
    transform = ImageTransform((48, 24), (16, 8), (16, 16))
    targets = assign_targets(sample(), transform, (8, 8))
    output = torch.zeros(1, 2, 2, len(PATTERN_KINDS), 5, requires_grad=True)
    classification, regression, positives = loss_sums(output, [targets], LossConfig())
    assert positives == 0
    assert regression.item() == 0
    assert classification.item() == pytest.approx(2 * len(PATTERN_KINDS) * 0.75 * 0.25 * 0.69314718)
    (classification + regression).backward()
    assert output.grad[:, 1].count_nonzero() == 0
    assert output.grad[..., 1:].count_nonzero() == 0


def test_inference_suppresses_overlap_per_class_and_ignores_padding():
    transform = ImageTransform((16, 8), (16, 8), (16, 16))
    output = torch.zeros(2, 2, len(PATTERN_KINDS), 5)
    output[..., 0] = -20
    output[0, 0, :2, 0] = 10
    output[0, 1, 0, :2] = torch.tensor([10, -1])
    output[1, :, :, 0] = 20
    output[0, 1, 2, 0] = float("nan")
    prediction = predict_chart("chart", output, transform, (8, 8), 0.3, 0.5)
    assert prediction.status == "partial"
    assert len({item.pattern_type for item in prediction.predictions}) == 2
    assert [item.bbox for item in prediction.predictions] == [(0, 0, 8, 8)] * 2


def test_target_assignment_reports_insufficient_patches():
    transform = ImageTransform((48, 24), (8, 4), (8, 8))
    chart = sample(
        PatternAnnotation("batching", "positive", (3, 2, 9, 8), "partial"),
        PatternAnnotation("batching", "positive", (2, 1, 10, 7), "visible"),
    )
    with pytest.raises(ValueError, match="patch"):
        assign_targets(chart, transform, (8, 8))
