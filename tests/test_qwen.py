import json
import sys
from errno import ENOBUFS, ENOMEM, ENOSPC
from types import SimpleNamespace

import pytest

from dotted_charts.data.samples import Sample
from dotted_charts.models.image_space import ImageTransform
from dotted_charts.models.qwen import few_shot_samples, json_target, parse_response
from dotted_charts.review.store import PatternAnnotation


def sample(chart_id="chart", split="train", annotations=()):
    return Sample(chart_id, None, 200, 100, split, "process", annotations)


def test_targets_sort_by_class_and_keep_only_confirmed_positive_boxes():
    chart = sample(
        annotations=(
            PatternAnnotation("workload_change", "positive", (10, 10, 20, 20), "partial"),
            PatternAnnotation("outlier", "hard_negative", (40, 20, 50, 30)),
            PatternAnnotation("cluster", "positive", (40, 20, 50, 30), "visible"),
            PatternAnnotation("cluster", "positive", (4, 2, 6, 3), "visible"),
        )
    )
    transform = ImageTransform((200, 100), (100, 50), (100, 100), (0, 25))
    assert json.loads(json_target(chart, transform)) == {
        "patterns": [
            {"label": "cluster", "bbox_2d": [20, 260, 30, 265]},
            {"label": "cluster", "bbox_2d": [200, 350, 250, 400]},
            {"label": "workload_change", "bbox_2d": [50, 300, 100, 350]},
        ]
    }
    assert json_target(sample(), transform) == '{"patterns":[]}'


def test_response_preserves_raw_output_and_keeps_only_valid_instances():
    raw = (
        '<think>ignore</think>\n```json\n{"patterns":['
        '{"label":"workload_change","bbox_2d":[20,260,30,265]},'
        '{"label":"outlier","bbox_2d":[250,500,200,600]},'
        '{"label":"unknown","bbox_2d":[0,0,100,100]}]}\n```'
    )
    transform = ImageTransform((200, 100), (100, 50), (100, 100), (0, 25))
    record = parse_response("chart", raw, transform)
    assert record.raw_output == raw
    assert record.status == "partial"
    assert len(record.errors) == 2
    assert record.predictions[0].pattern_type == "workload_change"
    assert record.predictions[0].bbox == pytest.approx((4, 2, 6, 3))


def test_duplicate_keys_in_one_instance_preserve_other_instances_and_original_positions():
    raw = (
        '{"patterns":[{"label":"outlier","label":"cluster","bbox_2d":[0,0,100,100]},'
        '{"label":"outlier","bbox_2d":[10,20,30,40]},'
        '{"label":"outlier","bbox_2d":[500,500,450,700]}]}'
    )
    transform = ImageTransform((100, 100), (100, 100), (100, 100))
    record = parse_response("chart", raw, transform)
    assert record.status == "partial"
    assert record.predictions[0].bbox == pytest.approx((1, 2, 3, 4))
    assert [error.split(":")[0] for error in record.errors] == ["Instance 1", "Instance 3"]


@pytest.mark.parametrize(
    ("raw", "status"),
    [
        ('{"patterns":[]}', "valid"),
        ('{"patterns":[],}', "invalid"),
        ('{"patterns":[],"patterns":[]}', "invalid"),
        ('intro {"patterns":[]}', "invalid"),
        ('{"patterns":[{"label":"outlier","bbox_2d":[false,2,3,4]}]}', "invalid"),
    ],
)
def test_response_status_distinguishes_empty_from_invalid(raw, status):
    assert (
        parse_response("chart", raw, ImageTransform((10, 10), (10, 10), (10, 10))).status == status
    )


@pytest.mark.parametrize(
    ("number", "status"),
    [("NaN", "invalid"), ("Infinity", "invalid"), ("-Infinity", "invalid"), ("1e999", "partial")],
)
def test_response_rejects_non_json_constants_but_keeps_valid_siblings_of_bad_instances(
    number, status
):
    raw = (
        '{"patterns":[{"label":"outlier","bbox_2d":[1,2,3,4]},'
        f'{{"label":"batching","bbox_2d":[0,0,{number},5]}}]}}'
    )
    transform = ImageTransform((10, 10), (10, 10), (10, 10))
    result = parse_response("chart", raw, transform)
    assert result.status == status
    assert result.raw_output == raw
    assert [item.pattern_type for item in result.predictions] == (
        ["outlier"] if status == "partial" else []
    )


@pytest.mark.parametrize(
    ("failure", "nested", "systemic"),
    [
        (None, False, False),
        (ValueError("Invalid image grid"), False, False),
        (MemoryError("allocator"), False, True),
        (OSError(ENOMEM, "insufficient resources"), True, True),
        (OSError(ENOBUFS, "No buffer space available"), False, True),
        (OSError(ENOBUFS, "No buffer space available"), True, True),
        (OSError(ENOSPC, "disk full"), True, True),
        (RuntimeError("MTL command failed: OutOfMemory"), True, True),
    ],
)
def test_mlx_prediction_aborts_only_for_systemic_resource_errors(
    monkeypatch, failure, nested, systemic
):
    from dotted_charts.models import qwen_mlx

    def generate(*args, **kwargs):
        if nested:
            try:
                raise failure
            except Exception:
                raise ValueError("Model execution failed") from None
        if failure is not None:
            raise failure
        return SimpleNamespace(text="not JSON")

    transform = ImageTransform((10, 10), (10, 10), (10, 10))
    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(generate=generate))
    monkeypatch.setattr(qwen_mlx, "load_sample_image", lambda _: object())
    monkeypatch.setattr(qwen_mlx, "_prepare", lambda *_, **__: {"attention_mask": None})
    monkeypatch.setattr(qwen_mlx, "_transforms", lambda *_: [transform])
    model = SimpleNamespace(eval=lambda: None)
    if systemic:
        with pytest.raises(RuntimeError, match="Resource failure.*chart") as raised:
            qwen_mlx.predict(model, None, [sample()], (), max_new_tokens=8, rasters=set())
        assert str(failure) in str(raised.value)
    else:
        (result,) = qwen_mlx.predict(model, None, [sample()], (), max_new_tokens=8, rasters=set())
        assert result.status == "invalid"
        assert result.raw_output == ("not JSON" if failure is None else None)


def test_few_shot_requires_distinct_approved_train_charts_in_configured_order():
    first, second = sample("first"), sample("second")
    validation = sample("validation", "validation")
    assert few_shot_samples((first, second), ("second", "first")) == (second, first)
    for ids in (("missing",), ("first", "first"), ("validation",)):
        with pytest.raises(ValueError):
            few_shot_samples((first, second, validation), ids)


def test_mlx_completion_mask_covers_response_and_end_but_not_prompt_or_suffix():
    from dotted_charts.models.qwen_mlx import completion_mask

    assert completion_mask(
        [7, 42, 3], [7, 42, 3, 10, 11, 99, 2], end_id=99, image_id=42, limit=7
    ) == [0, 0, 0, 1, 1, 1, 0]


@pytest.mark.parametrize(
    ("tokens", "limit", "error"),
    [
        ([7, 42, 3, 10, 99, 2], 5, "exceeds max_seq_length"),
        ([7, 42, 8, 10, 99], 5, "native generation prefix"),
        ([7, 42, 3, 10], 5, "native end token"),
        ([7, 42, 3, 42, 99], 5, "native end token"),
    ],
)
def test_mlx_rejects_misaligned_or_truncated_supervision(tokens, limit, error):
    from dotted_charts.models.qwen_mlx import completion_mask

    with pytest.raises(ValueError, match=error):
        completion_mask([7, 42, 3], tokens, end_id=99, image_id=42, limit=limit)


def test_mlx_rasters_follow_each_images_grid_and_enforce_pixel_budget():
    from types import SimpleNamespace

    from dotted_charts.models.qwen_mlx import image_transforms

    images = [SimpleNamespace(size=(260, 100)), SimpleNamespace(size=(97, 223))]
    grids = [(1, 6, 16), (1, 14, 6)]
    transforms = image_transforms(images, grids, patch_size=16, max_pixels=25000)
    assert [transform.input_size for transform in transforms] == [(256, 96), (96, 224)]
    with pytest.raises(ValueError, match="Unexpected image grid"):
        image_transforms(images, grids, patch_size=16, max_pixels=22000)


@pytest.mark.parametrize(("limit", "expected"), [(None, (5, 15, 6)), (3, (5, 9, 3))])
def test_mlx_optimizer_budget_preserves_incomplete_microbatches(limit, expected):
    from dotted_charts.models.qwen_mlx_training import training_budget

    assert (
        training_budget(
            9,
            {"batch_size": 2, "gradient_accumulation": 4, "epochs": 3, "step_limit": limit},
        )
        == expected
    )
