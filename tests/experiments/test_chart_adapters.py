import json
import math
from contextlib import contextmanager

import pytest
import torch
from PIL import Image

from training.dataset import LABELS, Instance, load_dataset
from training.dinov3 import DinoConfig, load_dino
from training.image_space import ImageTransform
from training.qwen import (
    QwenConfig,
    build_target_json,
    normalize_box,
    parse_qwen,
    prepare_qwen,
)
from training.qwen_lora import prepare_training_inputs


def test_original_pixel_round_trip_with_resize_crop_and_padding():
    resize = ImageTransform.resize((2400, 1200), (1024, 512))
    example = (720, 120, 840, 1080)
    assert resize.to_input(example) == pytest.approx((307.2, 51.2, 358.4, 460.8))
    assert resize.to_original(resize.to_input(example)) == pytest.approx(example)
    transform = ImageTransform.resize((100, 80), (120, 120), crop=(20, 10, 80, 40), letterbox=True)
    assert transform.content_xyxy == (0, 30, 120, 90)
    box = (30, 20, 60, 35)
    input_box = transform.to_input(box)
    assert input_box == (20, 50, 80, 80)
    assert transform.to_original(input_box) == box
    assert transform.to_original((20, 0, 100, 25)) is None
    assert transform.to_input((0, 5, 23, 18)) == (0, 30, 6, 46)
    with Image.new("RGB", (100, 80), "black") as image:
        framed = transform.apply(image)
        assert framed.getpixel((60, 20)) == (255, 255, 255)
        assert framed.getpixel((60, 60)) == (0, 0, 0)


def test_image_transform_matches_original_raster_operations_and_owns_result():
    with Image.new("RGB", (4, 3)) as image:
        image.putpixel((1, 1), (255, 150, 100))
        transforms = (
            ImageTransform.resize(image.size, image.size),
            ImageTransform.resize(image.size, (4, 4), crop=(0, 1, 4, 3), letterbox=True),
        )
        for transform in transforms:
            left, top, right, bottom = transform.content_xyxy
            with (
                image.convert("RGB")
                .crop(transform.crop_xyxy)
                .resize((right - left, bottom - top), Image.Resampling.BICUBIC) as content,
                Image.new("RGB", transform.input_size, "white") as expected,
                transform.apply(image) as result,
            ):
                expected.paste(content, (left, top))
                assert result.tobytes() == expected.tobytes()
        assert image.getpixel((1, 1)) == (255, 150, 100)
        with image.convert("L") as gray, transforms[0].apply(gray) as converted:
            assert converted.mode == "RGB"
            assert converted.getpixel((1, 1)) == (gray.getpixel((1, 1)),) * 3


def test_qwen_targets_and_round_trip(
    chart, dataset_file, visible_instances, tiny_qwen_processor, tmp_path, monkeypatch
):
    legacy = visible_instances[0] | {"evidence": "Events bracket an empty interval."}
    source = dataset_file([chart(1, instances=[legacy, visible_instances[1]]), chart(2)])
    dataset = load_dataset(source, root=tmp_path)
    positive, negative = dataset.select("train")
    answer = build_target_json(positive)
    returned = parse_qwen(answer, ImageTransform.resize(positive.size, (1024, 512)))
    for prediction, item in zip(returned, positive.targets, strict=True):
        assert prediction.label == item.label
        assert prediction.bbox_xyxy == pytest.approx(item.bbox_xyxy, abs=0.07)
    assert all(set(row) == {"label", "bbox_2d"} for row in json.loads(answer)["patterns"])
    assert json.loads(build_target_json(negative)) == {"patterns": []}
    apply_template = tiny_qwen_processor.apply_chat_template
    messages = []

    def capture(turns, **kwargs):
        messages.append(turns)
        return apply_template(turns, **kwargs)

    with monkeypatch.context() as observe, positive.load_image() as image:
        observe.setattr(tiny_qwen_processor, "apply_chat_template", capture)
        prepare_qwen(tiny_qwen_processor, image, QwenConfig(explanations=True))
        visual, prompt = messages[0][0]["content"]
        assert visual == {"type": "image", "image": image}
        assert "Add one explanation" in prompt["text"]

    tokenizer = tiny_qwen_processor.tokenizer
    for sample in (positive, negative):
        with sample.load_image() as image:
            inputs, _ = prepare_training_inputs(tiny_qwen_processor, image, sample, QwenConfig())
        expected = tokenizer(build_target_json(sample), add_special_tokens=False).input_ids
        assert inputs["labels"][inputs["labels"] != -100].tolist() == [
            *expected,
            tokenizer.eos_token_id,
        ]


def test_qwen_grounding_for_crop_and_padded_input():
    transform = ImageTransform.resize((100, 80), (100, 100), crop=(10, 10, 90, 50), letterbox=True)
    box = (26, 18, 58, 34)
    pattern = {
        "label": "batching",
        "bbox_2d": normalize_box(transform.to_input(box), transform.input_size),
    }
    text = "<think>discarded</think>\n```json\n" + json.dumps({"patterns": [pattern]}) + "\n```"
    assert parse_qwen(text, transform)[0].bbox_xyxy == pytest.approx(box)
    assert parse_qwen('{"patterns": []}', transform) == ()


@pytest.mark.parametrize(
    "text",
    [
        "unstructured",
        "{}",
        '{"patterns":null}',
        '{"patterns":[{"label":"wrong","bbox_2d":[1,2,3,4]}]}',
        '{"patterns":[{"label":"batching","bbox_2d":[0,0,1001,500]}]}',
        '{"patterns":[{"label":"batching","bbox_2d":[0,0,100,100]}]}',
    ],
)
def test_invalid_qwen_responses(text):
    transform = ImageTransform.resize((100, 30), (100, 100), letterbox=True)
    with pytest.raises(ValueError):
        parse_qwen(text, transform)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_frozen_dino_grid_gradients_and_decode(
    tiny_dino, chart, dataset_file, visible_instances, tmp_path, dtype
):
    (sample,) = load_dataset(
        dataset_file([chart(1, instances=visible_instances)]), root=tmp_path
    ).select("train")
    detector = load_dino(
        DinoConfig(
            model_id=str(tiny_dino),
            width_px=64,
            height_px=32,
            backbone_dtype=str(dtype).removeprefix("torch."),
        ),
        torch.device("cpu"),
    )
    assert next(detector.encoder.parameters()).dtype == dtype
    assert all(p.dtype == torch.float32 for p in detector.head.parameters())
    with sample.load_image() as image:
        pixels, transform = detector.preprocess_image(image)
        assert pixels.shape == (1, 3, 32, 64) and pixels.dtype == torch.float32
        features = detector.extract_features(pixels)
        assert features.shape == (1, 32, 2, 4) and features.dtype == dtype
        assert detector.predict(image)[0] == ()
        loss = detector.loss_from_features(
            features, (transform,), ((*sample.targets, sample.targets[0]),)
        )
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in detector.head.parameters())
    assert all(p.grad is None and not p.requires_grad for p in detector.encoder.parameters())

    raw = torch.zeros(2, 2, 4, 5)
    raw[..., 0] = -20
    for channel, item in enumerate(sample.targets):
        x1, y1, x2, y2 = transform.to_input(item.bbox_xyxy)
        raw[channel, 0, 0] = torch.tensor(
            [
                20,
                (x1 + x2) / 128 - 0.125,
                (y1 + y2) / 64 - 0.25,
                math.log((x2 - x1) / 64),
                math.log((y2 - y1) / 32),
            ]
        )
    decoded = detector.decode(raw, transform)
    assert len(decoded) == 2
    for prediction, item in zip(decoded, sample.targets, strict=True):
        assert prediction.bbox_xyxy == pytest.approx(item.bbox_xyxy)


def test_unsupported_cuda_precision_reports_selected_device_before_loading(monkeypatch):
    from transformers import AutoModel

    selected = None

    @contextmanager
    def select_device(device):
        nonlocal selected
        selected = device
        yield

    def supports_bf16(*, including_emulation):
        assert selected == torch.device("cuda:1") and not including_emulation
        return False

    monkeypatch.setattr(torch.cuda, "device", select_device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supports_bf16)
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda *a, **k: pytest.fail("Loaded weights"))
    with pytest.raises(ValueError, match="bfloat16 is unsupported on cuda:1"):
        load_dino(DinoConfig(backbone_dtype="bfloat16"), torch.device("cuda:1"))
    with pytest.raises(ValueError, match="backbone_dtype must be"):
        DinoConfig(backbone_dtype="float64")


def test_dinov3_batch_uses_both_charts_and_their_own_transforms(
    tiny_dino, chart, dataset_file, visible_instances, tmp_path
):
    manifest = dataset_file(
        [
            chart(1, instances=visible_instances[:1]),
            chart(2, size=(128, 128), instances=visible_instances[1:]),
        ]
    )
    samples = load_dataset(manifest, root=tmp_path).select("train")
    detector = load_dino(
        DinoConfig(model_id=str(tiny_dino), width_px=64, height_px=32), torch.device("cpu")
    )
    prepared = []
    for sample in samples:
        with sample.load_image() as image:
            prepared.append(detector.preprocess_image(image))
    pixels, transforms = zip(*prepared, strict=True)
    assert transforms[0].content_xyxy != transforms[1].content_xyxy
    features = detector.extract_features(torch.cat(pixels))
    targets = tuple(sample.targets for sample in samples)
    batch_loss = detector.loss_from_features(features, transforms, targets)
    separate = [
        detector.loss_from_features(features[i : i + 1], (transform,), (instances,))
        for i, (transform, instances) in enumerate(zip(transforms, targets, strict=True))
    ]
    torch.testing.assert_close(batch_loss, torch.stack(separate).mean())
    assert not torch.isclose(
        batch_loss, detector.loss_from_features(features, transforms, (targets[0], ()))
    )
    batch_loss.backward()
    assert any(p.grad is not None and p.grad.ne(0).any() for p in detector.head.parameters())
    assert all(p.grad is None and not p.requires_grad for p in detector.encoder.parameters())


def test_qwen_processor_honors_pixel_budget(tiny_qwen_processor):
    with Image.new("RGB", (256, 128), "white") as image:
        inputs, transform = prepare_qwen(tiny_qwen_processor, image, QwenConfig(max_pixels=2048))
    assert transform.input_size == (64, 32)
    assert inputs["image_grid_thw"].tolist() == [[1, 2, 4]]
    assert inputs["mm_token_type_ids"].eq(1).sum() == 2


def test_dinov3_masks_only_unmatched_slots_in_the_affected_chart(tiny_dino, monkeypatch):
    detector = load_dino(
        DinoConfig(model_id=str(tiny_dino), width_px=64, height_px=32), torch.device("cpu")
    )
    transforms = (
        ImageTransform.resize((128, 128), (64, 32), letterbox=True),
        ImageTransform.resize((128, 64), (64, 32)),
    )
    gap = Instance("gap", "temporal_gap", "partial", (90, 80, 110, 110))
    batch = Instance("batch", "batching", "visible", (24, 15, 40, 49))
    unknown_gap = Instance("unknown-gap", "temporal_gap", "partial", None)
    narrow_batch = Instance("narrow", "batching", "ambiguous", (62, 0, 66, 64))
    scores = torch.zeros(2, len(LABELS), 2, 4, 5, requires_grad=True)
    monkeypatch.setattr(
        detector, "_head_outputs_from_features", lambda features: scores[: len(features)]
    )
    features = torch.empty(2, 0)
    loss = detector.loss_from_features(
        features, transforms, ((gap, batch), ()), ((unknown_gap, narrow_batch), ())
    )
    (grad,) = torch.autograd.grad(loss, scores)
    assert grad[0, 0, ..., 0].count_nonzero() == 1
    assert grad[0, 0, 1, 2, 0] < 0 and grad[0, 0, 1, 2, 1:].count_nonzero() > 0
    # The narrow box straddles two patch columns and ends at the row boundary.
    # Its first slot still receives the confirmed box's gradients.
    assert grad[0, 1, 0, 1, 0] < 0 and grad[0, 1, 0, 1, 1:].count_nonzero() > 0
    assert grad[0, 1, 0, 2].count_nonzero() == 0
    assert grad[0, 1, ..., 0].count_nonzero() == 7
    assert (grad[1, ..., 0] > 0).all()

    unknown_batch = Instance("unknown-batch", "batching", "ambiguous", None)
    hard_negative = Instance("lookalike", "batching", "hard_negative", narrow_batch.bbox_xyxy)
    loss = detector.loss_from_features(
        features[:1],
        transforms[:1],
        ((gap,),),
        ((unknown_batch,),),
        hard_negatives=((hard_negative,),),
    )
    (grad,) = torch.autograd.grad(loss, scores)
    assert grad[0, 0, 1, 2, 0] < 0
    assert (grad[0, 1, 0, 1:3, 0] > 0).all()
    assert grad[0, 1, ..., 0].count_nonzero() == 2
    assert grad[0, 1, ..., 1:].count_nonzero() == 0

    masked = detector.loss_from_features(
        features[:1], transforms[:1], ((),), ((unknown_gap, unknown_batch),)
    )
    assert masked.item() == 0
    masked.backward()
    assert scores.grad.count_nonzero() == 0
