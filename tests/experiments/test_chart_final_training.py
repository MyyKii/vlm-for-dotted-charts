import json
import shutil
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from training.dataset import load_dataset
from training.qwen import (
    QwenConfig,
    build_target_json,
    generate_qwen,
    load_qwen_assets,
    prepare_qwen,
)
from training.qwen_lora import QLoRAConfig, load_qlora, prepare_training_inputs
from training.runs import RunConfig, train


def test_qwen_multimodal_training_and_generation_with_tiny_weights(
    chart, dataset_file, visible_instances, tmp_path, tiny_qwen_model, monkeypatch
):
    from peft import LoraConfig, get_peft_model
    from transformers.feature_extraction_utils import BatchFeature

    gap, batch = visible_instances
    manifest = dataset_file([chart(1, instances=[gap, batch | {"visibility": "hard_negative"}])])
    (sample,) = load_dataset(manifest, root=tmp_path).select("train")
    assert json.loads(build_target_json(sample)) == {
        "patterns": [{"label": "temporal_gap", "bbox_2d": [172, 125, 250, 844]}]
    }
    settings = QwenConfig(model_id=str(tiny_qwen_model), max_pixels=2048, max_new_tokens=2)
    model, processor, revision = load_qwen_assets(settings, dtype="auto")
    assert revision is None
    eos = processor.tokenizer.eos_token_id
    model = get_peft_model(
        model,
        LoraConfig(
            r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", init_lora_weights=False
        ),
    )
    device = torch.device("cpu")
    with sample.load_image() as image:
        prompt, _ = prepare_qwen(processor, image, settings)
        inputs, transform = prepare_training_inputs(processor, image, sample, settings)
    assert isinstance(prompt, BatchFeature) and isinstance(inputs, BatchFeature)
    assert transform.input_size == (64, 32)
    size = prompt["input_ids"].shape[1]
    answer = inputs["input_ids"][:, size:]
    labels = inputs["labels"]
    assert labels[0, 0].item() == -100
    assert torch.equal(labels[:, 1:], answer)
    assert labels[0, 1].item() == processor.tokenizer.convert_tokens_to_ids("{")
    assert labels[0, -1].item() == eos
    assert torch.equal(inputs["pixel_values"], prompt["pixel_values"])
    assert (
        inputs["attention_mask"].shape
        == inputs["mm_token_type_ids"].shape
        == inputs["input_ids"].shape
    )
    assert torch.equal(inputs["mm_token_type_ids"][:, :size], prompt["mm_token_type_ids"])
    assert inputs["mm_token_type_ids"][:, size:].eq(0).all()

    full_labels = inputs["input_ids"].clone()
    full_labels[:, :size] = -100
    full = model(**(dict(inputs.to(device)) | {"labels": full_labels}), use_cache=False)
    full.loss.backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
    model.zero_grad()

    monkeypatch.setattr("training.runs._resolve_device", lambda _: device)
    monkeypatch.setattr("training.qwen_lora.load_qlora", lambda *args: (model, processor, {}))
    config = RunConfig(
        str(manifest),
        root=str(tmp_path),
        model="qwen",
        model_options={"model_id": settings.model_id, "max_pixels": settings.max_pixels},
        device="cuda",
        steps=1,
    )
    forwards = []
    with model.register_forward_hook(lambda _model, _args, output: forwards.append(output)):
        run = train(config, tmp_path / "trained")
    (suffix,) = forwards
    assert suffix.logits.shape[1] == answer.shape[1] + 1 < full.logits.shape[1]
    torch.testing.assert_close(suffix.logits, full.logits[:, size - 1 :])
    torch.testing.assert_close(suffix.loss, full.loss)
    torch.testing.assert_close(
        suffix.loss,
        torch.nn.functional.cross_entropy(suffix.logits[:, :-1].transpose(1, 2), answer),
    )
    assert run["losses"] == pytest.approx([full.loss.item()])
    assert run["cohort"]["hard_negatives_by_class"] == {"temporal_gap": 0, "batching": 1}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter.grad, gradients[name])
        else:
            assert parameter.grad is None
    with sample.load_image() as image:
        text, transform = generate_qwen(model.eval(), processor, image, settings, device)
    assert isinstance(text, str) and transform.input_size == (64, 32)


def test_qlora_uses_the_same_cached_base_for_weights_processor_and_adapter(
    tiny_qwen_model, tmp_path, monkeypatch
):
    from huggingface_hub import constants
    from peft import PeftConfig
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cache = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    repo = cache / "models--fixture--qwen"
    commit = "a" * 40
    shutil.copytree(tiny_qwen_model, repo / "snapshots" / commit)
    ref = repo / "refs" / "release"
    ref.parent.mkdir()
    ref.write_text(commit)

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr("peft.peft_model.infer_device", lambda: "cpu")
    base_loader, processor_loader = (
        AutoModelForImageTextToText.from_pretrained,
        AutoProcessor.from_pretrained,
    )
    loads = []

    def load_base(model_id, *, quantization_config, device_map, dtype, revision, **kwargs):
        assert quantization_config.load_in_4bit and device_map == {"": torch.device("cuda")}
        loads.append(("weights", model_id, revision))
        return base_loader(model_id, revision=revision, **kwargs)

    def load_processor(model_id, *, revision, **kwargs):
        loads.append(("processor", model_id, revision))
        return processor_loader(model_id, revision=revision, **kwargs)

    monkeypatch.setattr(AutoModelForImageTextToText, "from_pretrained", load_base)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", load_processor)
    settings = QLoRAConfig(model_id="fixture/qwen", revision="release")
    device = torch.device("cuda")
    model, _, effective = load_qlora(settings, device)
    assert effective["revision"] == model.peft_config["default"].revision == commit
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter, save_embedding_layers=False)
    stored = PeftConfig.from_pretrained(adapter)
    assert stored.base_model_name_or_path == settings.model_id and stored.revision == commit

    for requested in (None, commit, "release"):
        model, _, effective = load_qlora(replace(settings, revision=requested), device, adapter)
        assert effective["revision"] == model.peft_config["default"].revision == commit

    ref.write_text("b" * 40)
    with pytest.raises(ValueError, match=f"release.*resolves to {'b' * 40}.*requires {commit}"):
        load_qlora(settings, device, adapter)
    with pytest.raises(ValueError, match="adapter requires base 'fixture/qwen'"):
        load_qlora(replace(settings, model_id="fixture/other"), device, adapter)
    monkeypatch.chdir(tmp_path)
    (tmp_path / settings.model_id).mkdir(parents=True)
    with pytest.raises(ValueError, match=f"adapter requires Hub commit {commit}"):
        load_qlora(settings, device, adapter)
    assert (
        loads
        == [("weights", settings.model_id, commit), ("processor", settings.model_id, commit)] * 4
    )


def test_held_out_examples_cannot_enter_training_and_qlora_requires_cuda(tmp_path):
    with pytest.raises(ValueError, match="requires the train split"):
        train(RunConfig("missing.json", split="test", steps=1), tmp_path / "heldout")
    with pytest.raises(ValueError, match="requires a CUDA device"):
        load_qlora(QLoRAConfig(), torch.device("cpu"))
    config = RunConfig("missing.json", model="qwen", steps=1)
    with pytest.raises(ValueError, match="Qwen training has no explanation targets"):
        train(replace(config, model_options={"explanations": True}), tmp_path / "qwen")
    with pytest.raises(ValueError, match="requires a CUDA device"):
        train(config, tmp_path / "qwen")
    with pytest.raises(ValueError, match="Qwen training requires microbatch_size 1"):
        train(replace(config, device="cuda:0", microbatch_size=2), tmp_path / "qwen")
    with pytest.raises(ValueError, match="microbatch_size must be a positive integer"):
        replace(config, microbatch_size=0)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("budget", [None, -1, True, 1.5, "1"])
def test_dinov3_rejects_invalid_cache_budget(budget):
    with pytest.raises(ValueError, match="dino_feature_cache_mib must be a nonnegative integer"):
        RunConfig("fixture.json", dino_feature_cache_mib=budget)


def test_dinov3_reuses_frozen_features_within_byte_budget(
    chart, dataset_file, visible_instances, tiny_dino, tmp_path, monkeypatch
):
    from training.dinov3 import DinoDetector

    manifest = dataset_file([chart(1, instances=visible_instances), chart(2)])
    config = RunConfig(
        str(manifest),
        root=str(tmp_path),
        steps=6,
        model_options={"model_id": str(tiny_dino), "width_px": 64, "height_px": 32},
    )
    encode = DinoDetector.extract_features
    sizes = []

    def observe_encoding(model, pixels):
        features = encode(model, pixels)
        sizes.append(features.numel() * features.element_size())
        return features

    monkeypatch.setattr(DinoDetector, "extract_features", observe_encoding)
    assert config.dino_feature_cache_mib == 0
    baseline = train(config, tmp_path / "default")
    assert len(sizes) == 6
    assert baseline["feature_cache"]["bytes"] == baseline["feature_cache"]["hits"] == 0
    (chart_bytes,) = set(sizes)

    sizes.clear()
    disabled = train(replace(config, dino_feature_cache_mib=0), tmp_path / "uncached")
    assert len(sizes) == 6
    assert disabled["feature_cache"] == baseline["feature_cache"]
    assert disabled["losses"] == pytest.approx(baseline["losses"])

    sizes.clear()
    cached = train(replace(config, dino_feature_cache_mib=1), tmp_path / "cached")
    assert len(sizes) == 2
    assert cached["feature_cache"]["encoder_forwards"] == 2
    assert cached["feature_cache"]["bytes"] == 2 * chart_bytes <= 1024**2
    assert cached["losses"] == pytest.approx(baseline["losses"])
    assert cached["transforms"] == baseline["transforms"]


def test_dinov3_cache_batches_misses_and_retains_independent_grids(
    chart, dataset_file, visible_instances, tiny_dino, tmp_path, monkeypatch
):
    from training.dinov3 import DinoConfig, load_dino
    from training.runs import _dino_batch_loss

    path = dataset_file([chart(1, instances=visible_instances), chart(2, size=(128, 128))])
    samples = list(load_dataset(path, root=tmp_path).select("train"))
    device = torch.device("cpu")
    model = load_dino(DinoConfig(model_id=str(tiny_dino), width_px=64, height_px=32), device)
    stats = dict.fromkeys(("bytes", "hits", "misses", "encoder_forwards", "encoder_charts"), 0)
    cache, transforms = {}, {}
    byte_budget = 32 * 2 * 4 * 4
    produced = []
    extract = model.extract_features

    def observe(pixel_values):
        grids = extract(pixel_values)
        produced.append(grids)
        return grids

    monkeypatch.setattr(model, "extract_features", observe)
    kwargs = dict(
        model=model,
        device=device,
        transforms=transforms,
        cache=cache,
        cache_budget=byte_budget,
        cache_stats=stats,
    )
    _dino_batch_loss(
        samples, **(kwargs | {"cache_budget": byte_budget - 1, "cache_stats": stats.copy()})
    )
    assert not cache
    produced.clear()
    initial = _dino_batch_loss(samples, **kwargs)
    (grid, transform) = cache[samples[0].image_sha256]
    assert transform == transforms[samples[0].sample_id]
    assert grid.untyped_storage().nbytes() == byte_budget and grid.dtype == produced[0].dtype
    assert grid.untyped_storage().data_ptr() != produced[0].untyped_storage().data_ptr()
    torch.testing.assert_close(grid, produced[0][0])

    initial.backward()
    gradients = [p.grad.clone() for p in model.head.parameters()]
    model.zero_grad()
    transforms.clear()
    mixed = _dino_batch_loss(samples[::-1], **kwargs)
    assert list(transforms) == [sample.sample_id for sample in samples[::-1]]
    torch.testing.assert_close(mixed, initial)
    mixed.backward()
    for parameter, gradient in zip(model.head.parameters(), gradients, strict=True):
        torch.testing.assert_close(parameter.grad, gradient)
    assert [len(grids) for grids in produced] == [2, 1]
    assert stats == {
        "bytes": byte_budget,
        "hits": 1,
        "misses": 3,
        "encoder_forwards": 2,
        "encoder_charts": 3,
    }

    model.eval()
    kwargs["cache_budget"] *= 2
    with torch.inference_mode():
        validation = _dino_batch_loss(samples, **kwargs)
    torch.testing.assert_close(validation, initial)
    assert len(cache) == 1 and stats["hits"] == 2 and stats["bytes"] == byte_budget


@pytest.mark.parametrize(
    ("invalid_loss", "message"),
    [(True, "Nonfinite training loss"), (False, "nonfinite gradients")],
)
def test_optimizer_rejects_nonfinite_training(invalid_loss, message):
    from training.runs import _train_steps

    model = torch.nn.Linear(1, 1, bias=False)
    if not invalid_loss:
        model.weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))

    def batch_loss(batch):
        prediction = model(torch.ones(1, 1)).sum()
        return prediction * float("nan") if invalid_loss else prediction

    with pytest.raises(ValueError, match=message):
        _train_steps(model, iter([[]]), batch_loss, RunConfig("fixture.json", steps=1), 1)


def test_nonfinite_validation_leaves_output_available_for_retry(
    chart, dataset_file, tiny_dino, tmp_path, monkeypatch
):
    from training.dinov3 import DinoDetector

    path = dataset_file(
        [chart(1), chart(2), *(chart(i, group="validation") for i in range(3, 6))],
        {"demo": "train", "validation": "validation"},
    )
    config = RunConfig(
        str(path),
        root=str(tmp_path),
        steps=1,
        microbatch_size=2,
        dino_feature_cache_mib=1,
        validation_ids=["chart_3", "chart_4", "chart_5"],
        model_options={"model_id": str(tiny_dino), "width_px": 64, "height_px": 32},
    )
    output = tmp_path / "trained"
    loss_for = DinoDetector.loss_from_features

    def invalid_validation(model, features, transform, targets, unresolved, **kwargs):
        loss = loss_for(model, features, transform, targets, unresolved, **kwargs)
        return loss if model.training else loss.new_tensor(float("nan"))

    with monkeypatch.context() as failed:
        failed.setattr(DinoDetector, "loss_from_features", invalid_validation)
        failed.setattr(
            "training.runs.log_run", lambda *args: pytest.fail("Tracked failed training")
        )
        with pytest.raises(ValueError, match="Nonfinite final validation loss"):
            train(config, output)
    assert not output.exists()
    validation = []

    def record_validation(model, features, transforms, targets, unresolved, **kwargs):
        loss = loss_for(model, features, transforms, targets, unresolved, **kwargs)
        if not model.training:
            validation.append((len(features), float(loss)))
        return loss

    monkeypatch.setattr(DinoDetector, "loss_from_features", record_validation)
    result = train(config, output)
    assert [count for count, _ in validation] == [2, 1]
    assert result["validation_loss"] == pytest.approx(sum(n * loss for n, loss in validation) / 3)
    stats = result["feature_cache"]
    training_stats = {
        "hits": 0,
        "misses": 2,
        "bytes": 2 * 32 * 2 * 4 * 4,
        "encoder_forwards": 1,
        "encoder_charts": 2,
    }
    assert stats == training_stats | {"per_rank": [training_stats]}
    assert (output / "head.pt").is_file()


def test_final_scoring_reuses_test_prediction_contract(chart, dataset_file, tmp_path):
    from training.dataset import TARGET_POLICY_VERSION
    from training.runs import evaluate_run

    path = dataset_file([chart(1, group="new_process")], {"new_process": "test"})
    dataset = load_dataset(path, root=tmp_path)
    config = RunConfig(str(path), root=str(tmp_path), split="test")
    predictions = tmp_path / "predictions.json"
    artifact = {
        "schema_version": 1,
        "dataset_version": dataset.dataset_version,
        "annotation_policy_version": dataset.annotation_policy_version,
        "dataset_sha256": dataset.manifest_sha256,
        "split": "selection",
        "sample_ids": ["chart_1"],
        "config": {
            "model": "dinov3",
            "model_options": {},
            "checkpoint": "head.pt",
            "device": "cpu",
            "seed": 42,
        },
        "effective_model": {"model_id": "fixture"},
        "samples": [{"sample_id": "chart_1", "status": "ok", "predictions": []}],
    }
    predictions.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="requested evaluation in split"):
        evaluate_run(config, predictions, tmp_path / "scores")
    predictions.write_text(json.dumps(artifact | {"split": "test"}))
    with pytest.raises(ValueError, match="requested evaluation in target_policy_version"):
        evaluate_run(config, predictions, tmp_path / "scores")
    predictions.write_text(
        json.dumps(artifact | {"split": "test", "target_policy_version": TARGET_POLICY_VERSION})
    )
    result = evaluate_run(config, predictions, tmp_path / "scores")
    assert result["confirmed_negative_charts"] == 1
    assert json.loads((tmp_path / "scores" / "run.json").read_text())["split"] == "test"
