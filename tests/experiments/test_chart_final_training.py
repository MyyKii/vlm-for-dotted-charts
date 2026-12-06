import json
import shutil
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from training.dataset import load_dataset
from training.qwen import QwenConfig, generate_qwen, load_qwen_assets, prepare_qwen
from training.qwen_lora import QLoRAConfig, load_qlora, supervised_inputs
from training.runs import RunConfig, train


def test_qwen_multimodal_training_and_generation_with_tiny_weights(
    chart, dataset_file, visible_instances, tmp_path, tiny_qwen_model, monkeypatch
):
    from peft import LoraConfig, get_peft_model
    from transformers.feature_extraction_utils import BatchFeature

    manifest = dataset_file([chart(1, instances=visible_instances)])
    (sample,) = load_dataset(manifest, root=tmp_path).select("train")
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
        inputs, transform = supervised_inputs(processor, image, sample, settings)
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

    monkeypatch.setattr("training.runs._device", lambda _: device)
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
    encode = DinoDetector.encode_image
    sizes = []

    def observe_encoding(model, image):
        features, transform = encode(model, image)
        sizes.append(features.untyped_storage().nbytes())
        return features, transform

    monkeypatch.setattr(DinoDetector, "encode_image", observe_encoding)
    monkeypatch.setattr("training.runs.DINO_FEATURE_CACHE_BYTES", 0)
    baseline = train(config, tmp_path / "uncached")
    assert len(sizes) == 6
    (chart_bytes,) = set(sizes)

    sizes.clear()
    monkeypatch.setattr("training.runs.DINO_FEATURE_CACHE_BYTES", chart_bytes - 1)
    too_small = train(config, tmp_path / "oversized-entry")
    assert len(sizes) == 6
    assert too_small["losses"] == pytest.approx(baseline["losses"])

    sizes.clear()
    monkeypatch.setattr("training.runs.DINO_FEATURE_CACHE_BYTES", chart_bytes)
    cached = train(config, tmp_path / "single-entry")
    assert len(sizes) == 4
    assert cached["losses"] == pytest.approx(baseline["losses"])
    assert cached["transforms"] == baseline["transforms"]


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
        validation_ids=["chart_3", "chart_4", "chart_5"],
        model_options={"model_id": str(tiny_dino), "width_px": 64, "height_px": 32},
    )
    output = tmp_path / "trained"
    loss_for = DinoDetector.loss_from_features

    def invalid_validation(model, features, transform, targets, unresolved):
        loss = loss_for(model, features, transform, targets, unresolved)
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

    def record_validation(model, features, transforms, targets, unresolved):
        loss = loss_for(model, features, transforms, targets, unresolved)
        if not model.training:
            validation.append((len(features), float(loss)))
        return loss

    monkeypatch.setattr(DinoDetector, "loss_from_features", record_validation)
    result = train(config, output)
    assert [count for count, _ in validation] == [2, 1]
    assert result["validation_loss"] == pytest.approx(sum(n * loss for n, loss in validation) / 3)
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
