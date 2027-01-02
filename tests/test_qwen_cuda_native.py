"""Small offline CPU checks with the CUDA route's actual native trainer and processor."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from dotted_charts.data.samples import Sample
from dotted_charts.models import qwen_cuda_training
from dotted_charts.models.predictions import ChartPrediction, Prediction, RunMetadata
from dotted_charts.models.qwen_cuda import (
    _generation_inputs,
    attach_adapter,
    messages_for_chart,
    predict,
    training_collator,
)
from dotted_charts.models.qwen_runs import _settings
from dotted_charts.review.store import PatternAnnotation


@pytest.fixture
def native():
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )
    from trl.chat_template_utils import qwen3_5_think_chat_template

    specials = [
        "<pad>",
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<think>",
        "</think>",
    ]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({token: i for i, token in enumerate(specials + alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(specials)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<|im_end|>"
    )
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(
            patch_size=4, merge_size=2, size={"shortest_edge": 64, "longest_edge": 2048}
        ),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
        chat_template=qwen3_5_think_chat_template,
    )
    model_config = Qwen3_5Config(
        image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tokenizer.convert_tokens_to_ids("<|vision_end|>"),
        text_config={
            "vocab_size": len(tokenizer),
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "layer_types": ["full_attention"],
            "eos_token_id": 3,
            "pad_token_id": 0,
            "attention_dropout": 0.0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 4,
            "out_hidden_size": 16,
            "num_position_embeddings": 64,
        },
    )
    return torch, processor, lambda: Qwen3_5ForConditionalGeneration(model_config)


@pytest.fixture
def charts(tmp_path):
    path = tmp_path / "chart.png"
    Image.new("RGB", (37, 19), "white").save(path)
    positive = PatternAnnotation("cluster", "positive", (3, 5, 12, 14), "visible")
    return [
        Sample(str(i), path, 37, 19, "train", "source", (positive,) if i % 2 else ())
        for i in range(5)
    ]


@pytest.mark.parametrize("template", ["qwen3_5_think_chat_template", "qwen3_8_v2_chat_template"])
def test_native_qwen_processor_masks_json_and_turn_end(native, charts, template):
    from trl import chat_template_utils

    _, processor, _ = native
    processor.chat_template = getattr(chat_template_utils, template)
    rasters = set()
    examples = [{"sample": chart} for chart in charts[:2]]
    batch = training_collator(processor, 4096, rasters)(examples)
    assert batch["image_grid_thw"].shape == (2, 3)
    assert len(rasters) == 1
    assert next(iter(rasters)).input_size == (40, 16)
    labels = [processor.tokenizer.decode(row[row != -100]) for row in batch["labels"]]
    assert labels[0] == '{"patterns":[]}<|im_end|>'
    assert labels[1].endswith("]}<|im_end|>")
    assert json.loads(labels[1].removesuffix("<|im_end|>"))["patterns"][0]["label"] == "cluster"
    with pytest.raises(ValueError, match="Chart 0: .* exceed sequence limit"):
        training_collator(processor, 16, set())(examples)


def test_native_qwen_prediction_controls_and_resource_failure(
    native, charts, tmp_path, monkeypatch
):
    torch, processor, build_model = native
    settings = {
        "model_id": "test/tiny-qwen",
        "revision": "a" * 40,
        "target_modules": ["q_proj"],
        "rank": 2,
        "alpha": 4,
        "dropout": 0.0,
    }
    base = build_model()
    base.name_or_path = settings["model_id"]
    model, _ = attach_adapter(base, settings, training=True)
    rasters = set()
    native_output = predict(model, processor, charts[:1], (), max_new_tokens=1, rasters=rasters)
    assert [row.chart_id for row in native_output] == ["0"]
    assert model.training
    calls = []

    def generate(input_ids, image_grid_thw, **kwargs):
        calls.append(model.get_model_status().enabled)
        turns = processor.tokenizer.decode(input_ids[0]).split("<|im_start|>assistant\n")
        assert len(turns) == 4
        assert '"label":"cluster"' in turns[1]
        assert turns[2].startswith('{"patterns":[]}<|im_end|>')
        assert image_grid_thw.shape == (3, 3)
        assert not kwargs["do_sample"] and kwargs["num_beams"] == 1
        answer = processor.tokenizer('{"patterns":[]}<|im_end|>', return_tensors="pt")
        return torch.cat((input_ids, answer["input_ids"]), dim=1)

    monkeypatch.setattr(model, "generate", generate)
    for off in (False, True):
        (output,) = predict(
            model,
            processor,
            charts[2:3],
            (charts[1], charts[0]),
            max_new_tokens=64,
            rasters=rasters,
            adapter_off=off,
        )
        assert (output.chart_id, output.status, output.raw_output) == (
            "2",
            "valid",
            '{"patterns":[]}<|im_end|>',
        )
    assert calls == [True, False]

    wide = tmp_path / "wide.png"
    Image.new("RGB", (201, 1)).save(wide)
    unsupported = replace(charts[3], image_path=wide, width=201, height=1)
    results = predict(
        model,
        processor,
        [unsupported, charts[2]],
        (charts[1], charts[0]),
        max_new_tokens=64,
        rasters=rasters,
    )
    assert [(row.chart_id, row.status) for row in results] == [("3", "invalid"), ("2", "valid")]
    assert "aspect ratio" in results[0].errors[0]
    assert results[0].raw_output is None
    with pytest.raises(OSError, match="chart 0"):
        predict(
            model,
            processor,
            [replace(charts[0], image_path=tmp_path / "missing.png")],
            (),
            max_new_tokens=64,
            rasters=rasters,
        )
    with pytest.raises(ValueError, match="chart 0.*dimensions"):
        predict(
            model, processor, [replace(charts[0], width=1)], (), max_new_tokens=64, rasters=rasters
        )

    def out_of_memory(**kwargs):
        raise torch.OutOfMemoryError("synthetic allocation failure")

    monkeypatch.setattr(model, "generate", out_of_memory)
    with pytest.raises(RuntimeError, match="chart 0: synthetic allocation failure") as failure:
        predict(model, processor, charts, (), max_new_tokens=1, rasters=rasters, adapter_off=True)
    assert isinstance(failure.value.__cause__, torch.OutOfMemoryError)
    assert model.training and model.get_model_status().enabled

    def incompatible_model(**kwargs):
        raise ValueError("image tokens do not match model features")

    monkeypatch.setattr(model, "generate", incompatible_model)
    with pytest.raises(ValueError, match="model features"):
        predict(model, processor, charts, (), max_new_tokens=1, rasters=rasters)


@pytest.fixture
def native_runs(native, charts, tmp_path, monkeypatch):
    torch, processor, build_model = native
    validation = [
        replace(chart, chart_id=f"val-{chart.chart_id}", split="validation", source_group="val")
        for chart in charts[:2]
    ]
    seen = []

    def validation_predictions(model, processor, samples, demonstrations, **kwargs):
        seen.extend(sample.chart_id for sample in samples)
        return [
            ChartPrediction(
                sample.chart_id,
                (Prediction("cluster", (3, 5, 12, 14)),) if sample.annotations else (),
                raw_output=None,
            )
            for sample in samples
        ]

    monkeypatch.setattr(qwen_cuda_training, "predict", validation_predictions)
    initial = _settings(
        {
            "backend": "cuda",
            "model_id": "test/tiny-qwen",
            "revision": "a" * 40,
            "quantization": "none",
            "target_modules": ["q_proj", "v_proj"],
            "rank": 2,
            "dropout": 0.0,
            "epochs": 2,
            "learning_rate": 0.01,
            "grad_clip": None,
            "scheduler": "constant",
            "gradient_checkpointing": True,
        },
        training=True,
    )

    def launch(name, batch, accumulation, resume=None, *, simulated_nf4=False, **overrides):
        config = {
            **initial,
            "batch_size": batch,
            "gradient_accumulation": accumulation,
            **overrides,
        }
        torch.manual_seed(19)
        base = build_model()
        base.name_or_path = initial["model_id"]
        model, tensors = attach_adapter(base, config, resume[0] if resume else None, training=True)
        if simulated_nf4:
            assert {value["dtype"] for value in tensors.values()} == {"torch.float32"}
            model.is_loaded_in_4bit = True
        run = tmp_path / name
        run.mkdir()
        contract = {}
        metadata = RunMetadata(
            run_id=name,
            model_id=config["model_id"],
            model_revision=config["revision"],
            code_commit="b" * 40,
            effective_config={"adapter": contract},
            split="validation",
            protocol_ref="test",
            data_refs={},
        )
        qwen_cuda_training.train(
            model,
            processor,
            charts,
            validation,
            config,
            run,
            metadata,
            contract,
            set(),
            resume,
        )
        return run

    return launch, initial, validation, seen


@pytest.fixture
def update_trace(monkeypatch):
    from transformers import TrainerCallback
    from trl import SFTTrainer

    gradients = {}
    windows = {}
    native_init = SFTTrainer.__init__
    native_batches = SFTTrainer.get_batch_samples

    class ObserveUpdates(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
            gradients.setdefault(Path(args.output_dir).name, []).append(
                {
                    name: param.grad.detach().clone()
                    for name, param in model.named_parameters()
                    if param.requires_grad
                }
            )

    def observe_init(trainer, **kwargs):
        collate = kwargs["data_collator"]

        def with_chart_ids(rows):
            batch = collate(rows)
            if not rows[0]["chart_id"].startswith("val-"):
                batch["test_chart_ids"] = [row["chart_id"] for row in rows]
            return batch

        native_init(
            trainer,
            **{**kwargs, "data_collator": with_chart_ids},
        )
        trainer.add_callback(ObserveUpdates())

    def observe_windows(trainer, iterator, size, device):
        batches, tokens = native_batches(trainer, iterator, size, device)
        windows.setdefault(Path(trainer.args.output_dir).name, []).append(
            [chart_id for batch in batches for chart_id in batch.pop("test_chart_ids")]
        )
        return batches, tokens

    monkeypatch.setattr(SFTTrainer, "__init__", observe_init)
    monkeypatch.setattr(SFTTrainer, "get_batch_samples", observe_windows)

    return windows, gradients


def test_native_sft_gradients_and_updates_match_full_batches(
    native, charts, native_runs, update_trace
):
    from safetensors.torch import load_file

    torch, _, _ = native
    launch, _, _, seen = native_runs
    windows, gradients = update_trace
    full = launch("full", 3, 1)
    accumulated = launch("accumulated", 1, 3)
    assert seen == ["val-0", "val-1"] * 4
    assert windows["full"] == windows["accumulated"]
    assert [len(window) for window in windows["full"]] == [3, 2, 3, 2]
    for start in (0, 2):
        assert sorted(windows["full"][start] + windows["full"][start + 1]) == [
            chart.chart_id for chart in charts
        ]
        assert {len(charts[int(chart_id)].annotations) for chart_id in windows["full"][start]} == {
            0,
            1,
        }
    assert len(gradients["full"]) == len(gradients["accumulated"]) == 4
    for actual_gradients, reference_gradients in zip(
        gradients["accumulated"], gradients["full"], strict=True
    ):
        torch.testing.assert_close(actual_gradients, reference_gradients, rtol=2e-5, atol=2e-6)
    best, best_info = qwen_cuda_training.checkpoint(accumulated, "best")
    assert best_info["optimizer_step"] == 2  # Equal F1 at epoch two retains epoch one.
    assert not (best / "optimizer.pt").exists()
    last, _ = qwen_cuda_training.checkpoint(accumulated, "last")
    full_last, _ = qwen_cuda_training.checkpoint(full, "last")
    actual = load_file(last / "adapter_model.safetensors")
    reference = load_file(full_last / "adapter_model.safetensors")
    assert any(tensor.abs().sum() > 0 for key, tensor in actual.items() if "lora_B" in key)
    for name in actual:
        torch.testing.assert_close(actual[name], reference[name], rtol=2e-5, atol=2e-6)
    metrics = [
        json.loads(line)
        for line in (accumulated / "training_metrics.jsonl").read_text().splitlines()
    ]
    assert [row["optimizer_batch_sizes"] for row in metrics if "optimizer_batch_sizes" in row] == [
        [3, 2],
        [3, 2],
    ]


def test_native_sft_resume_matches_dropout_cosine_and_early_stopping(
    native, native_runs, update_trace, monkeypatch
):
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from trl import SFTTrainer

    torch, processor, build_model = native
    launch, initial, validation, _ = native_runs
    windows, _ = update_trace

    with Image.open(validation[0].image_path) as image:
        inputs, _ = _generation_inputs(processor, messages_for_chart(), [image.convert("RGB")])

    def chart_logits(model):
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                return model(**inputs, use_cache=False).logits
        finally:
            model.train(was_training)

    before_save = None
    save_checkpoint = SFTTrainer._save_checkpoint

    def capture_before_save(trainer, model, trial):
        nonlocal before_save
        if Path(trainer.args.output_dir).name == "interrupted" and trainer.state.global_step == 2:
            before_save = chart_logits(model)
        return save_checkpoint(trainer, model, trial)

    monkeypatch.setattr(SFTTrainer, "_save_checkpoint", capture_before_save)

    class StopAfterSecondEpoch(Exception):
        pass

    # Interrupt after patience has already been spent once.
    publish = qwen_cuda_training._publish

    def stop_after_publish(run, pointers):
        publish(run, pointers)
        if run.name == "interrupted" and pointers["last"] == 4:
            raise StopAfterSecondEpoch

    monkeypatch.setattr(qwen_cuda_training, "_publish", stop_after_publish)
    stochastic = dict(epochs=5, dropout=0.25, scheduler="cosine", warmup_steps=1, patience=2)
    continuous = launch("continuous", 1, 3, **stochastic)
    with pytest.raises(StopAfterSecondEpoch):
        launch("interrupted", 1, 3, **stochastic)
    resume = qwen_cuda_training.checkpoint(continuous.parent / "interrupted", "last")
    assert resume[1]["stale"] == 1
    resumed = launch("resumed", 1, 3, resume, **stochastic)
    resumed_last, resumed_info = qwen_cuda_training.checkpoint(resumed, "last")
    continuous_last, continuous_info = qwen_cuda_training.checkpoint(continuous, "last")
    assert resumed_info["optimizer_step"] == continuous_info["optimizer_step"] == 6
    assert windows["interrupted"] + windows["resumed"] == windows["continuous"]

    def learning_rates(run):
        return [
            (row["optimizer_step"], row["learning_rate"])
            for line in (run / "training_metrics.jsonl").read_text().splitlines()
            if "learning_rate" in (row := json.loads(line))
        ]

    rates = learning_rates(continuous)
    assert learning_rates(resume[0].parent) + learning_rates(resumed) == rates
    assert len({rate for _, rate in rates}) > 1
    torch.testing.assert_close(
        load_file(resumed_last / "adapter_model.safetensors"),
        load_file(continuous_last / "adapter_model.safetensors"),
        rtol=0,
        atol=0,
    )
    for name in ("optimizer.pt", "scheduler.pt"):
        torch.testing.assert_close(
            torch.load(resumed_last / name, weights_only=True),
            torch.load(continuous_last / name, weights_only=True),
            rtol=0,
            atol=0,
        )
    assert qwen_cuda_training.checkpoint(resumed, "best")[1]["optimizer_step"] == 2

    best, _ = qwen_cuda_training.checkpoint(resumed, "best")
    assert not (best / "optimizer.pt").exists()
    torch.manual_seed(19)
    base = build_model()
    base.name_or_path = initial["model_id"]
    best_model, _ = attach_adapter(base, {**initial, **stochastic}, best, training=False)
    torch.testing.assert_close(
        get_peft_model_state_dict(best_model, save_embedding_layers=False),
        load_file(best / "adapter_model.safetensors"),
        rtol=0,
        atol=0,
    )
    assert before_save is not None
    torch.testing.assert_close(chart_logits(best_model), before_save, rtol=0, atol=0)
    (best_output,) = predict(
        best_model, processor, validation[:1], (), max_new_tokens=1, rasters=set()
    )
    assert best_output.chart_id == validation[0].chart_id
    assert not any(parameter.requires_grad for parameter in best_model.parameters())


def test_native_sft_validates_at_step_limit(native_runs, tmp_path, monkeypatch):
    launch, _, validation, _ = native_runs
    wide = tmp_path / "unusable.png"
    Image.new("RGB", (201, 1)).save(wide)
    validation[0] = replace(validation[0], image_path=wide, width=201, height=1)
    monkeypatch.setattr(qwen_cuda_training, "predict", predict)
    limited = launch("limited", 1, 3, step_limit=1, max_new_tokens=1)
    assert qwen_cuda_training.checkpoint(limited, "last")[1]["optimizer_step"] == 1
    first, second = [
        json.loads(line)
        for line in (limited / "validation-1" / "predictions.jsonl").read_text().splitlines()
    ]
    assert (first["chart_id"], first["status"], first["raw_output"]) == ("val-0", "invalid", None)
    assert second["chart_id"] == "val-1" and isinstance(second["raw_output"], str)
    epoch = json.loads((limited / "training_metrics.jsonl").read_text().splitlines()[-1])
    assert epoch["validation_loss"] is None
    assert "val-0" in epoch["validation_loss_unavailable"]


def test_trl_quantized_adapter_dtypes_before_and_after_peft_reload(
    native, native_runs, tmp_path, monkeypatch
):
    import trl
    from safetensors.torch import load_file, save_file
    from trl import SFTConfig

    from dotted_charts.models.run_data import _digest

    torch, _, build_model = native
    launch, initial, _, _ = native_runs
    # Exercise TRL's actual quantized-adapter dtype branch using BF16 CPU autocast.
    # The base remains unquantized in this test, so it requires no BitsAndBytes kernels.
    monkeypatch.setattr(trl, "SFTConfig", lambda **kwargs: SFTConfig(**{**kwargs, "bf16": True}))

    class InterruptedQuantizedRun(Exception):
        pass

    publish = qwen_cuda_training._publish

    def stop_after_publish(run, pointers):
        publish(run, pointers)
        if run.name == "interrupted-nf4":
            raise InterruptedQuantizedRun

    monkeypatch.setattr(qwen_cuda_training, "_publish", stop_after_publish)
    with pytest.raises(InterruptedQuantizedRun):
        launch("interrupted-nf4", 1, 3, simulated_nf4=True)
    resume = qwen_cuda_training.checkpoint(tmp_path / "interrupted-nf4", "last")
    quantized = launch("simulated-nf4", 1, 3, resume, simulated_nf4=True)
    assert qwen_cuda_training.checkpoint(quantized, "last")[1]["optimizer_step"] == 4
    saved, info = qwen_cuda_training.checkpoint(quantized, "best")
    stored = load_file(saved / "adapter_model.safetensors")
    assert {tensor.dtype for tensor in stored.values()} == {torch.bfloat16}
    assert info["contract"]["tensors"] == info["serialized_tensors"]
    assert {value["dtype"] for value in info["serialized_tensors"].values()} == {"torch.bfloat16"}
    epoch = json.loads((quantized / "validation-4" / "run.json").read_text())
    assert epoch["effective_config"]["adapter"]["tensors"] == info["serialized_tensors"]
    base = build_model()
    base.name_or_path = initial["model_id"]
    _, loaded = attach_adapter(base, initial, saved, training=False)
    assert {value["dtype"] for value in loaded.values()} == {"torch.float32"}

    # Recompute the file digest so that the dtype contract itself must detect the change.
    weights = saved / "adapter_model.safetensors"
    save_file({name: tensor.float() for name, tensor in stored.items()}, weights)
    info["sha256"][weights.name] = _digest(weights)
    (saved / "checkpoint.json").write_text(json.dumps(info))
    with pytest.raises(
        ValueError, match="serialized adapter tensor .*torch.float32.*torch.bfloat16"
    ):
        qwen_cuda_training.checkpoint(quantized, "best")
