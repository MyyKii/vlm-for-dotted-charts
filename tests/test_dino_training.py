from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw
from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel

from dotted_charts.data.patterns import PATTERN_KINDS
from dotted_charts.data.samples import Sample
from dotted_charts.models import dino_training
from dotted_charts.models.dino import DetectionConfig, DinoConfig, LossConfig
from dotted_charts.models.dino_training import (
    ExecutionConfig,
    Measurements,
    TrainingConfig,
    TrainingPlan,
    fit,
    head_from_checkpoint,
    infer,
    load_backbone,
    read_checkpoint,
)
from dotted_charts.models.predictions import ChartPrediction, Prediction
from dotted_charts.review.store import PatternAnnotation


@pytest.fixture
def experiment(tmp_path):
    base = tmp_path / "synthetic-backbone"
    DINOv3ViTModel(
        DINOv3ViTConfig(
            image_size=32,
            patch_size=8,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_register_tokens=2,
        )
    ).save_pretrained(base)
    DINOv3ViTImageProcessor().save_pretrained(base)
    annotation = PatternAnnotation("batching", "positive", (3, 2, 12, 9), "visible")
    train, validation = [], []
    for split, samples, counts in [("train", train, (1, 0, 3)), ("validation", validation, (1, 0))]:
        for index, count in enumerate(counts):
            path = tmp_path / f"{split}-{index}.png"
            image = Image.new("RGB", (24, 16), "white")
            ImageDraw.Draw(image).point((index + 2, index + 2), "blue")
            image.save(path)
            samples.append(Sample(path.stem, path, 24, 16, split, split, (annotation,) * count))
    plan = TrainingPlan(
        DinoConfig(str(base), None, input_size=(24, 16), hidden_channels=8),
        ExecutionConfig(device="cpu"),
        TrainingConfig(seed=5),
        LossConfig(),
        DetectionConfig(confidence=1.0),
    )
    return train, validation, plan


def run(experiment, path: Path, *, config=None, resume=None):
    path.mkdir()
    train, validation, plan = experiment
    if config is not None:
        plan = replace(plan, training=config)
    return fit(
        train,
        validation,
        plan,
        path,
        data_identity={"fixture": 1},
        measurements=Measurements(torch.device("cpu")),
        offline=True,
        resume=resume,
    )


def test_accumulation_matches_combined_batch_with_short_final_group(experiment, tmp_path):
    config = TrainingConfig(seed=5, batch_size=1, accumulation=2, scheduler="cosine")
    accumulated, combined = tmp_path / "accumulated", tmp_path / "combined"
    run(experiment, accumulated, config=config)
    run(experiment, combined, config=replace(config, batch_size=2, accumulation=1))
    first, second = (read_checkpoint(path / "last.pt") for path in (accumulated, combined))
    for name in first["head"]:
        torch.testing.assert_close(first["head"][name], second["head"][name], atol=2e-6, rtol=2e-5)
    updates = first["history"][0]["updates"]
    assert [update["charts"] for update in updates] == [2, 1]
    assert [update["learning_rate"] for update in updates] == pytest.approx([0.0001, 0.00005])
    assert sum(update["positives"] for update in updates) == 4
    assert all(update["gradient_norm"] > 0 for update in updates)
    assert first["step"] == first["scheduler"]["last_epoch"] == 2


def test_resume_and_best_checkpoint_reproduce_uninterrupted_run(experiment, tmp_path, monkeypatch):
    config = TrainingConfig(seed=5, epochs=3, batch_size=2, scheduler="cosine")
    complete, interrupted, resumed = (tmp_path / name for name in ("full", "partial", "resumed"))
    run(experiment, complete, config=config)
    original_evaluate = dino_training.evaluate
    validation_calls = 0

    def interrupt_on_second_validation(*args, **kwargs):
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 2:
            raise InterruptedError("synthetic interrupt")
        return original_evaluate(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(dino_training, "evaluate", interrupt_on_second_validation)
        with pytest.raises(InterruptedError):
            run(experiment, interrupted, config=config)
    first_epoch = read_checkpoint(interrupted / "last.pt")
    assert first_epoch["epoch"] == 1
    run(experiment, resumed, config=config, resume=interrupted / "last.pt")
    first, second = (read_checkpoint(path / "last.pt") for path in (complete, resumed))
    assert first["step"] == second["step"] == 6
    assert first["best"] == second["best"] == {"epoch": 1, "step": 2, "score": 0.0}
    assert [row["updates"] for row in first["history"]] == [
        row["updates"] for row in second["history"]
    ]
    for name in first["head"]:
        torch.testing.assert_close(first["head"][name], second["head"][name], rtol=0, atol=0)

    best = read_checkpoint(resumed / "best.pt")
    assert best.keys() == {"contract", "head", "run_id"}
    assert best["run_id"] == resumed.name
    for name in best["head"]:
        torch.testing.assert_close(best["head"][name], first_epoch["head"][name])
    _, validation, plan = experiment
    backbone = load_backbone(plan.model, offline=True)
    head = head_from_checkpoint(best, plan.model, backbone, torch.device("cpu"))
    records = infer(
        validation,
        backbone,
        head,
        plan.model,
        plan.execution,
        plan.detection,
        Measurements(torch.device("cpu")),
        batch_size=2,
    )
    assert [record.chart_id for record in records] == [sample.chart_id for sample in validation]
    assert all(record.status == "valid" for record in records)


@pytest.mark.parametrize(
    ("config", "stop", "epochs", "updates"),
    [
        (TrainingConfig(epochs=5, patience=1, batch_size=2), "early_stopping", 2, 4),
        (TrainingConfig(epochs=5, max_steps=1, batch_size=2), "max_steps", 1, 1),
    ],
)
def test_training_stops_and_validates_final_epoch(
    experiment, tmp_path, config, stop, epochs, updates
):
    result = run(experiment, tmp_path / "run", config=config)
    state = read_checkpoint(tmp_path / "run" / "last.pt")
    assert result["stopped"] == stop
    assert result["epochs"] == epochs == len(state["history"])
    assert result["optimizer_steps"] == updates
    assert state["history"][-1]["complete_epoch"] is (stop == "early_stopping")


def test_systemic_preprocessing_error_aborts_validation(experiment, tmp_path):
    train, validation, plan = experiment
    validation[0] = replace(validation[0], width=1)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="PNG dimensions"):
        run((train, validation, plan), output)
    assert not (output / "best.pt").exists()


def test_inference_predicts_workload_on_valid_chart_and_handles_errors(experiment, monkeypatch):
    _, validation, plan = experiment
    backbone = load_backbone(plan.model, offline=True)
    head = dino_training.build_head(backbone.channels, plan.model.hidden_channels)
    # Each patch votes for the same clipped full-chart box of the workload class.
    with torch.no_grad():
        head[-1].weight.zero_()
        bias = head[-1].bias.view(len(PATTERN_KINDS), 5)
        bias.zero_()
        bias[:, 0] = -20
        bias[PATTERN_KINDS.index("workload_change")] = torch.tensor([20, 0, 0, 4, 4])

    def predictions():
        return infer(
            validation,
            backbone,
            head,
            plan.model,
            plan.execution,
            DetectionConfig(confidence=0.5),
            Measurements(torch.device("cpu")),
            batch_size=2,
        )

    validation[0].image_path.write_bytes(b"corrupt PNG")
    invalid, valid = predictions()
    assert invalid.status == "invalid" and "Cannot decode chart" in invalid.errors[0]
    assert valid.status == "valid"
    (prediction,) = valid.predictions
    assert prediction.pattern_type == "workload_change"
    assert prediction.bbox == (0, 0, 24, 16)

    def broken_processor(*args, **kwargs):
        raise OSError("Systemic processor failure")

    monkeypatch.setattr(dino_training, "prepare_image", broken_processor)
    with pytest.raises(OSError, match="Systemic processor failure"):
        predictions()


def test_undefined_validation_never_publishes_best(experiment, tmp_path):
    train, validation, plan = experiment
    validation = [replace(sample, annotations=()) for sample in validation]
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="undefined"):
        run((train, validation, plan), output, config=TrainingConfig(epochs=2, seed=5))
    state = read_checkpoint(output / "last.pt")
    assert [row["validation_macro_f1"] for row in state["history"]] == [None, None]
    assert not (output / "best.pt").exists()


def test_last_epoch_can_be_finalized_after_interrupted_publication(
    experiment, tmp_path, monkeypatch
):
    original_save = dino_training._atomic_checkpoint

    def interrupt_best_checkpoint(path, payload):
        if path.name == "best.pt":
            raise OSError("Interrupted before Best publication")
        original_save(path, payload)

    interrupted, resumed = tmp_path / "interrupted", tmp_path / "resumed"
    with monkeypatch.context() as patch:
        patch.setattr(dino_training, "_atomic_checkpoint", interrupt_best_checkpoint)
        with pytest.raises(OSError, match="Best publication"):
            run(experiment, interrupted)
    last = read_checkpoint(interrupted / "last.pt")
    result = run(experiment, resumed, resume=interrupted / "last.pt")
    assert result["optimizer_steps"] == last["step"]
    assert (resumed / "training_metrics.json").read_bytes() == (
        interrupted / "training_metrics.json"
    ).read_bytes()
    assert (resumed / "last.pt").is_file()
    assert read_checkpoint(resumed / "best.pt")["run_id"] == resumed.name


@pytest.fixture
def with_overflows(experiment, monkeypatch):
    monkeypatch.setattr(ExecutionConfig, "autocast", ExecutionConfig(device="cpu").autocast)
    native_scaler = torch.amp.GradScaler
    monkeypatch.setattr(torch.amp, "GradScaler", lambda _, **kw: native_scaler("cpu", **kw))
    original_loss = dino_training.loss_sums

    def simulate(*batches):
        calls = 0

        def loss_with_overflow(*args):
            nonlocal calls
            classification, regression, count = original_loss(*args)
            calls += 1
            if calls in batches:
                classification.register_hook(lambda grad: torch.full_like(grad, float("inf")))
            return classification, regression, count

        monkeypatch.setattr(dino_training, "loss_sums", loss_with_overflow)
        train, validation, plan = experiment
        return (
            train,
            validation,
            replace(plan, execution=ExecutionConfig(device="cpu", precision="fp16")),
        )

    return simulate


def test_scaling_overflow_skips_optimizer_and_scheduler(with_overflows, tmp_path):
    output = tmp_path / "scaled"
    config = TrainingConfig(seed=5, batch_size=1, scheduler="cosine")
    result = run(with_overflows(1), output, config=config)
    state = read_checkpoint(output / "last.pt")
    assert result["optimizer_steps"] == state["scheduler"]["last_epoch"] == 2
    assert state["history"][0]["skipped_updates"] == 1
    assert state["history"][0]["updates"][0]["learning_rate"] == config.learning_rate
    assert state["scaler"]["scale"] == 32768


def test_first_updated_epoch_wins_when_skipped_epoch_has_same_f1(with_overflows, tmp_path):
    output = tmp_path / "run"
    result = run(with_overflows(1), output, config=TrainingConfig(epochs=2, batch_size=3))
    history = read_checkpoint(output / "last.pt")["history"]
    assert [row["validation_macro_f1"] for row in history] == [0.0, 0.0]
    assert result["best"] == {"epoch": 2, "step": 1, "score": 0.0}
    assert [row["skipped_epoch"] for row in history] == [True, False]


def test_skipped_epoch_cannot_replace_best_with_higher_f1(with_overflows, tmp_path, monkeypatch):
    evaluate = dino_training.evaluate
    calls = 0

    def score_with_perfect_predictions_in_second_epoch(samples, predictions, *, split):
        nonlocal calls
        calls += 1
        if calls == 2:
            predictions = [
                ChartPrediction(
                    sample.chart_id,
                    tuple(Prediction(a.kind, a.bbox) for a in sample.positive_annotations),
                )
                for sample in samples
            ]
        return evaluate(samples, predictions, split=split)

    monkeypatch.setattr(dino_training, "evaluate", score_with_perfect_predictions_in_second_epoch)
    output = tmp_path / "run"
    result = run(with_overflows(2), output, config=TrainingConfig(epochs=2, batch_size=3))
    history = read_checkpoint(output / "last.pt")["history"]
    assert [row["validation_macro_f1"] for row in history] == [0.0, 1.0]
    assert result["best"] == {"epoch": 1, "step": 1, "score": 0.0}


def test_skipped_epoch_does_not_spend_or_reset_patience(with_overflows, tmp_path):
    output = tmp_path / "run"
    config = TrainingConfig(epochs=5, batch_size=3, patience=2)
    result = run(with_overflows(3), output, config=config)
    state = read_checkpoint(output / "last.pt")
    assert result["stopped"] == "early_stopping"
    assert result["epochs"] == 4
    assert result["optimizer_steps"] == 3
    assert [row["skipped_epoch"] for row in state["history"]] == [False, False, True, False]
    assert state["best"] == {"epoch": 1, "step": 1, "score": 0.0}


def test_no_optimizer_update_leaves_no_best_checkpoint(with_overflows, tmp_path):
    output = tmp_path / "run"
    config = TrainingConfig(epochs=3, batch_size=3, patience=1)
    with pytest.raises(FloatingPointError, match="No optimizer update"):
        run(with_overflows(1, 2, 3), output, config=config)
    state = read_checkpoint(output / "last.pt")
    assert state["best"] is None
    assert state["stale"] == state["step"] == 0
    assert [row["validation_macro_f1"] for row in state["history"]] == [0.0, 0.0, 0.0]
    assert not (output / "best.pt").exists()
