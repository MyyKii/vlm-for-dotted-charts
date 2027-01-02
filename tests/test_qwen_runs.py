import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from test_dataset import _group, _png, _review, _write_reviews

from dotted_charts.data.dataset import Dataset, HFRevision, load_dataset, write_dataset
from dotted_charts.data.samples import DataReference, ReviewedSplit, Sample
from dotted_charts.evaluation import evaluate
from dotted_charts.models import qwen_runs
from dotted_charts.models.predictions import (
    ChartPrediction,
    RunMetadata,
    read_predictions,
    read_run_metadata,
    write_predictions,
    write_run_metadata,
)
from dotted_charts.models.qwen import BASE_PROMPT, parse_response
from dotted_charts.models.qwen_mlx_training import checkpoint
from dotted_charts.models.run_data import _digest, _local_data, write_epoch_report


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
def test_few_shot_inference_records_order_and_supports_evaluation_without_images(
    tmp_path, monkeypatch, capsys, backend
):
    dataset = tmp_path / "dataset"
    write_dataset(
        dataset,
        [
            _group("first", "orders", (_png("red"),)),
            _group("second", "billing", (_png("blue"),)),
            _group("query", "shipping", (_png("green"),)),
        ],
        splits={"orders": "train", "billing": "train", "shipping": "validation"},
    )
    _write_reviews(
        dataset / "reviews.jsonl",
        [_review(chart) for group in load_dataset(dataset).groups for chart in group.charts],
    )
    settings = tmp_path / "infer.json"
    settings.write_text(
        json.dumps(
            {
                "backend": backend,
                "model_id": "example/Qwen",
                "revision": "a" * 40,
                "mode": "few_shot",
                "few_shot_ids": ["second", "first"],
            }
        )
    )
    route = qwen_runs
    native_precision = {"language_embedding_dtype": "mlx.core.bfloat16"}
    if backend == "cuda":
        torch = pytest.importorskip("torch")
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Synthetic CUDA")
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
        route = qwen_runs.qwen_cuda
        native_precision = ["torch.bfloat16"]
    else:
        mlx = ModuleType("mlx")
        mlx.core = SimpleNamespace(device_info=lambda: {}, get_peak_memory=lambda: 0)
        monkeypatch.setitem(sys.modules, "mlx", mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", mlx.core)
    monkeypatch.setattr(qwen_runs, "version", lambda _: "test")
    monkeypatch.setattr(
        route,
        "load_model",
        lambda *_, **__: (
            SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5")),
            object(),
            native_precision,
        ),
    )

    def predict(_, __, samples, demonstrations, *, max_new_tokens, rasters, adapter_off=False):
        from dotted_charts.models.image_space import ImageTransform

        assert [example.chart_id for example in demonstrations] == ["second", "first"]
        assert [sample.chart_id for sample in samples] == ["query"]
        assert max_new_tokens == 1024
        assert not adapter_off
        size = (samples[0].width, samples[0].height)
        transform = ImageTransform(size, size, size)
        rasters.add(transform)
        return [parse_response("query", '{"patterns":[]}', transform)]

    monkeypatch.setattr(route, "predict", predict)
    common = [
        "--offline",
        "--protocol-ref",
        "dev",
        "--artifacts",
        str(tmp_path / "runs"),
        "--member",
        "Tester",
    ]
    infer_args = [
        "infer",
        "--config",
        str(settings),
        "--local-dataset",
        str(dataset),
        "--split",
        "validation",
        *common,
    ]
    qwen_runs.main(infer_args)
    infer_run = Path(capsys.readouterr().out.strip())
    published = read_run_metadata(infer_run / "run.json")
    assert published.effective_config["prompt"] == BASE_PROMPT
    assert published.effective_config["prompt_version"] == "dotted-charts-en-v3"
    temporal_gap = published.effective_config["prompt"].split("- temporal_gap:", 1)[1]
    temporal_gap = " ".join(temporal_gap.split("- batching:", 1)[0].split())
    assert "stands out relative to nearby event spacing" in temporal_gap
    assert "Ordinary spacing between events does not qualify" in temporal_gap
    assert "partly visible at a plot edge only if it is clearly recognizable" in temporal_gap
    assert "visible time span of the gap" in temporal_gap
    assert "clip it at the plot edge" in temporal_gap
    assert "full height of the plotted case area" in temporal_gap
    assert published.effective_config["config"]["few_shot_ids"] == ["second", "first"]
    assert published.effective_config["rasters"][0]["input_size"]
    assert published.effective_config["backend"] == backend
    assert published.effective_config["model"]["native_precision"] == native_precision
    assert json.loads((infer_run / "predictions.jsonl").read_text())["status"] == "valid"
    qwen_runs.main([*infer_args, "--comparison-run", str(infer_run)])
    matched = Path(capsys.readouterr().out.strip())
    assert (
        read_run_metadata(matched / "run.json").effective_config["comparison_run"] == infer_run.name
    )
    with monkeypatch.context() as failing:

        def exhaust_resources(*args, **kwargs):
            raise RuntimeError("Resource failure during inference: out of memory")

        failing.setattr(route, "predict", exhaust_resources)
        with pytest.raises(SystemExit) as stopped:
            qwen_runs.main(infer_args)
        assert stopped.value.code == 1
        assert "out of memory" in capsys.readouterr().err
    (failed,) = set((tmp_path / "runs").iterdir()) - {infer_run, matched}
    assert "out of memory" in read_run_metadata(failed / "run.json").effective_config["failure"]
    assert not (failed / "predictions.jsonl").exists()
    (dataset / "images/query.png").unlink()
    qwen_runs.main(["evaluate", "--inference-run", str(infer_run), *common])
    scored = Path(capsys.readouterr().out.strip())
    assert scored != infer_run
    assert (scored / "metrics.json").is_file()
    assert (
        read_run_metadata(scored / "evaluation_run.json").effective_config["parent_run"]
        == infer_run.name
    )
    validation = _local_data(published.effective_config["local_data"], ("validation",))[
        "validation"
    ]
    predictions = read_predictions(
        infer_run / "predictions.jsonl", expected_samples=validation.samples
    )
    result = evaluate(validation.samples, predictions, split="validation")
    training = replace(published, effective_config={**published.effective_config, "job": "train"})
    details = {"iteration": 3} if backend == "mlx" else {"optimizer_step": 3}
    write_epoch_report(infer_run, training, 3, validation.samples, predictions, result, **details)
    epoch = infer_run / "validation-3"
    qwen_runs.main(["evaluate", "--inference-run", str(epoch), *common])
    rescored = Path(capsys.readouterr().out.strip())
    for artifact in ("metrics.json", "matches.jsonl"):
        assert (epoch / artifact).read_bytes() == (rescored / artifact).read_bytes()


@pytest.mark.parametrize(
    "difference", ["dataset", "review", "sample_ids", "protocol", "predictions"]
)
def test_comparison_rejects_different_frozen_evaluation_inputs(tmp_path, monkeypatch, difference):
    settings = tmp_path / "infer.json"
    settings.write_text(json.dumps({"model_id": "example/Qwen", "revision": "a" * 40}))
    source = HFRevision("org/charts", "b" * 40)
    reference = DataReference(source, "c" * 40)
    sample = Sample("case-chart", None, 100, 100, "test", "process", ())
    reviewed = ReviewedSplit(Dataset((), {}, source), "test", (sample,), reference)
    monkeypatch.setattr(qwen_runs, "_data", lambda *_: ({"test": reviewed}, None))
    monkeypatch.setattr(qwen_runs, "_code_state", lambda **_: ("d" * 40, False))
    monkeypatch.setattr(qwen_runs, "_protocol", lambda *_, **__: "frozen")
    expected_ref = {
        "dataset": replace(reference, hf=replace(source, commit="0" * 40)),
        "review": replace(reference, review_commit="0" * 40),
    }.get(difference, reference)
    predictions = tmp_path / "predictions.jsonl"
    recorded = replace(sample, chart_id="different") if difference == "predictions" else sample
    write_predictions(
        predictions, [ChartPrediction(recorded.chart_id)], expected_samples=[recorded]
    )
    anchor = RunMetadata(
        "anchor",
        "example/DINO",
        "revision",
        "e" * 40,
        {
            "job": "infer",
            "samples": {"test": ["different" if difference == "sample_ids" else "case-chart"]},
            "predictions_sha256": _digest(predictions),
        },
        "test",
        "other" if difference == "protocol" else "frozen",
        {"test": expected_ref},
    )
    write_run_metadata(tmp_path / "run.json", anchor)
    with pytest.raises(
        ValueError,
        match="Prediction chart IDs" if difference == "predictions" else "Comparison requires",
    ):
        qwen_runs.model_run(
            SimpleNamespace(
                command="infer",
                config=settings,
                split="test",
                training_run=None,
                comparison_run=tmp_path,
            )
        )


def test_checkpoint_rejects_a_modified_native_adapter(tmp_path):
    artifact = tmp_path / "best-2"
    artifact.mkdir()
    (tmp_path / "checkpoints.json").write_text('{"best":2}')
    files = ("adapters.safetensors", "adapter_config.json")
    for name in files:
        (artifact / name).write_bytes(b"native")
    info = {"iteration": 2, "sha256": {name: _digest(artifact / name) for name in files}}
    (artifact / "checkpoint.json").write_text(json.dumps(info))
    assert checkpoint(tmp_path, "best") == (artifact, info)
    (artifact / files[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint files"):
        checkpoint(tmp_path, "best")
