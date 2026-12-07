import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image

from rendering.review import prepare_review, save_review
from scripts.run_chart_experiment import main
from training.dataset import TARGET_POLICY_VERSION, load_dataset
from training.qwen import QwenConfig, build_target_json
from training.qwen_lora import prepare_training_inputs
from training.runs import RunConfig, evaluate_run, predict, train
from training.tracking import log_run


def test_pilot_configs_share_the_training_manifest():
    configs = Path(__file__).resolve().parents[2] / "configs" / "experiments"
    dino = RunConfig.read(configs / "dino-bpic2012-temporal-gap-batching-v1-smoke.json")
    qwen = RunConfig.read(configs / "qwen-bpic2012-temporal-gap-batching-v1-zero-shot-smoke.json")

    assert (dino.model, qwen.model) == ("dinov3", "qwen")
    assert (dino.root, dino.dataset) == (qwen.root, qwen.dataset)
    assert dino.split == qwen.split == "train"
    assert qwen.checkpoint is None


def test_offline_smoke_through_regular_commands(
    chart,
    dataset_file,
    visible_instances,
    tiny_dino,
    tiny_qwen_processor,
    tmp_path,
    monkeypatch,
    capsys,
):
    from training.dinov3 import DinoDetector

    choices = (visible_instances, visible_instances[:1], visible_instances[1:], [])
    draft_rows = [chart(i, status="pending") | {"proposals": []} for i in range(1, 17)]
    draft_rows.extend(
        chart(i, group="compare", status="pending") | {"proposals": []} for i in range(17, 22)
    )
    draft_rows[0]["proposals"] = [
        {"proposal_id": "gap-proposal", "label": "temporal_gap", "bbox_xyxy": [1, 1, 2, 2]}
    ]
    draft = json.loads(
        dataset_file(draft_rows, {"demo": "train", "compare": "selection"}).read_bytes()
    )
    manifest = tmp_path / "reviewed" / "dataset.json"
    _, first_review = prepare_review(draft, "chart_1", root=tmp_path)
    first_review[0].update(choices[1][0])
    gap, batch = visible_instances
    ambiguous = batch | {"visibility": "ambiguous"}
    legacy = {
        1: [*first_review, ambiguous],
        2: [gap | {"visibility": "partial", "bbox_xyxy": None}, ambiguous | {"bbox_xyxy": None}],
        19: [ambiguous],
    }
    hard_negative = batch | {"visibility": "hard_negative"}
    reviews = {
        3: [hard_negative],
        5: [gap, hard_negative],
        17: [
            gap | {"visibility": "partial"},
            hard_negative,
        ],
        18: [],
        20: visible_instances,
        21: [gap],
    }
    for i, row in enumerate(draft_rows, 1):
        if i in legacy:
            continue
        save_review(
            manifest,
            draft,
            row["sample_id"],
            reviews.get(i, choices[i % 4]),
            root=tmp_path,
            whole_chart_reviewed=True,
        )
    saved = json.loads(manifest.read_bytes())
    for i, instances in legacy.items():
        saved["samples"][i - 1].update(review_status="verified", instances=instances)
    manifest.write_text(json.dumps(saved))
    dataset = load_dataset(manifest, root=tmp_path)
    samples = dataset.select("train", allow_unresolved=True)
    partial, negative, positive, _ = dataset.select("selection")
    answer = build_target_json(partial)
    assert json.loads(answer) == {
        "patterns": [{"label": "temporal_gap", "bbox_2d": [172, 125, 250, 844]}]
    }
    assert build_target_json(negative) == '{"patterns":[]}'
    assert build_target_json(samples[2]) == '{"patterns":[]}'
    with pytest.raises(ValueError, match="ineligible"):
        build_target_json(samples[0])
    with partial.load_image() as image:
        inputs, _ = prepare_training_inputs(
            tiny_qwen_processor, image, partial, QwenConfig(max_pixels=2048)
        )
    tokenizer = tiny_qwen_processor.tokenizer
    expected_ids = tokenizer(answer, add_special_tokens=False).input_ids
    assert inputs["labels"][0, 1:].tolist() == [*expected_ids, tokenizer.eos_token_id]
    both_patterns = build_target_json(positive)
    fixture_answers = iter([both_patterns, answer, both_patterns, "invalid reply"])

    class FixtureGenerator:
        def to(self, device):
            assert device.type == "cpu"
            return self

        def eval(self):
            return self

        def generate(self, input_ids, **kwargs):
            assert "pixel_values" in kwargs and kwargs["do_sample"] is False
            return torch.cat((input_ids, input_ids.new_zeros((1, 1))), dim=1)

    def decode(continuation, **kwargs):
        assert continuation.shape == (1, 1)
        return [next(fixture_answers)]

    monkeypatch.setattr(tiny_qwen_processor, "batch_decode", decode)
    monkeypatch.setattr(
        "training.qwen.load_qwen_assets",
        lambda *args, **kwargs: (FixtureGenerator(), tiny_qwen_processor, "a" * 40),
    )

    config = tmp_path / "run_config.json"
    shared = {
        "dataset": str(manifest),
        "root": str(tmp_path),
    }

    def run(action, output, options, *extra):
        config.write_text(json.dumps(shared | options))
        assert main([action, "--config", str(config), "--output", str(output), *extra]) == 0

    trained = tmp_path / "trained"
    dino_options = {
        "model": "dinov3",
        "model_options": {
            "model_id": str(tiny_dino),
            "width_px": 64,
            "height_px": 32,
            "backbone_dtype": "bfloat16",
        },
    }
    config.write_text(json.dumps(shared | dino_options))
    assert main(["validate", "--config", str(config)]) == 0
    validation = capsys.readouterr().out
    assert [line.split() for line in validation.splitlines()[2:]] == [
        ["train", "-", "16", "16", "14"],
        ["selection", "-", "5", "5", "4"],
    ]
    extract_features = DinoDetector.extract_features
    loss_from_features = DinoDetector.loss_from_features
    encoder_batches = []
    train_targets = []
    train_unresolved = []
    train_negatives = []

    def observe_encoder(model, pixels):
        encoder_batches.append(len(pixels))
        return extract_features(model, pixels)

    def observe_targets(model, features, transforms, targets, unresolved, *, hard_negatives):
        train_targets.extend(targets)
        train_unresolved.extend(unresolved)
        train_negatives.extend(hard_negatives)
        return loss_from_features(
            model, features, transforms, targets, unresolved, hard_negatives=hard_negatives
        )

    with monkeypatch.context() as observe:
        observe.setattr(DinoDetector, "extract_features", observe_encoder)
        observe.setattr(DinoDetector, "loss_from_features", observe_targets)
        run(
            "train",
            trained,
            dino_options | {"steps": 4, "microbatch_size": 2, "gradient_accumulation_steps": 2},
        )
    assert encoder_batches == [2] * 8
    assert Counter(train_targets) == Counter(sample.targets for sample in samples)
    assert Counter(train_unresolved) == Counter(sample.unresolved_instances for sample in samples)
    assert Counter(train_negatives) == Counter(sample.hard_negatives for sample in samples)
    assert samples[0].targets[0].bbox_xyxy == (22, 8, 32, 54)
    trained_record = json.loads((trained / "run.json").read_text())
    assert trained_record["sample_ids"] == [sample.sample_id for sample in samples]
    assert trained_record["target_policy_version"] == TARGET_POLICY_VERSION
    assert trained_record["cohort"]["verified_negatives"] == 4
    assert trained_record["cohort"]["hard_negatives_by_class"] == {"temporal_gap": 0, "batching": 2}
    assert len(trained_record["losses"]) == 4 and len(trained_record["transforms"]) == 16
    assert trained_record["microbatch_size"] == 2
    assert trained_record["effective_batch_size"] == 4
    assert trained_record["charts_per_second"] * trained_record[
        "training_seconds"
    ] == pytest.approx(16)
    assert trained_record["effective_model"]["backbone_dtype"] == "bfloat16"
    assert trained_record["hardware"]["device"] == "cpu"
    masked_only = tmp_path / "masked"
    run("train", masked_only, dino_options | {"steps": 1, "sample_ids": ["chart_2"]})
    masked_record = json.loads((masked_only / "run.json").read_text())
    assert masked_record["losses"] == [0]
    assert masked_record["cohort"]["verified_negatives"] == 0
    dino_options["model_options"] = dino_options["model_options"] | {"backbone_dtype": "float32"}
    checkpoint = {"checkpoint": str(trained / "head.pt")}
    qwen_options = {"model": "qwen", "model_options": {"max_pixels": 2048}}
    for kind, options in (("dinov3", dino_options | checkpoint), ("qwen", qwen_options)):
        options = options | {"split": "selection"}
        predicted = tmp_path / kind
        run("predict", predicted, options)
        artifact = predicted / "predictions.json"
        result = json.loads(artifact.read_text())
        assert result["sample_ids"] == ["chart_17", "chart_18", "chart_20", "chart_21"]
        assert len(result["samples"]) == 4
        assert result["target_policy_version"] == TARGET_POLICY_VERSION
        if kind == "qwen":
            assert result["effective_model"]["revision"] == "a" * 40
            invalid = result["samples"][-1]
            assert invalid["status"] == "invalid" and invalid["predictions"] == []
            assert invalid["raw_output"] == "invalid reply"
            assert invalid["transform"] == result["samples"][0]["transform"]
        else:
            assert result["effective_model"]["backbone_dtype"] == "float32"
            assert result["hardware"]["device"] == "cpu"
        run("evaluate", tmp_path / f"{kind}-metrics", options, "--predictions", str(artifact))
        scored = json.loads((tmp_path / f"{kind}-metrics" / "run.json").read_text())
        assert scored["cohort"]["verified_negatives"] == 1

    metrics = json.loads((tmp_path / "qwen-metrics" / "metrics.json").read_text())
    assert metrics["confirmed_negative_charts"] == metrics["negative_charts_with_fp"] == 1
    assert metrics["invalid_outputs"][0]["sample_id"] == "chart_21"
    assert metrics["samples"][0]["matches"][0]["instance_id"] == "gap"
    assert metrics["instance_level"]["batching"]["f1"] == pytest.approx(2 / 3)
    assert metrics["instance_level_iou_75"]["batching"]["f1"] == pytest.approx(2 / 3)
    assert metrics["hard_negative_by_class"]["batching"]["false_positives"] == 1
    with Image.open(tmp_path / "qwen-metrics" / "errors" / "chart_21.png") as overlay:
        assert overlay.size == partial.size


def test_experiment_cli_actions(capsys):
    with pytest.raises(SystemExit) as result:
        main(["--help"])
    assert result.value.code == 0
    assert "{validate,train,predict,evaluate}" in capsys.readouterr().out


def test_occupied_run_output_fails_before_loading_inputs(tmp_path, monkeypatch):
    config = RunConfig("missing.json", steps=1)
    monkeypatch.setattr(RunConfig, "load", lambda _: pytest.fail("Loaded the dataset"))
    with pytest.raises(FileExistsError, match="Run output already exists"):
        train(config, tmp_path)
    with pytest.raises(FileExistsError, match="Run output already exists"):
        predict(config, tmp_path)
    with pytest.raises(FileExistsError, match="Run output already exists"):
        evaluate_run(config, tmp_path / "nonexistent.json", tmp_path)


def test_error_overlays_use_validated_predictions_and_stop_at_limit(
    chart, dataset_file, visible_instances, tmp_path, monkeypatch
):
    from evaluation import metrics

    truth = visible_instances[0]
    samples = [chart(i, instances=[truth]) for i in range(1, 5)]
    manifest = dataset_file(samples)
    dataset = load_dataset(manifest, root=tmp_path)
    miss = {"label": truth["label"], "bbox_xyxy": [84, 30, 104, 55]}
    rows = [
        {"sample_id": sample["sample_id"], "status": "ok", "predictions": boxes}
        for sample, boxes in zip(samples, ([truth], [miss], [], [miss, {}]), strict=True)
    ]
    ordered_metrics = metrics.evaluate(dataset.select("train"), rows)
    artifact = tmp_path / "predictions.json"
    artifact.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_version": dataset.dataset_version,
                "annotation_policy_version": dataset.annotation_policy_version,
                "target_policy_version": TARGET_POLICY_VERSION,
                "dataset_sha256": dataset.manifest_sha256,
                "split": "train",
                "sample_ids": [sample["sample_id"] for sample in samples],
                "config": {
                    "model": "qwen",
                    "model_options": {},
                    "checkpoint": None,
                    "device": "cpu",
                    "seed": 11,
                },
                "effective_model": {},
                "samples": rows[2:] + rows[:2],
            }
        )
    )
    validate = metrics.predictions_for_sample
    validated = []

    def count_validations(row, sample):
        validated.append(sample.sample_id)
        return validate(row, sample)

    monkeypatch.setattr(metrics, "predictions_for_sample", count_validations)
    for limit in (0, 1, 3):
        output = tmp_path / f"overlays-{limit}"
        config = RunConfig(str(manifest), root=str(tmp_path), overlay_limit=limit)
        validated.clear()
        scored = evaluate_run(config, artifact, output)
        assert scored == ordered_metrics
        assert validated == [sample["sample_id"] for sample in samples]
        assert scored["invalid_outputs"][0]["sample_id"] == "chart_4"
        assert scored["instance_level"]["temporal_gap"]["tp"] == 1
        assert json.loads((output / "run.json").read_text())["overlays"] == [
            f"errors/chart_{index}.png" for index in range(2, 2 + limit)
        ]
        if limit:
            with Image.open(output / "errors/chart_2.png") as overlay:
                assert overlay.getpixel((84, 30)) == (204, 34, 68)
        else:
            assert not (output / "errors").exists()
    for index in (3, 4):
        with (
            Image.open(output / f"errors/chart_{index}.png") as overlay,
            dataset.samples[index - 1].load_image() as original,
        ):
            assert overlay.getpixel(tuple(truth["bbox_xyxy"][:2])) == (0, 117, 74)
            assert overlay.getpixel((84, 30)) == original.getpixel((84, 30))


def test_selection_comparison_records_each_run_in_local_mlflow(
    chart, dataset_file, visible_instances, tiny_dino, tmp_path, monkeypatch
):
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    monkeypatch.setenv("MLFLOW_ENABLE_TELEMETRY", "false")
    manifest = dataset_file(
        [
            chart(1, group="compare", instances=visible_instances),
            chart(2, group="heldout"),
            chart(3, group="learn", instances=visible_instances),
        ],
        {"compare": "selection", "heldout": "test", "learn": "train"},
    )
    dataset = load_dataset(manifest, root=tmp_path)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = MlflowClient(tracking_uri=uri)
    experiment = client.create_experiment(
        "fixture-compare", artifact_location=(tmp_path / "mlartifacts").as_uri()
    )
    log_batch = MlflowClient.log_batch
    batches = []

    def capture_batch(self, run_id, **kwargs):
        batches.append((run_id, kwargs["synchronous"]))
        return log_batch(self, run_id, **kwargs)

    monkeypatch.setattr(MlflowClient, "log_batch", capture_batch)
    run_ids = []
    for model in ("dinov3", "qwen"):
        artifact = tmp_path / f"{model}-predictions.json"
        provenance = {
            "model": model,
            "model_options": {"model_id": f"fixture/{model}"},
            "checkpoint": f"weights/{model}",
            "device": "cuda:1",
            "seed": 17,
        }
        artifact.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "dataset_version": dataset.dataset_version,
                    "annotation_policy_version": dataset.annotation_policy_version,
                    "target_policy_version": TARGET_POLICY_VERSION,
                    "dataset_sha256": dataset.manifest_sha256,
                    "split": "selection",
                    "sample_ids": ["chart_1"],
                    "config": provenance,
                    "effective_model": provenance["model_options"],
                    "hardware": {
                        "device": provenance["device"],
                        "peak_vram_bytes": 2048 if model == "qwen" else None,
                    },
                    "samples": [
                        {"sample_id": "chart_1", "status": "ok", "predictions": visible_instances}
                    ],
                }
            )
        )
        config = RunConfig(
            str(manifest),
            root=str(tmp_path),
            split="selection",
            overlay_limit=0,
            tracking_uri=uri,
            experiment_name="fixture-compare",
        )
        output = tmp_path / model
        metrics = evaluate_run(config, artifact, output)
        assert metrics["charts"] == metrics["source_groups"] == 1
        run = json.loads((output / "run.json").read_text())
        assert run["cohort"]["source_groups"] == ["compare"]
        assert run["cohort"]["instances_by_class"] == {"temporal_gap": 1, "batching": 1}
        assert {field: run["config"][field] for field in provenance} == provenance
        assert run["config"]["overlay_limit"] == 0 and run["output"] == str(output)
        assert "tracking_uri" not in run["config"]
        saved = client.get_run(run["mlflow_run_id"])
        run_ids.append(saved.info.run_id)
        assert saved.info.status == "FINISHED"
        assert saved.data.tags["action"] == "evaluate" and saved.data.tags["model_family"] == model
        assert saved.data.params["seed"] == str(provenance["seed"])
        assert saved.data.params["target_policy_version"] == TARGET_POLICY_VERSION
        assert saved.data.params["device"] == provenance["device"]
        assert saved.data.params["checkpoint"] == provenance["checkpoint"]
        assert saved.data.params["model_id"] == provenance["model_options"]["model_id"]
        assert {"learning_rate", "steps"}.isdisjoint(saved.data.params)
        assert saved.data.metrics.get("peak_vram_bytes") == run["hardware"]["peak_vram_bytes"]
        assert saved.data.metrics["instance_level.temporal_gap.f1"] == 1
        assert saved.data.metrics["instance_level_iou_75.temporal_gap.f1"] == 1
        assert [artifact.path for artifact in client.list_artifacts(saved.info.run_id)] == [
            "run.json"
        ]
        tracked = Path(client.download_artifacts(saved.info.run_id, "run.json"))
        assert json.loads(tracked.read_text()) == run
    training = replace(
        config,
        split="train",
        steps=1,
        learning_rate=0.002,
        gradient_accumulation_steps=2,
        model_options={"model_id": str(tiny_dino), "width_px": 64, "height_px": 32},
    )
    trained = train(training, tmp_path / "trained")
    saved = client.get_run(trained["mlflow_run_id"])
    run_ids.append(saved.info.run_id)
    train_record = json.loads((tmp_path / "trained" / "run.json").read_text())
    assert saved.data.params["steps"] == "1" and saved.data.params["learning_rate"] == "0.002"
    assert saved.data.params["gradient_accumulation_steps"] == "2"
    assert train_record["effective_batch_size"] == 2
    for field in ("microbatch_size", "world_size", "effective_batch_size"):
        assert saved.data.params[field] == str(train_record[field])
    for field in ("seconds", "charts_per_second"):
        assert saved.data.metrics[field] == train_record[field]
    assert saved.data.metrics["train_loss_last"] == trained["losses"][-1]
    predicted = predict(
        replace(training, checkpoint=str(tmp_path / "trained/head.pt")), tmp_path / "predicted"
    )
    saved = client.get_run(predicted["mlflow_run_id"])
    run_ids.append(saved.info.run_id)
    assert {"learning_rate", "steps"}.isdisjoint(saved.data.params)
    assert saved.data.metrics["seconds"] == predicted["seconds"]
    assert len(client.search_runs([experiment])) == 4
    assert batches == [(run_id, True) for run_id in run_ids]

    def fail_batch(*args, **kwargs):
        raise MlflowException("fixture batch failure")

    monkeypatch.setattr(MlflowClient, "log_batch", fail_batch)
    output = tmp_path / "tracking-failed"
    with pytest.warns(RuntimeWarning, match="MLflow tracking failed"):
        evaluate_run(config, artifact, output)
    failed = json.loads((output / "run.json").read_text())
    assert failed["tracking_error"] and (output / "metrics.json").is_file()
    assert client.get_run(failed["mlflow_run_id"]).info.status == "FAILED"


def test_tracking_failure_is_recorded_without_raising(monkeypatch):
    from mlflow.exceptions import MlflowException

    def unavailable(**kwargs):
        raise MlflowException("offline fixture")

    monkeypatch.setattr("mlflow.MlflowClient", unavailable)
    with pytest.warns(RuntimeWarning, match="MLflow tracking failed"):
        result = log_run("fixture", "compare", {}, {})
    assert result["mlflow_run_id"] is None and "tracking_error" in result
