import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from test_dataset import _group, _png, _review, _write_reviews
from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel

from dotted_charts.data.dataset import load_dataset, write_dataset
from dotted_charts.models import dino_runs
from dotted_charts.models.dino_runs import main
from dotted_charts.models.dino_training import read_checkpoint
from dotted_charts.models.predictions import read_run_metadata, write_run_metadata
from dotted_charts.review.store import PatternAnnotation


@pytest.fixture
def local_run(tmp_path, capsys):
    dataset = tmp_path / "dataset"
    records = [
        ("training", "orders", "train", "red"),
        ("validating", "billing", "validation", "green"),
        ("testing", "shipping", "test", "blue"),
    ]
    write_dataset(
        dataset,
        [_group(name, source, (_png(color),)) for name, source, _, color in records],
        splits={source: split for _, source, split, _ in records},
    )
    annotation = PatternAnnotation("batching", "positive", (2, 1, 10, 7), "visible")
    _write_reviews(
        dataset / "reviews.jsonl",
        [
            _review(chart, annotations=(annotation,))
            for group in load_dataset(dataset).groups
            for chart in group.charts
        ],
    )
    model_dir = tmp_path / "model"
    DINOv3ViTModel(
        DINOv3ViTConfig(
            image_size=32,
            patch_size=8,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
        )
    ).save_pretrained(model_dir)
    DINOv3ViTImageProcessor().save_pretrained(model_dir)
    training = tmp_path / "train.json"
    training.write_text(
        json.dumps(
            {
                "model": {
                    "model_id": "model",
                    "revision": None,
                    "input_size": [24, 16],
                    "hidden_channels": 8,
                },
                "execution": {"device": "cpu"},
                "detection": {"confidence": 0.42, "nms_iou": 0.37},
            }
        )
    )
    inference = tmp_path / "infer.json"
    inference.write_text(json.dumps({"execution": {"device": "cpu"}}))
    common = [
        "--offline",
        "--artifacts",
        str(tmp_path / "runs"),
        "--protocol-ref",
        "smoke",
        "--member",
        "Tester",
    ]
    local = ["--local-dataset", str(dataset)]
    train_args = ["train", "--config", str(training), *local, *common]
    main(train_args)
    train_run = Path(capsys.readouterr().out.strip())
    infer_args = ["infer", "--config", str(inference), "--training-run", str(train_run)]
    return train_run, dataset, train_args, infer_args + local + common, common, inference


def test_local_cli_trains_infers_and_evaluates_without_images(local_run, capsys):
    train_run, dataset, _, infer_args, common, _ = local_run
    train_metadata = read_run_metadata(train_run / "run.json")
    assert train_metadata.effective_config["samples"] == {
        "train": ["training"],
        "validation": ["validating"],
    }
    assert train_metadata.effective_config["rasters"][0]["input_size"] == [24, 16]
    assert (train_run / "last.pt").is_file()
    (dataset / "images/training.png").unlink()
    main([*infer_args, "--split", "test"])
    infer_run = Path(capsys.readouterr().out.strip())
    metadata = read_run_metadata(infer_run / "run.json")
    assert metadata.effective_config["parent_run"] == train_run.name
    assert metadata.effective_config["config"]["detection"] == {"confidence": 0.42, "nms_iou": 0.37}
    prediction = json.loads((infer_run / "predictions.jsonl").read_text())
    assert prediction["chart_id"] == "testing"
    assert prediction["status"] == "valid"
    (dataset / "images/testing.png").unlink()
    main(["evaluate", "--inference-run", str(infer_run), *common])
    evaluation_run = Path(capsys.readouterr().out.strip())
    assert len({train_run, infer_run, evaluation_run}) == 3
    assert (evaluation_run / "run.json").resolve() == infer_run / "run.json"
    matches = (evaluation_run / "matches.jsonl").read_bytes()
    metrics = json.loads((evaluation_run / "metrics.json").read_text())
    assert metrics["run_id"] == infer_run.name
    assert metrics["matches_sha256"] == sha256(matches).hexdigest()
    assert (
        read_run_metadata(evaluation_run / "evaluation_run.json").effective_config["parent_run"]
        == infer_run.name
    )


def test_inference_uses_best_export_without_training_state(local_run, tmp_path, capsys):
    train_run, _, _, infer_args, _, _ = local_run
    exported = tmp_path / "best-export"
    exported.mkdir()
    for name in ("run.json", "best.pt"):
        (exported / name).write_bytes((train_run / name).read_bytes())

    main([*infer_args, "--training-run", str(exported), "--split", "test"])

    infer_run = Path(capsys.readouterr().out.strip())
    assert (
        read_run_metadata(infer_run / "run.json").effective_config["parent_run"] == train_run.name
    )
    prediction = json.loads((infer_run / "predictions.jsonl").read_text())
    assert prediction["chart_id"] == "testing"
    assert prediction["status"] == "valid"


@pytest.mark.parametrize("problem", ["swapped", "unpublished", "missing_best"])
def test_inference_requires_published_checkpoint(local_run, capsys, problem):
    run, _, train_args, infer_args, _, _ = local_run
    if problem == "swapped":
        main(train_args)
        other = Path(capsys.readouterr().out.strip())
        assert (
            read_run_metadata(run / "run.json").model_id
            == read_run_metadata(other / "run.json").model_id
        )
        (run / "best.pt").write_bytes((other / "best.pt").read_bytes())
    elif problem == "unpublished":
        metadata = read_run_metadata(run / "run.json")
        metadata.effective_config.pop("training_result")
        write_run_metadata(run / "run.json", metadata)
    else:
        (run / "best.pt").unlink()
    with pytest.raises(SystemExit) as error:
        main([*infer_args, "--split", "test"])
    assert error.value.code == 1
    assert "checkpoint" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("class_change", ["four_classes", "reordered_classes"])
@pytest.mark.parametrize("operation", ["infer", "resume"])
def test_incompatible_checkpoint_classes_are_rejected(
    local_run, capsys, monkeypatch, operation, class_change
):
    run, _, train_args, infer_args, _, _ = local_run
    metadata = read_run_metadata(run / "run.json")
    checkpoint = run / ("best.pt" if operation == "infer" else "last.pt")
    state = read_checkpoint(checkpoint)
    classes = state["contract"]["classes"]
    assert len(classes) == 5
    state["contract"]["classes"] = classes[:-1] if class_change == "four_classes" else classes[::-1]
    torch.save(state, checkpoint)

    if operation == "infer":
        metadata.effective_config["training_result"]["best_checkpoint_sha256"] = sha256(
            checkpoint.read_bytes()
        ).hexdigest()
        args = [*infer_args, "--split", "test"]
        expected_error = "The checkpoint does not match the DINOv3 model and head contract"
    else:
        # Model a run interrupted before publishing its completed training result.
        metadata.effective_config.pop("training_result")
        metadata.effective_config["git_dirty"] = False
        monkeypatch.setattr(dino_runs, "_code_state", lambda **_: (metadata.code_commit, False))
        args = [*train_args, "--resume", str(run)]
        expected_error = "Resume requires the same model, dataset and training conditions"
    write_run_metadata(run / "run.json", metadata)

    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1
    assert expected_error in capsys.readouterr().err


def test_review_checkout_does_not_determine_code_revision(local_run, tmp_path, capsys):
    run, _, _, infer_args, _, _ = local_run
    review_checkout = tmp_path / "reviews-only"
    review_checkout.mkdir()
    main([*infer_args, "--split", "test", "--checkout", str(review_checkout)])
    inference = Path(capsys.readouterr().out.strip())
    assert (
        read_run_metadata(inference / "run.json").code_commit
        == read_run_metadata(run / "run.json").code_commit
    )


def test_resume_rejects_different_committed_code(local_run, capsys, monkeypatch):
    run, _, train_args, _, _, _ = local_run
    metadata = read_run_metadata(run / "run.json")
    metadata.effective_config["git_dirty"] = False
    write_run_metadata(run / "run.json", replace(metadata, code_commit="0" * 40))
    monkeypatch.setattr(dino_runs, "_code_state", lambda **_: (metadata.code_commit, False))
    with pytest.raises(SystemExit) as error:
        main([*train_args, "--resume", str(run)])
    assert error.value.code == 1
    assert "code" in capsys.readouterr().err.lower()


def test_resume_rejects_a_dirty_origin_even_from_clean_code(local_run, capsys, monkeypatch):
    run, _, train_args, _, _, _ = local_run
    metadata = read_run_metadata(run / "run.json")
    metadata.effective_config["git_dirty"] = True
    write_run_metadata(run / "run.json", metadata)
    monkeypatch.setattr(dino_runs, "_code_state", lambda **_: (metadata.code_commit, False))
    with pytest.raises(SystemExit) as error:
        main([*train_args, "--resume", str(run)])
    assert error.value.code == 1
    assert "clean" in capsys.readouterr().err.lower()


def test_test_threshold_override_requires_matching_completed_validation(local_run, capsys):
    run, _, _, infer_args, _, config = local_run
    config.write_text(
        json.dumps({"execution": {"device": "cpu"}, "detection": {"confidence": 0.6}})
    )
    with pytest.raises(SystemExit):
        main([*infer_args, "--split", "test"])
    assert "validation" in capsys.readouterr().err.lower()
    main([*infer_args, "--split", "validation"])
    validation = Path(capsys.readouterr().out.strip())
    test_args = [*infer_args, "--split", "test", "--validation-run", str(validation)]
    main(test_args)
    test = Path(capsys.readouterr().out.strip())
    assert (
        read_run_metadata(test / "run.json").effective_config["validation_run"] == validation.name
    )
    config.write_text(
        json.dumps({"execution": {"device": "cpu"}, "detection": {"confidence": 0.7}})
    )
    with pytest.raises(SystemExit):
        main(test_args)
    assert "threshold" in capsys.readouterr().err.lower()
    config.write_text(
        json.dumps({"execution": {"device": "cpu"}, "detection": {"confidence": 0.6}})
    )
    (validation / "predictions.jsonl").unlink()
    with pytest.raises(SystemExit):
        main(test_args)
    assert "published" in capsys.readouterr().err.lower()
    assert (
        read_run_metadata(run / "run.json").effective_config["config"]["detection"]["confidence"]
        == 0.42
    )
