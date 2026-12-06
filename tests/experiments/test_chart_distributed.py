import json
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from training.runs import RunConfig, _training_process, predict, train


def test_distributed_training_requires_explicit_torchrun_mode(
    chart, dataset_file, tmp_path, monkeypatch
):
    manifest = dataset_file([chart(1)])
    config = RunConfig(str(manifest), root=str(tmp_path), steps=1)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with pytest.raises(ValueError, match="Launch distributed DINOv3 training with torchrun"):
        train(replace(config, distributed=True), tmp_path / "missing-launch")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="Set distributed to true"):
        train(config, tmp_path / "missing-opt-in")
    assert not (tmp_path / "missing-launch").exists()
    assert not (tmp_path / "missing-opt-in").exists()


def test_torchrun_selects_cuda_by_local_rank(monkeypatch):
    for key, value in {
        "LOCAL_RANK": "1",
        "RANK": "3",
        "WORLD_SIZE": "4",
        "MASTER_ADDR": "localhost",
        "MASTER_PORT": "29500",
    }.items():
        monkeypatch.setenv(key, value)
    calls = []
    monkeypatch.setattr("training.runs._resolve_device", torch.device)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.append(device))
    monkeypatch.setattr(
        torch.distributed,
        "init_process_group",
        lambda backend, *, device_id: calls.append((backend, device_id)),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: calls.append("destroy"))
    expected = torch.device("cuda:1")
    settings = RunConfig("fixture.json", device="cuda:0", distributed=True)
    with _training_process(settings) as process:
        assert process == (expected, 3, 4)
    assert calls == [expected, ("nccl", expected), "destroy"]


def test_two_torchrun_workers_match_single_device_and_publish_once(
    chart, dataset_file, visible_instances, tiny_dino, tmp_path, monkeypatch
):
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch has no Gloo backend")
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("The environment restricts loopback listeners")

    from mlflow import MlflowClient

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("MLFLOW_ENABLE_TELEMETRY", "false")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    options = ([], visible_instances[:1], visible_instances[1:], visible_instances)
    samples = [
        chart(i, size=(128 + 8 * i, 64 + 2 * i), instances=options[i % 4]) for i in range(1, 6)
    ]
    samples.append(chart(6, group="validation", instances=visible_instances))
    manifest = dataset_file(samples, {"demo": "train", "validation": "validation"})
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment(
        "ddp-fixture", artifact_location=(tmp_path / "mlartifacts").as_uri()
    )
    shared = {
        "dataset": str(manifest),
        "root": str(tmp_path),
        "steps": 2,
        "gradient_accumulation_steps": 2,
        "dino_feature_cache_mib": 1,
        "model_options": {"model_id": str(tiny_dino), "width_px": 64, "height_px": 32},
        "validation_ids": ["chart_6"],
    }
    config = tmp_path / "distributed.json"
    config.write_text(
        json.dumps(
            shared
            | {
                "microbatch_size": 2,
                "distributed": True,
                "tracking_uri": uri,
                "experiment_name": "ddp-fixture",
            }
        )
    )
    output = tmp_path / "distributed"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "scripts/run_chart_experiment.py",
            "train",
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines().count(str(output)) == 1
    assert {path.name for path in output.iterdir()} == {"head.pt", "run.json"}
    record = json.loads((output / "run.json").read_text())
    assert record["world_size"] == 2 and record["microbatch_size"] == 2
    assert record["effective_batch_size"] == 8
    cache = record["feature_cache"]
    assert cache["hits"] > 0 and cache["hits"] + cache["misses"] == 16
    assert len(cache["per_rank"]) == 2
    assert all(0 < worker["bytes"] <= 1024**2 for worker in cache["per_rank"])
    assert all(worker["hits"] + worker["misses"] == 8 for worker in cache["per_rank"])
    assert record["charts_per_second"] * record["training_seconds"] == pytest.approx(16)
    assert [(item["rank"], item["device"]) for item in record["hardware"]["per_rank"]] == [
        (0, "cpu"),
        (1, "cpu"),
    ]
    (tracked,) = client.search_runs([experiment_id])
    assert tracked.info.run_id == record["mlflow_run_id"]

    reference = tmp_path / "single-device"
    settings = RunConfig(**shared, microbatch_size=4)
    single = train(settings, reference)
    assert record["transforms"] == json.loads((reference / "run.json").read_text())["transforms"]
    assert record["losses"] == pytest.approx(single["losses"])
    assert record["validation_loss"] == pytest.approx(single["validation_loss"])
    state = torch.load(output / "head.pt", weights_only=True)["state_dict"]
    expected = torch.load(reference / "head.pt", weights_only=True)["state_dict"]
    torch.testing.assert_close(state, expected)

    predictions = tmp_path / "predictions"
    predict(replace(settings, checkpoint=str(output / "head.pt")), predictions)
    assert len(json.loads((predictions / "predictions.json").read_text())["samples"]) == 5
