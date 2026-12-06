"""Optional MLflow records for completed local experiment runs."""

import warnings
from time import time_ns


def _failure(error: Exception, run_id: str | None = None) -> dict:
    detail = f"MLflow tracking failed ({type(error).__name__}). Local artifacts are available."
    warnings.warn(detail, RuntimeWarning, stacklevel=3)
    return {"mlflow_run_id": run_id, "tracking_error": detail}


def log_run(uri: str | None, experiment: str, record: dict, metrics: dict[str, float]) -> dict:
    """Record parameters, metrics, and local artifact references when configured."""
    if uri is None:
        return {}
    try:
        from mlflow import MlflowClient
        from mlflow.entities import Metric, Param
        from mlflow.exceptions import MlflowException
    except ImportError as error:
        return _failure(error)

    client = None
    run_id = None
    try:
        client = MlflowClient(tracking_uri=uri)
        existing = client.get_experiment_by_name(experiment)
        experiment_id = existing.experiment_id if existing else client.create_experiment(experiment)
        action, family = record["action"], record["config"]["model"]
        tags = {"action": action, "model_family": family}
        if record.get("git_commit"):
            tags["mlflow.source.git.commit"] = record["git_commit"]
        run_id = client.create_run(
            experiment_id, tags=tags, run_name=f"{family}-{action}"
        ).info.run_id
        params = {
            name: record[name]
            for name in (
                "dataset_version",
                "dataset_sha256",
                "split",
                "annotation_policy_version",
                "target_policy_version",
            )
        }
        config = record["config"]
        params.update({name: config[name] for name in ("seed", "device", "checkpoint")})
        if action == "train":
            params.update(
                {
                    name: config[name]
                    for name in ("steps", "learning_rate", "gradient_accumulation_steps")
                }
            )
            params.update(
                {
                    name: record[name]
                    for name in ("microbatch_size", "world_size", "effective_batch_size")
                }
            )
        params.update(
            {
                key: value
                for key, value in record["effective_model"].items()
                if key != "prompt" and isinstance(value, (str, int, float, bool))
            }
        )
        peak = record.get("hardware", {}).get("peak_vram_bytes")
        if peak is not None:
            metrics = metrics | {"peak_vram_bytes": peak}
        timestamp = time_ns() // 1_000_000
        client.log_batch(
            run_id,
            params=[Param(key, str(value)) for key, value in params.items() if value is not None],
            metrics=[Metric(key, value, timestamp, 0) for key, value in metrics.items()],
            synchronous=True,
        )
        client.log_dict(run_id, record | {"mlflow_run_id": run_id}, "run.json")
        client.set_terminated(run_id)
        return {"mlflow_run_id": run_id}
    except (MlflowException, OSError) as error:
        if client is not None and run_id is not None:
            try:
                client.set_terminated(run_id, status="FAILED")
            except (MlflowException, OSError):
                pass
        return _failure(error, run_id)
