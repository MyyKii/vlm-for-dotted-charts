"""Local DINOv3 train, inference and image-free evaluation commands."""

import argparse
import json
import os
import platform
import re
import subprocess
from dataclasses import asdict, replace
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotted_charts.data.dataset import Split, load_dataset
from dotted_charts.data.samples import (
    ReviewedSplit,
    check_sample_splits,
    derive_samples,
    load_data_references,
    load_experiment_split,
    prepare_samples,
)
from dotted_charts.evaluation import evaluate_run
from dotted_charts.models.predictions import (
    RunMetadata,
    _unique_json_keys,
    read_run_metadata,
    write_predictions,
    write_run_metadata,
)
from dotted_charts.review.store import load_review_pool


def _git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(
        ("git", "--no-replace-objects", "-C", str(checkout), *args), text=True
    ).strip()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _code_state(*, require_clean: bool) -> tuple[str, bool]:
    module = Path(__file__).resolve()
    root = Path(_git(module.parent, "rev-parse", "--show-toplevel"))
    commit = _git(root, "rev-parse", "HEAD")
    dirty = not _git(root, "ls-files", "--", str(module)) or bool(
        _git(root, "status", "--porcelain", "--untracked-files=normal")
    )
    if require_clean and dirty:
        raise ValueError("Scientific runs and resume require a clean, committed code checkout")
    return commit, dirty


def _read_config(path: Path, allowed: set[str]) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys)
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON experiment object")
    if unknown := config.keys() - allowed:
        raise ValueError(f"Unknown experiment configuration keys: {', '.join(sorted(unknown))}")
    return config


def _data(
    args: argparse.Namespace, config: dict, splits: tuple[Split, ...]
) -> tuple[dict[Split, ReviewedSplit], dict | None]:
    if args.reviews is not None and args.local_dataset is None:
        raise ValueError("--reviews requires --local-dataset")
    if args.local_dataset is not None:
        if config.get("data") or args.repo is not None:
            raise ValueError("Choose local data or pinned Hugging Face references")
        root = args.local_dataset.resolve()
        reviews = (args.reviews or root / "reviews.jsonl").resolve()
        source = {
            "dataset": str(root),
            "reviews": str(reviews),
            "hashes": {
                name: _digest(path)
                for name, path in (
                    ("charts", root / "charts.jsonl"),
                    ("splits", root / "splits.json"),
                    ("reviews", reviews),
                )
            },
        }
        return _local_data(source, splits), source

    references = load_data_references(args.config, repo_id=args.repo)
    if set(references) != set(splits):
        raise ValueError(f"This run requires data references for exactly {', '.join(splits)}")
    return {
        split: load_experiment_split(
            references[split], split=split, checkout=args.checkout, local_files_only=args.offline
        )
        for split in splits
    }, None


def _local_data(source: dict, splits: tuple[Split, ...]) -> dict[Split, ReviewedSplit]:
    root, reviews = Path(source["dataset"]), Path(source["reviews"])
    dataset = load_dataset(root)
    pool = load_review_pool(dataset, reviews)
    hashes = {
        "charts": _digest(root / "charts.jsonl"),
        "splits": _digest(root / "splits.json"),
        "reviews": _digest(reviews),
    }
    if hashes != source["hashes"]:
        raise ValueError("The local dataset or review file differs from the recorded run")
    return {split: derive_samples(dataset, pool, split=split) for split in splits}


def _recorded_split(
    run: RunMetadata, split: Split, *, checkout: Path, offline: bool
) -> ReviewedSplit:
    if split in run.data_refs:
        return load_experiment_split(
            run.data_refs[split], split=split, checkout=checkout, local_files_only=offline
        )
    if source := run.effective_config.get("local_data"):
        return _local_data(source, (split,))[split]
    raise ValueError(f"No recorded data source for split {split}")


def _protocol(args: argparse.Namespace, config: dict, *, local: bool) -> str:
    reference = args.protocol_ref or config.get("protocol_ref")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("An evaluation protocol reference is required")
    if not local:
        if not re.fullmatch(r"[0-9a-f]{40}:[^\s]+", reference):
            raise ValueError("Scientific runs require a protocol pinned as GIT_SHA:path")
        _git(args.checkout, "cat-file", "-e", reference)
    return reference


def _new_run(root: Path) -> Path:
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    while True:
        path = root / uuid4().hex
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


def _parent(path: Path, *, job: str) -> RunMetadata:
    metadata = read_run_metadata(path / "run.json")
    if metadata.effective_config.get("job") != job:
        raise ValueError(f"{path} does not contain a DINOv3 {job} run")
    return metadata


def _require_predictions(path: Path, run: RunMetadata) -> None:
    digest = run.effective_config.get("predictions_sha256")
    predictions = path / "predictions.jsonl"
    if (
        not digest
        or "failure" in run.effective_config
        or not predictions.is_file()
        or _digest(predictions) != digest
    ):
        raise ValueError(f"{path}: inference predictions were not fully published or have changed")


def _run_metadata(
    args: argparse.Namespace,
    run_dir: Path,
    *,
    job: str,
    split: Split,
    model_id: str,
    revision: str | None,
    protocol: str,
    data: dict[Split, ReviewedSplit],
    local: dict | None,
    config: dict,
    code: tuple[str, bool],
    parent: RunMetadata | None = None,
) -> RunMetadata:
    member = args.member or _git(Path(__file__).resolve().parent, "config", "--get", "user.name")
    refs = {split: part.reference for split, part in data.items() if part.reference is not None}
    if parent is not None:
        refs = {**parent.data_refs, **refs}
    effective = dict(
        job=job,
        config=config,
        config_sha256=_digest(args.config),
        member=member,
        git_dirty=code[1],
        local_data=local,
        samples={split: [s.chart_id for s in part.samples] for split, part in data.items()},
        parent_run=parent.run_id if parent else None,
        backend="pytorch",
        hardware=dict(
            platform=platform.platform(), machine=platform.machine(), processor=platform.processor()
        ),
        software={
            pkg: version(pkg)
            for pkg in (
                "torch",
                "torchvision",
                "transformers",
                "huggingface-hub",
                "Pillow",
            )
        },
        python=platform.python_version(),
    )
    return RunMetadata(
        run_id=run_dir.name,
        model_id=model_id,
        model_revision=revision or "local",
        code_commit=code[0],
        effective_config=effective,
        split=split,
        protocol_ref=protocol,
        data_refs=refs,
    )


def _raster_details(rasters: set) -> list[dict]:
    return [
        asdict(item)
        for item in sorted(
            rasters,
            key=lambda item: (
                item.original_size,
                item.resized_size,
                item.input_size,
                item.padding,
            ),
        )
    ]


def _device_details(device) -> dict:
    import torch

    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        return dict(
            device=str(device),
            name=properties.name,
            memory_bytes=properties.total_memory,
            cuda_runtime=torch.version.cuda,
        )
    if device.type == "mps":
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return dict(
            device=str(device),
            name=brand or platform.machine(),
            recommended_working_set_bytes=torch.mps.recommended_max_memory(),
        )
    return dict(device=str(device), name=platform.processor() or platform.machine())


def _model_config(raw: dict, args: argparse.Namespace):
    from dotted_charts.models.dino import DinoConfig

    values = dict(raw)
    if values.get("revision") is None and isinstance(values.get("model_id"), str):
        values["model_id"] = str((args.config.parent / values["model_id"]).resolve())
    return DinoConfig(**values)


def train_run(args: argparse.Namespace) -> Path:
    from dotted_charts.models.dino import DetectionConfig, LossConfig
    from dotted_charts.models.dino_training import (
        ExecutionConfig,
        Measurements,
        TrainingConfig,
        TrainingPlan,
        fit,
    )

    raw = _read_config(
        args.config, {"model", "execution", "training", "loss", "detection", "data", "protocol_ref"}
    )
    model = _model_config(raw["model"], args)
    plan = TrainingPlan(
        model,
        ExecutionConfig(**raw.get("execution", {})),
        TrainingConfig(**raw.get("training", {})),
        LossConfig(**raw.get("loss", {})),
        DetectionConfig(**raw.get("detection", {})),
    )
    device = plan.execution.resolve()
    parent_path = args.resume.resolve() if args.resume is not None else None
    parent = _parent(parent_path, job="train") if parent_path is not None else None
    require_clean = args.local_dataset is None or parent is not None
    code = _code_state(require_clean=require_clean)
    if (
        parent is not None
        and (parent.code_commit, parent.effective_config.get("git_dirty")) != code
    ):
        raise ValueError("Resume requires the original clean, committed code checkout")
    if parent is not None and parent.effective_config.get("training_result"):
        raise ValueError("The training run already completed successfully")
    data, local = _data(args, raw, ("train", "validation"))
    if local is None and model.revision is None:
        raise ValueError("Scientific training requires a pinned Hub backbone")
    protocol = _protocol(args, raw, local=local is not None)
    if parent is not None and parent.protocol_ref != protocol:
        raise ValueError("Resume requires the original evaluation protocol")
    prepared = prepare_samples(*data.values())
    run_dir = _new_run(args.artifacts)
    run = _run_metadata(
        args,
        run_dir,
        job="train",
        split="validation",
        model_id=model.model_id,
        revision=model.revision,
        protocol=protocol,
        data=data,
        local=local,
        config=asdict(plan),
        code=code,
        parent=parent,
    )
    run.effective_config["hardware"].update(_device_details(device))
    run.effective_config["parent_checkpoint"] = (
        str(parent_path / "last.pt") if parent_path is not None else None
    )
    run.effective_config["effective_batch_size"] = (
        plan.training.batch_size * plan.training.accumulation
    )
    write_run_metadata(run_dir / "run.json", run)
    measurements = Measurements(device)
    try:
        outcome = fit(
            prepared["train"],
            prepared["validation"],
            plan,
            run_dir,
            data_identity=dict(
                references={split: asdict(ref) for split, ref in run.data_refs.items()},
                local=local,
                samples=run.effective_config["samples"],
                protocol_ref=protocol,
                code_commit=code[0],
            ),
            measurements=measurements,
            offline=args.offline,
            resume=parent_path / "last.pt" if parent_path is not None else None,
        )
        run.effective_config["rasters"] = _raster_details(outcome.pop("rasters"))
        run.effective_config["measurements"] = measurements.report()
        if require_clean and _code_state(require_clean=True) != code:
            raise ValueError("The code revision changed during training")
        outcome["best_checkpoint_sha256"] = _digest(run_dir / "best.pt")
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        run.effective_config["failure"] = str(error)
        write_run_metadata(run_dir / "run.json", run)
        raise RuntimeError(f"{run_dir}: {error}") from error
    run.effective_config["training_result"] = outcome
    write_run_metadata(run_dir / "run.json", run)
    return run_dir


def inference_run(args: argparse.Namespace) -> Path:
    from dotted_charts.models.dino import DetectionConfig, DinoConfig, _positive_int, load_backbone
    from dotted_charts.models.dino_training import (
        ExecutionConfig,
        Measurements,
        head_from_checkpoint,
        infer,
        read_checkpoint,
    )

    raw = _read_config(
        args.config, {"execution", "detection", "batch_size", "data", "protocol_ref"}
    )
    split = args.split
    parent_path = args.training_run.resolve()
    parent = _parent(parent_path, job="train")
    completed = parent.effective_config.get("training_result", {})
    checkpoint_hash = completed.get("best_checkpoint_sha256")
    checkpoint = parent_path / "best.pt"
    if not checkpoint_hash or "failure" in parent.effective_config or not checkpoint.is_file():
        raise ValueError("The training run has no fully published Best checkpoint")
    state = read_checkpoint(checkpoint, expected_sha256=checkpoint_hash)
    model = DinoConfig(**state["contract"]["model"])
    if (
        state.get("run_id") != parent.run_id
        or model.model_id != parent.model_id
        or (model.revision or "local") != parent.model_revision
    ):
        raise ValueError("The Best checkpoint does not match the training run")
    code = _code_state(require_clean=args.local_dataset is None)
    execution = ExecutionConfig(**raw.get("execution", {}))
    device = execution.resolve()
    train_thresholds = parent.effective_config["config"]["detection"]
    detection = DetectionConfig(**{**train_thresholds, **raw.get("detection", {})})
    validation = None
    if split == "test" and asdict(detection) != train_thresholds:
        if args.validation_run is None:
            raise ValueError("Test threshold overrides require --validation-run")
        validation = _parent(args.validation_run, job="infer")
        if (
            validation.split != "validation"
            or validation.effective_config.get("parent_run") != parent.run_id
            or validation.effective_config["checkpoint"]["sha256"] != checkpoint_hash
            or validation.effective_config["config"]["detection"] != asdict(detection)
            or validation.protocol_ref != parent.protocol_ref
            or validation.data_refs != parent.data_refs
            or validation.effective_config["local_data"] != parent.effective_config["local_data"]
        ):
            raise ValueError("Validation run does not match the checkpoint, thresholds or data")
        _require_predictions(args.validation_run, validation)
    elif args.validation_run is not None:
        raise ValueError("--validation-run is only used for Test threshold overrides")
    batch_size = raw.get("batch_size", 1)
    _positive_int(batch_size, "batch_size")
    data, local = _data(args, raw, (split,))
    if (local is None) != bool(parent.data_refs):
        raise ValueError("Training and inference must both use scientific or local data")
    protocol = _protocol(args, raw, local=local is not None)
    if protocol != parent.protocol_ref:
        raise ValueError("Inference requires the training run's evaluation protocol")
    if split == "test":
        previous = [
            _recorded_split(parent, used, checkout=args.checkout, offline=args.offline)
            for used in ("train", "validation")
        ]
        check_sample_splits(*previous, data[split])
    elif data[split].reference != parent.data_refs.get(split) or (
        local is not None and local != parent.effective_config["local_data"]
    ):
        raise ValueError("Use the training run's frozen train or validation data for this split")
    samples = prepare_samples(data[split])[split]

    run_dir = _new_run(args.artifacts)
    run = _run_metadata(
        args,
        run_dir,
        job="infer",
        split=split,
        model_id=model.model_id,
        revision=model.revision,
        protocol=protocol,
        data=data,
        local=local,
        parent=parent,
        config=dict(
            execution=asdict(execution),
            detection=asdict(detection),
            batch_size=batch_size,
            contract=state["contract"],
        ),
        code=code,
    )
    run.effective_config["hardware"].update(_device_details(device))
    run.effective_config["checkpoint"] = {"path": str(checkpoint), "sha256": checkpoint_hash}
    if validation is not None:
        run.effective_config["validation_run"] = validation.run_id
        run.effective_config["validation_run_path"] = str(args.validation_run.resolve())
    write_run_metadata(run_dir / "run.json", run)
    measurements = Measurements(device)
    rasters = set()
    try:
        backbone = load_backbone(model, device=device, offline=args.offline)
        head = head_from_checkpoint(state, model, backbone, device)
        predictions = infer(
            samples,
            backbone,
            head,
            model,
            execution,
            detection,
            measurements,
            batch_size=batch_size,
            rasters=rasters,
        )
        write_predictions(run_dir / "predictions.jsonl", predictions, expected_samples=samples)
        run.effective_config["measurements"] = measurements.report()
        if local is None and _code_state(require_clean=True) != code:
            raise ValueError("The code revision changed during inference")
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        run.effective_config["failure"] = str(error)
        write_run_metadata(run_dir / "run.json", run)
        raise RuntimeError(f"{run_dir}: {error}") from error
    run.effective_config["rasters"] = _raster_details(rasters)
    run.effective_config["predictions_sha256"] = _digest(run_dir / "predictions.jsonl")
    write_run_metadata(run_dir / "run.json", run)
    return run_dir


def evaluation_run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    source = args.inference_run.resolve()
    parent = _parent(source, job="infer")
    _require_predictions(source, parent)
    code_commit, git_dirty = _code_state(require_clean=bool(parent.data_refs))
    reviewed = _recorded_split(parent, parent.split, checkout=args.checkout, offline=args.offline)
    run_dir = _new_run(args.artifacts)
    for name in ("run.json", "predictions.jsonl"):
        (run_dir / name).symlink_to(os.path.relpath(source / name, run_dir))
    evaluation = replace(
        parent,
        run_id=run_dir.name,
        code_commit=code_commit,
        effective_config=dict(
            job="evaluate",
            parent_run=parent.run_id,
            inference_path=str(source),
            member=args.member
            or _git(Path(__file__).resolve().parent, "config", "--get", "user.name"),
            git_dirty=git_dirty,
            platform=platform.platform(),
            offline=args.offline,
            python=platform.python_version(),
            scipy=version("scipy"),
        ),
    )
    evaluate_run(reviewed, run_dir, protocol_ref=args.protocol_ref)
    if parent.data_refs and _code_state(require_clean=True) != (code_commit, git_dirty):
        raise ValueError("The code revision changed during evaluation")
    evaluation.effective_config["wall_seconds"] = perf_counter() - started
    write_run_metadata(run_dir / "evaluation_run.json", evaluation)
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    infer = commands.add_parser("infer")
    evaluation = commands.add_parser("evaluate")
    train.add_argument("--resume", type=Path, help="Training run containing last.pt")
    infer.add_argument("--training-run", type=Path, required=True)
    infer.add_argument("--validation-run", type=Path, help="Validation run for Test overrides")
    infer.add_argument("--split", choices=("train", "validation", "test"), required=True)
    evaluation.add_argument("--inference-run", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--artifacts", type=Path, default=Path("outputs/runs"))
        command.add_argument("--checkout", type=Path, default=Path.cwd())
        command.add_argument("--offline", action="store_true")
        command.add_argument("--protocol-ref", required=command is evaluation)
        command.add_argument("--member", help="Defaults to the local Git user.name")
    for command in (train, infer):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--repo")
        command.add_argument("--local-dataset", type=Path)
        command.add_argument("--reviews", type=Path)
    args = parser.parse_args(argv)
    action = {"train": train_run, "infer": inference_run, "evaluate": evaluation_run}[args.command]
    try:
        path = action(args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"{args.command}: {error}\n")
    print(path)


if __name__ == "__main__":
    main()
