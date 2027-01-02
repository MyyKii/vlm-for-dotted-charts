"""Shared local run paths, input references and artifact integrity."""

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
    derive_samples,
    load_data_references,
    load_experiment_split,
)
from dotted_charts.evaluation import evaluate_run, write_evaluation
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


def write_epoch_report(run, metadata, index, validation, predictions, result, **details):
    report = run / f"validation-{index}"
    report.mkdir()
    path = report / "predictions.jsonl"
    write_predictions(path, predictions, expected_samples=validation)
    validation_run = replace(
        metadata,
        run_id=f"{metadata.run_id}-validation-{index}",
        effective_config={
            **metadata.effective_config,
            "job": "epoch_validation",
            "parent_run": metadata.run_id,
            **details,
            "predictions_sha256": _digest(path),
        },
    )
    write_evaluation(report, validation_run, result)
    write_run_metadata(report / "run.json", validation_run)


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


def evaluation_run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    source = args.inference_run.resolve()
    parent = read_run_metadata(source / "run.json")
    if parent.effective_config.get("job") not in {"infer", "epoch_validation"}:
        raise ValueError(f"{source} does not contain inference or epoch validation predictions")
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
