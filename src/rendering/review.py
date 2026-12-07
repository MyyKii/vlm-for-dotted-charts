"""Build review drafts and atomically publish reviewed chart annotations."""

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

from training import dataset


def review_summary(sample: dataset.Sample) -> str:
    """Describe the saved review and its use in this split."""
    if sample.review_status != "verified":
        return "Review pending"
    resolved = sample.is_resolved
    if sample.split == "train":
        if resolved:
            return "Review saved · eligible for DINOv3 and QLoRA training"
        return "Review saved · eligible for DINOv3 training · unresolved for QLoRA and evaluation"
    return "Review saved · " + (
        "eligible for evaluation" if resolved else "unresolved for evaluation"
    )


def review_overview(progress: dict) -> str:
    """Summarize saved progress without opening all the cohort's images."""
    groups = progress["split_groups"]
    counts = []
    for row in progress["samples"]:
        reviewed = row["review_status"] == "verified"
        resolved = reviewed and not any(
            dataset.instance_is_unresolved(item["visibility"], item.get("bbox_xyxy"))
            for item in row["instances"]
        )
        counts.append((groups[row["split_group_id"]], reviewed, resolved))
    return dataset.split_overview(counts, progress.get("target_train_charts"))


def draft_dataset(
    chart_dirs: Sequence[Path],
    split_groups: dict[str, dataset.Split],
    *,
    root: Path | str = ".",
    dataset_version: str,
    annotation_policy_version: str,
    include_proposals: bool = False,
    target_train_charts: int | None = None,
    natural_gap_groups: Sequence[str] = (),
) -> dict:
    """Reference renderer exports as pending review, optionally with draft proposals."""
    root = Path(root).resolve()
    natural_gap_groups = sorted(set(natural_gap_groups))
    if unknown_groups := set(natural_gap_groups) - split_groups.keys():
        raise ValueError(f"No split assignment for natural gap groups: {sorted(unknown_groups)}")
    include_proposals = include_proposals or bool(natural_gap_groups)
    if include_proposals:
        from rendering.proposals import NATURAL_GAP_MIN_DURATION, NATURAL_GAP_RULE, chart_proposals
        from rendering.views import load_chart_inputs

        load_inputs = lru_cache(maxsize=1)(partial(load_chart_inputs, source_root=root))
    samples = []
    for directory in chart_dirs:
        directory = directory.resolve()
        rendering = dataset.load_rendering(directory / "rendering.json")
        geometry = rendering["geometry"]
        sample = {
            "sample_id": rendering["chart_id"],
            "chart_id": rendering["chart_id"],
            "split_group_id": rendering["split_group_id"],
            "image_path": (directory / "chart.png").relative_to(root).as_posix(),
            "rendering_path": (directory / "rendering.json").relative_to(root).as_posix(),
            "image_sha256": rendering["image_sha256"],
            "width_px": geometry["width_px"],
            "height_px": geometry["height_px"],
            "review_status": "pending",
            "instances": [],
        }
        if include_proposals:
            dataset.validate_sample(sample, root, split_groups, rendering=rendering)
            sample["proposals"] = chart_proposals(
                rendering, load_inputs, natural_gaps=sample["split_group_id"] in natural_gap_groups
            )
        samples.append(sample)
    manifest = {
        "schema_version": dataset.DATASET_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "annotation_policy_version": annotation_policy_version,
        "split_groups": split_groups,
        "samples": samples,
    }
    if target_train_charts is not None:
        dataset.split_targets(target_train_charts)
        manifest["target_train_charts"] = target_train_charts
    if include_proposals:
        manifest["proposal_settings"] = {
            "natural_gaps": {
                "split_group_ids": natural_gap_groups,
                "rule": NATURAL_GAP_RULE,
                "min_duration_seconds": int(NATURAL_GAP_MIN_DURATION.total_seconds()),
            }
        }
    return manifest


def open_or_create_draft(
    path: Path,
    chart_dirs: Sequence[Path],
    split_groups: dict[str, dataset.Split],
    *,
    root: Path | str = ".",
    annotation_policy_version: str,
    target_train_charts: int | None = None,
    natural_gap_groups: Sequence[str] = (),
) -> dict:
    """Open the saved review draft, or publish a complete new draft exclusively."""
    if not path.exists():
        if not chart_dirs:
            raise ValueError(f"No draft at {path}. Set chart_dirs to create one.")
        draft = draft_dataset(
            chart_dirs,
            split_groups,
            root=root,
            dataset_version=path.parent.name,
            annotation_policy_version=annotation_policy_version,
            include_proposals=True,
            target_train_charts=target_train_charts,
            natural_gap_groups=natural_gap_groups,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".draft-", dir=path.parent) as directory:
            staged = Path(directory) / path.name
            staged.write_text(json.dumps(draft, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            with suppress(FileExistsError):  # Another reviewer may publish first.
                path.hardlink_to(staged)
    return json.loads(path.read_bytes())


def _find_draft_sample_index(draft: dict, sample_id: str) -> int:
    matches = [index for index, row in enumerate(draft["samples"]) if row["sample_id"] == sample_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one draft entry for {sample_id!r}")
    return matches[0]


def prepare_review(
    draft: dict, sample_id: str, *, root: Path | str = "."
) -> tuple[dataset.Sample, list[dict]]:
    """Validate the selected PNG and copy its proposed labels and boxes into editable rows."""
    row = draft["samples"][_find_draft_sample_index(draft, sample_id)]
    sample, _, _ = dataset.validate_sample(row, Path(root).resolve(), draft["split_groups"])
    review = []
    for proposal in row.get("proposals", []):
        label = proposal["label"]
        if label not in dataset.LABELS:
            raise ValueError(f"Unsupported proposal label {label!r}")
        candidate = proposal["bbox_xyxy"]
        review.append(
            {
                "instance_id": dataset.validate_id(proposal["proposal_id"], "proposal_id"),
                "label": label,
                "visibility": None,
                "bbox_xyxy": list(dataset.checked_box(candidate, sample.size))
                if candidate is not None
                else None,
            }
        )
    return sample, review


def _published_header(draft: dict) -> dict:
    return {
        key: value for key, value in draft.items() if key not in ("samples", "proposal_settings")
    }


def _pending_manifest(manifest: dict) -> dict:
    return _published_header(manifest) | {
        "samples": [
            {key: value for key, value in row.items() if key != "proposals"}
            | {"instances": [], "review_status": "pending"}
            for row in manifest["samples"]
        ]
    }


def read_review_progress(path: Path, draft: dict) -> dict:
    """Read published progress and check that it belongs to the open draft."""
    manifest = dataset.parse_manifest(path.read_bytes())
    draft_rows, published_rows = draft["samples"], manifest["samples"]
    editable = {"review_status", "instances"}
    if (
        manifest | {"samples": None} != _published_header(draft) | {"samples": None}
        or len(published_rows) != len(draft_rows)
        or any(
            {key: row[key] for key in row.keys() - editable}
            != {key: draft_row[key] for key in draft_row.keys() - editable - {"proposals"}}
            for row, draft_row in zip(published_rows, draft_rows, strict=True)
        )
    ):
        raise ValueError("The published dataset must refer to the same draft cohort")
    return manifest


@contextmanager
def _review_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    lock.touch(exist_ok=False)
    try:
        yield
    finally:
        lock.unlink()


def _publish_review_manifest(path: Path, manifest: dict, root: Path, *, validate: bool) -> None:
    with TemporaryDirectory(prefix=".review-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if validate:
            dataset.load_dataset(staged, root=root)
        staged.replace(path)


def carry_forward_reviews(
    path: Path, draft: dict, previous_dataset: Path, *, root: Path | str = "."
) -> dict:
    """Seed a new version with compatible reviews, or reopen already published progress."""
    with _review_lock(path):
        if path.exists():
            return read_review_progress(path, draft)
        previous = dataset.parse_manifest(previous_dataset.read_bytes())
        if previous["dataset_version"] == draft["dataset_version"]:
            raise ValueError("Carrying forward reviews requires a new dataset_version")
        manifest = _pending_manifest(draft)
        if previous["annotation_policy_version"] == draft["annotation_policy_version"]:
            old_rows = {}
            for row in previous["samples"]:
                if not isinstance(row, dict):
                    raise ValueError("Previous dataset samples must be objects")
                sample_id = dataset.validate_id(row.get("sample_id"), "previous sample_id")
                if sample_id in old_rows:
                    raise ValueError(f"Duplicate previous sample_id {sample_id!r}")
                old_rows[sample_id] = row
            for row in manifest["samples"]:
                old = old_rows.get(row["sample_id"])
                group = row["split_group_id"]
                if (
                    old is not None
                    and old.get("review_status") == "verified"
                    and old.get("image_sha256") == row["image_sha256"]
                    and old.get("split_group_id") == group
                    and previous["split_groups"].get(group) == manifest["split_groups"][group]
                ):
                    instances = old.get("instances")
                    if not isinstance(instances, list) or not all(
                        isinstance(item, dict) for item in instances
                    ):
                        raise ValueError(f"Invalid previous instances for {row['sample_id']}")
                    for item in instances:
                        decision = dataset.canonical_visibility(item.get("visibility"))
                        row["instances"].append(
                            {
                                "instance_id": item.get("instance_id"),
                                "label": item.get("label"),
                                "visibility": decision,
                                "bbox_xyxy": None
                                if decision == "rejected"
                                else item.get("bbox_xyxy"),
                            }
                        )
                    row["review_status"] = "verified"
        _publish_review_manifest(path, manifest, Path(root).resolve(), validate=True)
        return manifest


def save_review(
    path: Path | str,
    draft: dict,
    sample_id: str,
    instances: list[dict],
    *,
    whole_chart_reviewed: bool,
    root: Path | str = ".",
) -> dataset.Sample:
    """Atomically publish one chart review while preserving the original draft and other reviews."""
    if whole_chart_reviewed is not True:
        raise ValueError("Confirm that you reviewed the whole chart before saving")
    index = _find_draft_sample_index(draft, sample_id)
    path, root = Path(path), Path(root).resolve()
    reviewed = draft["samples"][index] | {"review_status": "verified", "instances": instances}
    reviewed.pop("proposals", None)
    sample, _, _ = dataset.validate_sample(
        reviewed, root, draft["split_groups"], allow_legacy=False
    )
    reviewed["instances"] = [asdict(item) for item in sample.instances]

    with _review_lock(path):
        exists = path.exists()
        manifest = read_review_progress(path, draft) if exists else _pending_manifest(draft)
        manifest["samples"][index] = reviewed
        _publish_review_manifest(path, manifest, root, validate=not exists)
    return sample
