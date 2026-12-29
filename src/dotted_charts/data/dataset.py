"""Local dataset records, integrity checks, and revision-bound publication."""

import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from huggingface_hub import CommitOperationAdd, HfApi
from matplotlib.colors import is_color_like
from PIL import Image

from dotted_charts.rendering.annotations import AnnotationProposal, Box

Split = Literal["train", "validation", "test"]
_KINDS = {"temporal_gap", "batching"}
_SPLITS = {"train", "validation", "test"}
_STANDARD_COLUMNS = {
    "case_id",
    "activity",
    "timestamp",
    "event_id",
    "case:concept:name",
    "concept:name",
    "time:timestamp",
    "identity:id",
}
_DATA_FILES = ("charts.jsonl", "splits.json", "assignments.json", "README.md")
_LOCAL_REF = "local:"


@dataclass(frozen=True)
class GenerationProvenance:
    source_ref: str
    source_sha256: str
    source_columns: dict[str, str] | None
    source_timezone: str | None
    load_config_ref: str | None
    git_commit: str
    software: dict[str, str]
    seed: int
    case_ordinals: tuple[int, ...]
    recipe: tuple[dict[str, str | int], ...]
    window: tuple[str, str] | None
    render: dict[str, float | bool | str | list[str] | None]
    git_dirty: bool | None = None


@dataclass(frozen=True)
class Chart:
    id: str
    role: Literal["original", "modified", "control"]
    path: str
    width: int
    height: int
    sha256: str
    proposals: tuple[AnnotationProposal, ...]


@dataclass(frozen=True)
class ChartGroup:
    pair_id: str | None
    source_group: str
    provenance: GenerationProvenance
    charts: tuple[Chart, ...]


@dataclass(frozen=True)
class Assignments:
    reviewers: tuple[str, ...]
    pairs: dict[str, str]
    controls: dict[str, str]


@dataclass(frozen=True)
class PatternAnnotation:
    kind: Literal["temporal_gap", "batching"]
    type: Literal["positive", "hard_negative"]
    bbox: Box
    visibility: Literal["visible", "partial"] | None = None


@dataclass(frozen=True)
class Review:
    chart_id: str
    image_sha256: str
    reviewed_revision: str
    decision: Literal["approved", "excluded"]
    reason: str
    annotations: tuple[PatternAnnotation, ...]


@dataclass(frozen=True)
class Dataset:
    root: Path
    groups: tuple[ChartGroup, ...]
    splits: dict[str, Split]
    assignments: Assignments
    reviews: dict[str, Review]
    revision: str | None = None
    review_base_revision: str | None = None


def write_dataset(
    root: Path,
    generated: Iterable[tuple[ChartGroup, tuple[bytes, ...]]],
    *,
    splits: Mapping[str, Split],
    assignments: Assignments,
) -> None:
    """Write and validate a new local review candidate without replacing data."""
    root = Path(root)
    _require_new_path(root)
    with TemporaryDirectory(dir=root.parent) as scratch:
        stage = Path(scratch) / "dataset"
        (stage / "images").mkdir(parents=True)
        (stage / "reviews").mkdir()
        groups = []
        with (stage / "charts.jsonl").open("w", encoding="utf-8") as records:
            for group, images in generated:
                for chart, png in zip(group.charts, images, strict=True):
                    with (stage / _image_path(chart)).open("xb") as stream:
                        stream.write(png)
                records.write(_json_line(asdict(group)))
                groups.append(group)
        _write_json(stage / "splits.json", dict(splits))
        _write_json(stage / "assignments.json", asdict(assignments))
        (stage / "README.md").write_text(
            "# Dotted charts\n\nClean PNGs and separate proposals. "
            "Only final approved reviews provide targets.\n",
            encoding="utf-8",
        )
        _validate_charts(Dataset(stage, tuple(groups), dict(splits), assignments, {}), _read_file)
        _require_new_path(root)
        stage.rename(root)


def load_dataset(
    root: Path,
    *,
    revision: str | None = None,
    review_base_revision: str | None = None,
    require_reviewed: bool = False,
) -> Dataset:
    """Validate a dataset and derive its review basis when no Hub SHA is supplied."""
    root = Path(root)
    dataset = _bind_revision(_read_dataset(root, _read_file), revision)
    reviewed = _load_reviews(dataset, root / "reviews", review_base_revision, require_reviewed)
    base = reviewed.review_base_revision
    if base is not None and base.startswith(_LOCAL_REF):
        if base != dataset.revision:
            raise ValueError("local review basis does not match the dataset")
    elif base is not None and dataset.revision.startswith(_LOCAL_REF):
        if revision is not None:
            raise ValueError("a local reference cannot identify a Hugging Face release")
        # A local copy of a Hub release can carry its review basis without its release SHA.
        return replace(reviewed, revision=None)
    return reviewed


def _bind_revision(dataset: Dataset, revision: str | None) -> Dataset:
    if revision is not None:
        _check_review_reference(revision, "dataset revision")
        if not revision.startswith(_LOCAL_REF):
            return replace(dataset, revision=revision)
    records = {
        "charts": [asdict(group) for group in dataset.groups],
        "splits": dataset.splits,
        "assignments": asdict(dataset.assignments),
    }
    local = _LOCAL_REF + sha256(_json_line(records).encode()).hexdigest()
    if revision is not None and revision != local:
        raise ValueError("local review basis does not match the dataset")
    return replace(dataset, revision=local)


def _read_dataset(root: Path, read: Callable[[Path], bytes]) -> Dataset:
    groups = tuple(_parse_group(row) for row in _read_jsonl(root / "charts.jsonl", read))
    assignment = _read_json(root / "assignments.json", read)
    try:
        if not isinstance(assignment["reviewers"], list):
            raise TypeError("reviewers must be a list")
        assignment["reviewers"] = tuple(assignment["reviewers"])
        assignments = Assignments(**assignment)
    except (KeyError, TypeError) as error:
        raise ValueError("invalid reviewer assignments") from error
    dataset = Dataset(root, groups, _read_json(root / "splits.json", read), assignments, {})
    read(root / "README.md")
    _validate_charts(dataset, read)
    return dataset


def consolidate_reviews(dataset: Dataset, directory: Path, *, expected_revision: str) -> Dataset:
    """Apply a complete set of reviewer files to its original review candidate in memory."""
    _check_review_reference(expected_revision, "review base revision")
    if dataset.reviews or dataset.revision not in (None, expected_revision):
        raise ValueError("consolidation requires the unreviewed dataset at the expected revision")
    return _load_reviews(dataset, Path(directory), expected_revision, required=True, local=True)


def finalize_dataset(
    root: Path, directory: Path, output: Path, *, base_revision: str | None = None
) -> Dataset:
    """Write a new local release from validated candidate bytes and resolved reviews."""
    root, directory, output = Path(root), Path(directory), Path(output)
    if any(output.resolve().is_relative_to(source.resolve()) for source in (root, directory)):
        raise ValueError("release output must be outside the candidate and review directories")
    _require_new_path(output)
    if _has_review_files(root):
        raise ValueError("finalization requires an unreviewed candidate")
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "dataset"
        (stage / "images").mkdir(parents=True)
        (stage / "reviews").mkdir()

        def copy_for_release(path: Path) -> bytes:
            data = _read_file(path)
            (stage / path.relative_to(root)).write_bytes(data)
            return data

        candidate = _bind_revision(_read_dataset(root, copy_for_release), base_revision)
        reviewed = consolidate_reviews(candidate, directory, expected_revision=candidate.revision)
        for path, data in _review_files(reviewed).items():
            (stage / path).write_bytes(data)
        _require_new_path(output)
        stage.rename(output)
    # A local copy of an HF candidate still has its HF review basis, but no HF release SHA.
    revision = reviewed.revision if reviewed.revision.startswith(_LOCAL_REF) else None
    return replace(reviewed, root=output, revision=revision)


def load_reviewer_reviews(dataset: Dataset, directory: Path, reviewer: str) -> dict[str, Review]:
    """Load one reviewer's partial local work against an exact candidate revision."""
    path = _local_review_path(dataset, directory, reviewer)
    if not path.exists() and not path.is_symlink():
        return {}
    return _read_review_file(path, _assigned_charts(dataset), dataset.revision)


def save_reviewer_review(
    dataset: Dataset,
    directory: Path,
    reviewer: str,
    review: Review,
    *,
    previous: Mapping[str, Review],
) -> dict[str, Review]:
    """Replace one local review after checking assignment, image, and previously read records."""
    path = _local_review_path(dataset, directory, reviewer)
    assigned = _assigned_charts(dataset)
    chart = _validate_bound_review(review, assigned, reviewer, dataset.revision)
    read_chart_png(dataset, chart)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep a stable lock inode while the review file itself is replaced.
    lock = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_NOFOLLOW | os.O_RDONLY, 0o600)
    try:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("The local reviewer file is being saved. Try again.") from error
        current = (
            _read_review_file(path, assigned, dataset.revision)
            if path.exists() or path.is_symlink()
            else {}
        )
        if current != previous:
            raise ValueError("The local reviewer file changed. Reload the dashboard before saving.")
        updated = {**current, review.chart_id: review}
        with TemporaryDirectory(dir=path.parent) as scratch:
            staged = Path(scratch) / path.name
            staged.write_text(
                "".join(_json_line(asdict(item)) for item in updated.values()), encoding="utf-8"
            )
            staged.replace(path)
    finally:
        os.close(lock)
    return updated


def read_chart_png(dataset: Dataset, chart: Chart) -> bytes:
    """Read clean chart bytes and verify they still match the loaded dataset record."""
    if (dataset.root / "images").is_symlink():
        raise ValueError("image directory must not be a symlink")
    data = _read_file(dataset.root / _image_path(chart))
    _check_image_hash(chart, data)
    return data


def _local_review_path(dataset: Dataset, directory: Path, reviewer: str) -> Path:
    if dataset.reviews or dataset.revision is None:
        raise ValueError("local reviews require an unreviewed candidate with a known revision")
    _check_review_reference(dataset.revision, "review base revision")
    if reviewer not in dataset.assignments.reviewers:
        raise ValueError("unknown reviewer")
    directory = Path(directory)
    if (
        directory.resolve().is_relative_to(dataset.root.resolve())
        or directory.is_symlink()
        or (directory.exists() and not directory.is_dir())
    ):
        raise ValueError("local reviews need a regular directory outside the dataset")
    return directory / f"{reviewer}.jsonl"


def download_dataset(
    repo_id: str,
    destination: Path,
    *,
    revision: str,
    review_base_revision: str | None = None,
    require_reviewed: bool = False,
    api: HfApi | None = None,
) -> Dataset:
    """Materialize one exact Hub commit in a new directory and validate it."""
    _check_hash(revision, 40, "dataset revision")
    if review_base_revision is not None:
        _check_hash(review_base_revision, 40, "Hugging Face review base revision")
    destination = Path(destination)
    _require_new_path(destination)
    api = api if api is not None else HfApi()
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "snapshot"
        api.snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=revision,
            local_dir=stage,
            allow_patterns=[*_DATA_FILES, "images/*.png", "reviews/*.jsonl"],
        )
        dataset = load_dataset(
            stage,
            revision=revision,
            review_base_revision=review_base_revision,
            require_reviewed=require_reviewed,
        )
        _require_new_path(destination)
        stage.rename(destination)
    return replace(dataset, root=destination)


def publish_candidate(
    root: Path, repo_id: str, *, expected_parent: str, api: HfApi | None = None
) -> str:
    """Publish an approved-for-sharing candidate into an initialized private repository."""
    root = Path(root)
    if _has_review_files(root):
        raise ValueError("a review candidate must have no review files")

    payloads: dict[str, bytes] = {}

    def read_for_upload(path: Path) -> bytes:
        data = _read_file(path)
        payloads[path.relative_to(root).as_posix()] = data
        return data

    _read_dataset(root, read_for_upload)
    api = api if api is not None else HfApi()
    existing = _private_head_files(api, repo_id, expected_parent)
    if any(
        path in {"charts.jsonl", "splits.json", "assignments.json", "images", "reviews"}
        or path.startswith(("images/", "reviews/"))
        for path in existing
    ):
        raise ValueError("candidate publication would replace an existing dataset")
    return api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        parent_commit=expected_parent,
        commit_message="Publish review candidate",
        operations=[
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=data)
            for path, data in payloads.items()
            if path not in existing
        ],
    ).oid


def publish_reviews(
    repo_id: str, directory: Path, *, expected_parent: str, api: HfApi | None = None
) -> str:
    """Publish a complete reviewed release, uploading only the new review files."""
    api = api if api is not None else HfApi()
    existing = _private_head_files(api, repo_id, expected_parent)
    if any(path == "reviews" or path.startswith("reviews/") for path in existing):
        raise ValueError("publication would replace existing reviews")
    with TemporaryDirectory() as scratch:
        candidate = download_dataset(
            repo_id, Path(scratch) / "candidate", revision=expected_parent, api=api
        )
        reviewed = consolidate_reviews(candidate, directory, expected_revision=expected_parent)
    return api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        parent_commit=expected_parent,
        commit_message="Publish validated chart reviews",
        operations=[
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=data)
            for path, data in _review_files(reviewed).items()
        ],
    ).oid


def _review_files(dataset: Dataset) -> dict[str, bytes]:
    lines: dict[str, list[str]] = {}
    for chart_id, (_, reviewer) in _assigned_charts(dataset).items():
        lines.setdefault(reviewer, []).append(_json_line(asdict(dataset.reviews[chart_id])))
    return {
        f"reviews/{reviewer}.jsonl": "".join(rows).encode()
        for reviewer, rows in sorted(lines.items())
    }


def _private_head_files(api: HfApi, repo_id: str, expected_parent: str) -> set[str]:
    _check_hash(expected_parent, 40, "expected parent revision")
    info = api.repo_info(repo_id, repo_type="dataset")
    if info.private is not True:
        raise ValueError("publication requires a private dataset repository")
    if info.sha != expected_parent:
        raise ValueError("Hugging Face dataset head changed from the expected revision")
    return set(api.list_repo_files(repo_id, repo_type="dataset", revision=expected_parent))


def _has_review_files(root: Path) -> bool:
    directory = root / "reviews"
    return directory.is_symlink() or (
        directory.exists() and (not directory.is_dir() or any(directory.iterdir()))
    )


def _require_new_path(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)


def _validate_charts(dataset: Dataset, read: Callable[[Path], bytes]) -> None:
    if not dataset.groups:
        raise ValueError("dataset must contain charts")
    groups = {item.source_group for item in dataset.groups}
    if dataset.splits.keys() != groups or any(
        split not in _SPLITS for split in dataset.splits.values()
    ):
        raise ValueError("splits must assign each source group to train, validation or test")
    assignments = dataset.assignments
    for reviewer in assignments.reviewers:
        _check_id(reviewer, "reviewer")
    reviewers = set(assignments.reviewers)
    if len(reviewers) != 4 or len(assignments.reviewers) != 4:
        raise ValueError("assignments must name four distinct reviewers")
    for mapping in (assignments.pairs, assignments.controls):
        if not isinstance(mapping, dict) or any(
            not isinstance(reviewer, str) or reviewer not in reviewers
            for reviewer in mapping.values()
        ):
            raise ValueError("assignments reference an unknown reviewer or use an invalid mapping")

    chart_ids, pairs, controls = set(), set(), set()
    source_groups: dict[tuple[str, str], str] = {}
    rgb_splits: dict[bytes, tuple[Split, str]] = {}
    if (dataset.root / "images").is_symlink():
        raise ValueError("image directory must not be a symlink")
    for group in dataset.groups:
        _check_id(group.source_group, "source group")
        _validate_provenance(group.provenance)
        for source in (
            ("hash", group.provenance.source_sha256),
            ("ref", group.provenance.source_ref),
        ):
            if source_groups.setdefault(source, group.source_group) != group.source_group:
                raise ValueError("the same source is assigned to different source groups")
        roles = sorted(chart.role for chart in group.charts)
        if group.pair_id is None and roles == ["control"]:
            controls.add(group.charts[0].id)
        elif group.pair_id is not None and roles == ["modified", "original"]:
            _check_id(group.pair_id, "pair ID")
            if group.pair_id in pairs:
                raise ValueError(f"duplicate pair ID: {group.pair_id}")
            pairs.add(group.pair_id)
            if len({(chart.width, chart.height) for chart in group.charts}) != 1:
                raise ValueError(f"different image dimensions in pair {group.pair_id}")
        else:
            raise ValueError("expected one control or an original/modified pair")

        for chart in group.charts:
            if chart.id in chart_ids:
                raise ValueError(f"duplicate chart ID: {chart.id}")
            chart_ids.add(chart.id)
            split = dataset.splits[group.source_group]
            rgb = _rgb_hash(chart, read(dataset.root / _image_path(chart)))
            previous_split, previous_id = rgb_splits.setdefault(rgb, (split, chart.id))
            if previous_split != split:
                raise ValueError(
                    f"identical RGB images across splits: {previous_id} and {chart.id}"
                )
            for proposal in chart.proposals:
                if proposal.kind not in _KINDS or proposal.origin not in {"injected", "natural"}:
                    raise ValueError(f"invalid proposal for chart {chart.id}")
                if set(proposal.issues) - {"clipped", "out_of_view", "insufficient_context"}:
                    raise ValueError(f"invalid proposal issue for chart {chart.id}")
                if proposal.bbox is not None:
                    validate_box(proposal.bbox, chart)
                elif not proposal.issues:
                    raise ValueError(
                        f"proposal without a box requires a diagnosis for chart {chart.id}"
                    )
    if pairs != assignments.pairs.keys() or controls != assignments.controls.keys():
        raise ValueError("assignments must cover exactly the dataset pairs and controls")


def _validate_provenance(provenance: GenerationProvenance) -> None:
    _check_id(provenance.source_ref, "source reference")
    _check_hash(provenance.source_sha256, 64, "source checksum")
    _check_hash(provenance.git_commit, 40, "code commit")
    if provenance.git_dirty is not None and type(provenance.git_dirty) is not bool:
        raise ValueError("invalid Git working tree status in provenance")
    if provenance.load_config_ref is not None:
        _check_id(provenance.load_config_ref, "load configuration reference")
        if provenance.source_columns is not None:
            raise ValueError("referenced load configurations do not publish column names")
    else:
        columns = provenance.source_columns
        required = {"case_id", "activity", "timestamp"}
        if (
            not isinstance(columns, dict)
            or not required <= columns.keys() <= required | {"event_id"}
            or any(
                not isinstance(value, str) or value not in _STANDARD_COLUMNS
                for value in columns.values()
            )
        ):
            raise ValueError("custom source columns require an approved load_config_ref")
    if provenance.source_timezone is not None:
        try:
            ZoneInfo(provenance.source_timezone)
        except (TypeError, ValueError, ZoneInfoNotFoundError) as error:
            raise ValueError("invalid source timezone in provenance") from error
    software = provenance.software
    if (
        not isinstance(software, dict)
        or "python" not in software
        or software.keys() - {"python", "pandas", "pm4py", "lxml", "numpy", "matplotlib", "pillow"}
        or any(
            not isinstance(value, str) or re.fullmatch(r"[0-9][A-Za-z0-9_.+!-]*", value) is None
            for value in software.values()
        )
    ):
        raise ValueError("invalid software versions in provenance")
    if type(provenance.seed) is not int or provenance.seed < 0:
        raise ValueError("generation seed must be a non-negative integer")
    ordinals = provenance.case_ordinals
    if (
        not ordinals
        or any(type(index) is not int or index < 0 for index in ordinals)
        or len(set(ordinals)) != len(ordinals)
    ):
        raise ValueError("case ordinals must be distinct non-negative integers")
    if provenance.window is not None:
        start, end = map(_utc_time, provenance.window)
        if start >= end:
            raise ValueError("invalid generation time window")

    render = provenance.render
    if not isinstance(render, dict) or render.keys() != {
        "marker_diameter_pt",
        "alpha",
        "palette",
        "natural_gaps",
        "natural_gap_min",
    }:
        raise ValueError("invalid render settings in generation provenance")
    size, alpha, palette = (render[key] for key in ("marker_diameter_pt", "alpha", "palette"))
    if (
        type(size) not in (int, float)
        or not isfinite(size)
        or size <= 0
        or type(alpha) not in (int, float)
        or not 0 < alpha <= 1
        or palette is not None
        and (
            not isinstance(palette, list)
            or not all(isinstance(color, str) and is_color_like(color) for color in palette)
        )
    ):
        raise ValueError("invalid render style in generation provenance")
    threshold = render["natural_gap_min"]
    if type(render["natural_gaps"]) is not bool or (
        _duration(threshold) <= pd.Timedelta(0) if render["natural_gaps"] else threshold is not None
    ):
        raise ValueError("invalid natural gap settings in generation provenance")
    for step in provenance.recipe:
        _validate_step(step)


def _validate_step(step: dict) -> None:
    if not isinstance(step, dict):
        raise ValueError("invalid effective recipe entry")
    kind = step.get("kind")
    common = {"kind", "moved_count"}
    if kind == "temporal_gap" and step.keys() == common | {"duration", "cutoff", "cutoff_unit"}:
        position = "cutoff"
        if _duration(step["duration"]) <= pd.Timedelta(0):
            raise ValueError("invalid effective gap duration")
    elif kind == "batching" and step.keys() == common | {
        "size",
        "min_size",
        "jitter",
        "center",
        "center_unit",
    }:
        position = "center"
        counts = (step["min_size"], step["moved_count"], step["size"])
        if (
            any(type(count) is not int for count in counts)
            or not 2 <= counts[0] <= counts[1] <= counts[2]
        ):
            raise ValueError("invalid effective batch sizes")
        if _duration(step["jitter"]) < pd.Timedelta(0):
            raise ValueError("invalid effective batch jitter")
    else:
        raise ValueError("invalid effective recipe fields")
    if type(step["moved_count"]) is not int or step["moved_count"] <= 0:
        raise ValueError("invalid effective moved count")
    _utc_time(step[position]).as_unit(step[f"{position}_unit"], round_ok=False)


def _utc_time(value: object) -> pd.Timestamp:
    if isinstance(value, str):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None and stamp.utcoffset() == pd.Timedelta(0):
            return stamp
    raise ValueError("generation times must be UTC timestamp strings")


def _duration(value: object) -> pd.Timedelta:
    if isinstance(value, str):
        duration = pd.Timedelta(value)
        if not pd.isna(duration):
            return duration
    raise ValueError("invalid duration in generation provenance")


def _rgb_hash(chart: Chart, data: bytes) -> bytes:
    if any(type(size) is not int or size <= 0 for size in (chart.width, chart.height)):
        raise ValueError(f"invalid image dimensions for chart {chart.id}")
    _check_image_hash(chart, data)
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (chart.width, chart.height):
                raise ValueError(f"invalid PNG format or dimensions for chart {chart.id}")
            digest = sha256(f"{image.width}x{image.height}:".encode())
            digest.update(image.convert("RGB").tobytes())
            return digest.digest()
    except OSError as error:
        raise ValueError(f"cannot decode chart {chart.id}") from error


def _check_image_hash(chart: Chart, data: bytes) -> None:
    if sha256(data).hexdigest() != chart.sha256:
        raise ValueError(f"image checksum mismatch for chart {chart.id}")


def validate_box(box: Box, chart: Chart) -> None:
    if (
        isinstance(box, (tuple, list))
        and len(box) == 4
        and all(type(value) is int for value in box)
    ):
        x1, y1, x2, y2 = box
        if 0 <= x1 < x2 <= chart.width and 0 <= y1 < y2 <= chart.height:
            return
    raise ValueError(f"invalid XYXY box for chart {chart.id}")


def _image_path(chart: Chart) -> str:
    _check_id(chart.id, "chart ID")
    if chart.path != f"images/{chart.id}.png":
        raise ValueError(f"invalid relative image path for chart {chart.id}")
    return chart.path


def _check_id(value: str, field: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value) is None:
        raise ValueError(f"invalid {field}")


def _check_hash(value: str, length: int, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != length
        or re.fullmatch(r"[0-9a-f]+", value) is None
    ):
        raise ValueError(f"invalid {field}")


def _check_review_reference(value: str, field: str) -> None:
    if isinstance(value, str) and value.startswith(_LOCAL_REF):
        _check_hash(value.removeprefix(_LOCAL_REF), 64, field)
    else:
        _check_hash(value, 40, field)


def _read_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular dataset file: {path.name}")
    return path.read_bytes()


def _json_line(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"


def _write_json(path: Path, value: object) -> None:
    path.write_text(_json_line(value), encoding="utf-8")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in dataset JSON")
    return result


def _read_json(path: Path, read: Callable[[Path], bytes]) -> dict:
    value = json.loads(read(path).decode("utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path.name}")
    return value


def _read_jsonl(path: Path, read: Callable[[Path], bytes] = _read_file) -> Iterable[dict]:
    with BytesIO(read(path)) as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_keys)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as error:
                raise ValueError(f"invalid {path.name} line {number}: {error}") from error
            yield row


def _parse_group(row: dict) -> ChartGroup:
    try:
        provenance = row["provenance"]
        provenance["case_ordinals"] = tuple(provenance["case_ordinals"])
        provenance["recipe"] = tuple(provenance["recipe"])
        if provenance["window"] is not None:
            provenance["window"] = tuple(provenance["window"])
        charts = []
        for chart in row["charts"]:
            proposals = tuple(
                AnnotationProposal(
                    **{
                        **proposal,
                        "bbox": tuple(proposal["bbox"]) if proposal["bbox"] is not None else None,
                        "issues": tuple(proposal["issues"]),
                    }
                )
                for proposal in chart["proposals"]
            )
            charts.append(Chart(**{**chart, "proposals": proposals}))
        return ChartGroup(
            **{**row, "provenance": GenerationProvenance(**provenance), "charts": tuple(charts)}
        )
    except (KeyError, TypeError) as error:
        raise ValueError("invalid chart group record") from error


def _load_reviews(
    dataset: Dataset, directory: Path, base: str | None, required: bool, *, local: bool = False
) -> Dataset:
    if base is not None:
        _check_review_reference(base, "review base revision")
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError("reviews must be in a regular directory")
    assigned = _assigned_charts(dataset)
    reviews = {}
    if directory.exists():
        for path in sorted(directory.iterdir()):
            if local and path.suffix == ".lock" and path.stem in dataset.assignments.reviewers:
                continue
            if path.suffix != ".jsonl" or path.stem not in dataset.assignments.reviewers:
                raise ValueError(f"unknown reviewer file: {path.name}")
            loaded = _read_review_file(path, assigned, base)
            if base is None and loaded:
                base = next(iter(loaded.values())).reviewed_revision
            reviews.update(loaded)
    if required and reviews.keys() != assigned.keys():
        missing = ", ".join(sorted(assigned.keys() - reviews.keys())[:5])
        raise ValueError(f"missing reviews for chart(s): {missing}")
    return replace(dataset, reviews=reviews, review_base_revision=base)


def _read_review_file(
    path: Path, assigned: dict[str, tuple[Chart, str]], base: str | None
) -> dict[str, Review]:
    reviews = {}
    for record in _read_jsonl(path):
        review = _parse_review(record)
        if review.chart_id in reviews:
            raise ValueError(f"duplicate chart review: {review.chart_id}")
        _validate_bound_review(review, assigned, path.stem, base)
        base = review.reviewed_revision
        reviews[review.chart_id] = review
    return reviews


def _validate_bound_review(
    review: Review, assigned: dict[str, tuple[Chart, str]], reviewer: str, base: str | None
) -> Chart:
    if review.chart_id not in assigned:
        raise ValueError(f"unknown chart review: {review.chart_id}")
    chart, expected_reviewer = assigned[review.chart_id]
    if reviewer != expected_reviewer:
        raise ValueError(f"wrong reviewer for chart {chart.id}")
    _check_review_reference(review.reviewed_revision, "review revision")
    if (
        base is not None and review.reviewed_revision != base
    ) or review.image_sha256 != chart.sha256:
        raise ValueError(f"stale revision or image checksum in review of chart {chart.id}")
    validate_review(review, chart)
    return chart


def _assigned_charts(dataset: Dataset) -> dict[str, tuple[Chart, str]]:
    assignments = dataset.assignments
    return {
        chart.id: (
            chart,
            assignments.pairs[group.pair_id]
            if group.pair_id is not None
            else assignments.controls[chart.id],
        )
        for group in dataset.groups
        for chart in group.charts
    }


def _parse_review(row: dict) -> Review:
    try:
        annotations = tuple(
            PatternAnnotation(**{**item, "bbox": tuple(item["bbox"])})
            for item in row["annotations"]
        )
        review = Review(**{**row, "annotations": annotations})
    except (KeyError, TypeError) as error:
        raise ValueError("invalid review record") from error
    _check_id(review.chart_id, "review chart ID")
    return review


def validate_review(review: Review, chart: Chart) -> None:
    if review.decision not in ("approved", "excluded"):
        raise ValueError(f"review of chart {chart.id} requires an approved or excluded decision")
    if not isinstance(review.reason, str) or not review.reason.strip():
        raise ValueError(f"review of chart {chart.id} requires a reason")
    if review.decision == "excluded" and review.annotations:
        raise ValueError(f"excluded chart {chart.id} cannot carry confirmed annotations")
    seen = set()
    for annotation in review.annotations:
        if annotation.kind not in _KINDS:
            raise ValueError(f"invalid annotation class for chart {chart.id}")
        if not (
            annotation.type == "positive"
            and annotation.visibility in ("visible", "partial")
            or annotation.type == "hard_negative"
            and annotation.visibility is None
        ):
            raise ValueError(f"unresolved or invalid annotation for chart {chart.id}")
        validate_box(annotation.bbox, chart)
        key = (annotation.kind, annotation.bbox)
        if key in seen:
            raise ValueError(f"duplicate or contradictory annotation for chart {chart.id}")
        seen.add(key)
