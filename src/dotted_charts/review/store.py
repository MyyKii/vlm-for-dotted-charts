"""Read and validate the shared review records, and save one chart group atomically."""

import logging
import os
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from dotted_charts.data.dataset import (
    Chart,
    ChartGroup,
    Dataset,
    _check_hash,
    _check_id,
    _json_line,
    _read_file,
    _read_jsonl,
    read_chart_png,
    validate_box,
)
from dotted_charts.data.patterns import PATTERN_KINDS, PatternKind
from dotted_charts.rendering.annotations import Box

REVIEW_PATH = Path("reviews/reviews.jsonl")
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PatternAnnotation:
    kind: PatternKind
    type: Literal["positive", "hard_negative"]
    bbox: Box
    visibility: Literal["visible", "partial"] | None = None
    # Position in the chart's proposal list, before any review edits or filtering.
    proposal_index: int | None = None


@dataclass(frozen=True)
class Review:
    chart_id: str
    image_sha256: str
    decision: Literal["approved", "excluded"]
    annotations: tuple[PatternAnnotation, ...]
    reviewer: str
    reviewed_at: str


def load_review_pool(dataset: Dataset, path: Path) -> dict[str, Review]:
    """Read the current local review file, where unknown chart IDs are errors."""
    _check_review_path(dataset, path)
    if not path.exists() and not path.is_symlink():
        return {}
    return _parse_pool(dataset, _read_file(path))


def load_git_reviews(
    dataset: Dataset, checkout: Path, commit: str, *, historical: bool = False
) -> dict[str, Review]:
    """Read exactly the committed review file without checking out or updating Git."""
    _check_hash(commit, 40, "Git review commit")
    git = ["git", "--no-replace-objects", "-C", str(checkout)]
    try:
        resolved = subprocess.check_output(
            [*git, "rev-parse", "--verify", f"{commit}^{{commit}}"], stderr=subprocess.DEVNULL
        )
        if resolved.strip().decode("ascii") != commit:
            raise ValueError(f"{commit} is not a Git review commit")
        data = subprocess.check_output(
            [*git, "show", f"{commit}:{REVIEW_PATH.as_posix()}"], stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Cannot read {REVIEW_PATH} from Git commit {commit}") from error
    return _parse_pool(dataset, data, historical=historical)


def _parse_pool(dataset: Dataset, data: bytes, *, historical: bool = False) -> dict[str, Review]:
    charts = {chart.id: chart for group in dataset.groups for chart in group.charts}
    reviews = {}
    seen = set()
    for row in _read_jsonl(data, REVIEW_PATH.name):
        review = _parse_review(row)
        if review.chart_id in seen:
            raise ValueError(f"duplicate review for chart {review.chart_id}")
        seen.add(review.chart_id)
        chart = charts.get(review.chart_id)
        if chart is None and historical:
            continue
        if chart is None:
            raise ValueError(f"unknown chart review: {review.chart_id}")
        validate_review(review, chart)
        reviews[review.chart_id] = review
    if skipped := len(seen) - len(reviews):
        _LOG.warning("Ignored %d reviews outside HF population %s", skipped, dataset.source)
    return reviews


def save_group_reviews(
    dataset: Dataset,
    path: Path,
    group: ChartGroup,
    reviews: Iterable[Review],
    *,
    previous: Mapping[str, Review],
) -> dict[str, Review]:
    """Validate and atomically replace all decisions of one pair or control."""
    _check_review_path(dataset, path)
    records = tuple(reviews)
    charts = {chart.id: chart for chart in group.charts}
    if (
        group not in dataset.groups
        or len(records) != len(charts)
        or {review.chart_id for review in records} != charts.keys()
    ):
        raise ValueError("A save requires one final review for each chart in the group.")
    for review in records:
        chart = charts[review.chart_id]
        validate_review(review, chart)
        read_chart_png(dataset, chart)

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    # Keep a stable lock inode while the shared file itself is replaced.
    lock = os.open(lock_path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDONLY, 0o600)
    try:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("The shared review file is being saved. Try again.") from error
        pool = load_review_pool(dataset, path)
        if any(pool.get(chart_id) != previous.get(chart_id) for chart_id in charts):
            raise ValueError("The chart group changed on disk. Reload before saving.")
        updated = {**pool, **{review.chart_id: review for review in records}}
        if updated != pool:
            with TemporaryDirectory(dir=path.parent) as scratch:
                staged = Path(scratch) / path.name
                staged.write_text(
                    "".join(_json_line(asdict(updated[key])) for key in sorted(updated)),
                    encoding="utf-8",
                )
                if load_review_pool(dataset, path) != pool:
                    raise ValueError("The shared review file changed on disk. Try again.")
                staged.replace(path)
        return updated
    finally:
        os.close(lock)


def _check_review_path(dataset: Dataset, path: Path) -> None:
    if path.suffix != ".jsonl" or path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Reviews require a regular .jsonl file and directory")
    if isinstance(dataset.source, Path):
        images = (dataset.source / "images").resolve()
        target = path.resolve()
        if target.is_relative_to(images) or target == (dataset.source / "charts.jsonl").resolve():
            raise ValueError("The review file must be separate from chart files")


def _parse_review(row: dict) -> Review:
    entries = row.get("annotations")
    if not isinstance(entries, list):
        raise ValueError("review annotations must be a JSON list")
    try:
        annotations = tuple(
            PatternAnnotation(**{**item, "bbox": tuple(item["bbox"])}) for item in entries
        )
        review = Review(**{**row, "annotations": annotations})
    except (KeyError, TypeError) as error:
        raise ValueError("invalid review record") from error
    _check_id(review.chart_id, "review chart ID")
    _check_hash(review.image_sha256, 64, "review image checksum")
    return review


def validate_review(review: Review, chart: Chart) -> None:
    if review.chart_id != chart.id or review.image_sha256 != chart.sha256:
        raise ValueError(f"review chart ID or image checksum does not match chart {chart.id}")
    if review.decision not in ("approved", "excluded"):
        raise ValueError(f"review of chart {chart.id} requires an approved or excluded decision")
    if not isinstance(review.reviewer, str) or not review.reviewer.strip():
        raise ValueError(f"review of chart {chart.id} requires a reviewer name")
    try:
        stamp = datetime.fromisoformat(review.reviewed_at)
        if stamp.utcoffset() != timedelta(0):
            raise ValueError("timezone must be UTC")
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid UTC review timestamp for chart {chart.id}") from error
    if review.decision == "excluded" and review.annotations:
        raise ValueError(f"excluded chart {chart.id} cannot carry confirmed annotations")
    seen = set()
    for annotation in review.annotations:
        if annotation.kind not in PATTERN_KINDS:
            raise ValueError(f"invalid annotation class for chart {chart.id}")
        if not (
            annotation.type == "positive"
            and annotation.visibility in ("visible", "partial")
            or annotation.type == "hard_negative"
            and annotation.visibility is None
        ):
            raise ValueError(f"unresolved or invalid annotation for chart {chart.id}")
        validate_box(annotation.bbox, chart)
        if annotation.proposal_index is not None:
            validate_proposal_index(chart, annotation.proposal_index)
        key = (annotation.kind, annotation.bbox)
        if key in seen:
            raise ValueError(f"duplicate or contradictory annotation for chart {chart.id}")
        seen.add(key)


def validate_proposal_index(chart: Chart, index: object) -> None:
    if (
        type(index) is not int
        or not 0 <= index < len(chart.proposals)
        or chart.proposals[index].bbox is None
    ):
        raise ValueError(f"invalid proposal reference for chart {chart.id}")
