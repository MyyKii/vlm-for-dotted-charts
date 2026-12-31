"""Model-independent samples from chart metadata and confirmed reviews."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import get_args

from PIL import Image

from dotted_charts.data.dataset import (
    Chart,
    ChartGroup,
    Dataset,
    HFRevision,
    Split,
    _check_hash,
    _read_json,
    check_split_leakage,
    dataset_repo_id,
    load_hf_dataset,
    prepare_chart_image,
)
from dotted_charts.review.store import PatternAnnotation, Review, load_git_reviews


@dataclass(frozen=True)
class DataReference:
    hf: HFRevision
    review_commit: str
    historical: bool = False

    def __post_init__(self) -> None:
        _check_hash(self.review_commit, 40, "Git review commit")
        if type(self.historical) is not bool:
            raise ValueError("historical must be true or false")


@dataclass(frozen=True)
class Sample:
    chart_id: str
    image_path: Path | None
    width: int
    height: int
    split: Split
    source_group: str
    annotations: tuple[PatternAnnotation, ...]

    @property
    def positive_annotations(self) -> tuple[PatternAnnotation, ...]:
        return tuple(annotation for annotation in self.annotations if annotation.type == "positive")


@dataclass(frozen=True)
class ReviewedSplit:
    dataset: Dataset
    split: Split
    samples: tuple[Sample, ...]
    reference: DataReference | None = None


def load_data_references(path: Path, *, repo_id: str | None = None) -> dict[Split, DataReference]:
    """Read an experiment's data references, with one optional repository override."""
    config = _read_json(path.read_bytes(), path.name)
    refs = config.get("data")
    if not isinstance(refs, dict) or not refs:
        raise ValueError("Experiment configuration requires a nonempty data mapping by split")
    repository = dataset_repo_id(repo_id)
    references = {}
    for split, entry in refs.items():
        if split not in get_args(Split):
            raise ValueError(f"Unknown data split: {split!r}")
        if (
            not isinstance(entry, dict)
            or not {"hf_commit", "review_commit"} <= entry.keys()
            or entry.keys() - {"hf_commit", "review_commit", "historical"}
        ):
            raise ValueError(f"Expected hf_commit and review_commit for {split!r}")
        references[split] = DataReference(
            HFRevision(repository, entry["hf_commit"]),
            entry["review_commit"],
            entry.get("historical", False),
        )
    return references


def load_experiment_split(
    reference: DataReference,
    *,
    split: Split,
    checkout: Path,
    local_files_only: bool = False,
) -> ReviewedSplit:
    """Resolve the exact HF population and Git labels, without fetching images."""
    dataset = load_hf_dataset(
        reference.hf.repo_id, revision=reference.hf.commit, local_files_only=local_files_only
    )
    reviews = load_git_reviews(
        dataset, checkout, reference.review_commit, historical=reference.historical
    )
    return replace(derive_samples(dataset, reviews, split=split), reference=reference)


def index_samples(samples: Iterable[Sample]) -> dict[str, Sample]:
    """Index samples by chart ID and reject duplicate identities."""
    by_id = {}
    for sample in samples:
        if sample.chart_id in by_id:
            raise ValueError(f"Duplicate expected sample: {sample.chart_id!r}")
        by_id[sample.chart_id] = sample
    return by_id


def derive_samples(
    dataset: Dataset, reviews: Mapping[str, Review], *, split: Split
) -> ReviewedSplit:
    """Select approved charts in manifest order from already validated reviews."""
    if split not in get_args(Split):
        raise ValueError(f"Unknown split: {split!r}")
    samples = []
    missing = []
    for group in dataset.groups:
        if dataset.splits[group.source_group] != split:
            continue
        for chart in group.charts:
            review = reviews.get(chart.id)
            if review is None:
                missing.append(chart.id)
            elif review.decision == "approved":
                samples.append(
                    Sample(
                        chart.id,
                        None,
                        chart.width,
                        chart.height,
                        split,
                        group.source_group,
                        review.annotations,
                    )
                )
    if split != "train" and missing:
        raise ValueError(f"Missing reviews for {split}: {', '.join(missing[:5])}")
    return ReviewedSplit(dataset, split, tuple(samples))


def _checked_charts(
    splits: tuple[ReviewedSplit, ...],
) -> list[tuple[ReviewedSplit, dict[str, tuple[ChartGroup, Chart]]]]:
    if len({part.split for part in splits}) != len(splits):
        raise ValueError("Each split can be prepared only once per experiment")
    selected = []
    for part in splits:
        samples = index_samples(part.samples)
        charts = {
            chart.id: (group, chart)
            for group in part.dataset.groups
            for chart in group.charts
            if chart.id in samples
        }
        if missing := samples.keys() - charts.keys():
            raise ValueError(
                f"Samples missing from the chart manifest: {', '.join(sorted(missing))}"
            )
        selected.append((part, charts))
    check_split_leakage(
        (group, chart, part.split) for part, charts in selected for group, chart in charts.values()
    )
    return selected


def check_sample_splits(*splits: ReviewedSplit) -> None:
    """Check leakage across reviewed selections without opening their images."""
    _checked_charts(splits)


def prepare_samples(*splits: ReviewedSplit) -> dict[Split, tuple[Sample, ...]]:
    """Check selected charts across the run's splits, then prepare only their PNGs."""
    return {
        part.split: tuple(
            replace(
                sample, image_path=prepare_chart_image(part.dataset, charts[sample.chart_id][1])
            )
            for sample in part.samples
        )
        for part, charts in _checked_charts(splits)
    }


def load_sample_image(sample: Sample) -> Image.Image:
    """Decode an RGB image on demand and close its source file before returning."""
    if sample.image_path is None:
        raise ValueError(f"Prepare the image for chart {sample.chart_id} before loading it")
    try:
        with Image.open(sample.image_path, formats=("PNG",)) as image:
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise OSError(
            f"Cannot decode chart {sample.chart_id} at {sample.image_path}: {error}"
        ) from error
