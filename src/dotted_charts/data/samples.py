"""Model-independent samples from a validated, unchanged dataset release."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from dotted_charts.data.dataset import Dataset, PatternAnnotation, Split


@dataclass(frozen=True)
class Sample:
    chart_id: str
    image_path: Path
    width: int
    height: int
    split: Split
    source_group: str
    annotations: tuple[PatternAnnotation, ...]

    @property
    def positive_annotations(self) -> tuple[PatternAnnotation, ...]:
        return tuple(annotation for annotation in self.annotations if annotation.type == "positive")


def index_samples(samples: Iterable[Sample]) -> dict[str, Sample]:
    """Index samples by chart ID and reject duplicate identities."""
    by_id = {}
    for sample in samples:
        if sample.chart_id in by_id:
            raise ValueError(f"Duplicate expected sample: {sample.chart_id!r}")
        by_id[sample.chart_id] = sample
    return by_id


def derive_samples(dataset: Dataset, *, split: Split | None = None) -> tuple[Sample, ...]:
    """Derive independently approved samples in manifest order without opening images."""
    samples = []
    for group in dataset.groups:
        group_split = dataset.splits[group.source_group]
        if split is not None and group_split != split:
            continue
        for chart in group.charts:
            review = dataset.reviews[chart.id]
            if review.decision == "approved":
                samples.append(
                    Sample(
                        chart.id,
                        dataset.root / chart.path,
                        chart.width,
                        chart.height,
                        group_split,
                        group.source_group,
                        review.annotations,
                    )
                )
    return tuple(samples)


def load_sample_image(sample: Sample) -> Image.Image:
    """Decode an RGB image on demand and close its source file before returning."""
    try:
        with Image.open(sample.image_path, formats=("PNG",)) as image:
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise OSError(
            f"Cannot decode chart {sample.chart_id} at {sample.image_path}: {error}"
        ) from error
