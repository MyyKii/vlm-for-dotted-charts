"""Edit draft boxes in original PNG pixels and resolve them into dataset reviews."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import floor, isfinite
from typing import Literal

from dotted_charts.data.dataset import (
    Chart,
    PatternAnnotation,
    Review,
    validate_box,
    validate_review,
)
from dotted_charts.data.patterns import PATTERN_KINDS, PatternKind
from dotted_charts.rendering.annotations import Box

Classification = Literal["visible", "partial", "hard_negative"]
Point = tuple[int, int]


@dataclass(frozen=True)
class DraftAnnotation:
    kind: PatternKind
    bbox: Box | None
    classification: Classification | None = None
    issues: tuple[str, ...] = ()


def open_annotations(chart: Chart, saved: Review | None) -> tuple[DraftAnnotation, ...]:
    if saved is not None:
        return tuple(
            DraftAnnotation(
                item.kind,
                item.bbox,
                item.visibility if item.type == "positive" else "hard_negative",
            )
            for item in saved.annotations
        )
    return tuple(
        DraftAnnotation(item.kind, item.bbox, issues=item.issues) for item in chart.proposals
    )


def image_point(chart: Chart, index: Sequence[int]) -> Point:
    if (
        isinstance(index, (list, tuple))
        and len(index) == 2
        and all(type(value) is int for value in index)
        and 0 <= index[0] < chart.width
        and 0 <= index[1] < chart.height
    ):
        return index[0], index[1]
    raise ValueError("Der Klick liegt außerhalb des Bildes.")


def displayed_image_point(chart: Chart, geometry: Sequence[float]) -> Point | None:
    """Map a click relative to the image element, including its scale-down canvas."""
    if len(geometry) != 4 or not all(
        type(value) in (int, float) and isfinite(value) for value in geometry
    ):
        return None
    x, y, width, height = geometry
    if width <= 0 or height <= 0:
        return None
    scale = min(width / chart.width, height / chart.height, 1)
    drawn_width, drawn_height = chart.width * scale, chart.height * scale
    left, top = (width - drawn_width) / 2, (height - drawn_height) / 2
    if not (left <= x < left + drawn_width and top <= y < top + drawn_height):
        return None
    return (
        min(floor((x - left) / scale), chart.width - 1),
        min(floor((y - top) / scale), chart.height - 1),
    )


def box_from_clicks(chart: Chart, first: Sequence[int], second: Sequence[int]) -> Box:
    x1, y1 = image_point(chart, first)
    x2, y2 = image_point(chart, second)
    return min(x1, x2), min(y1, y2), max(x1, x2) + 1, max(y1, y2) + 1


def edit_annotation(
    entries: tuple[DraftAnnotation, ...],
    index: int | None,
    chart: Chart,
    kind: PatternKind,
    classification: Classification | None,
    coordinates: Sequence[int | float | None],
) -> tuple[DraftAnnotation, ...]:
    if kind not in PATTERN_KINDS or classification not in (
        None,
        "visible",
        "partial",
        "hard_negative",
    ):
        raise ValueError("Ungültige Pattern-Klasse oder Einstufung.")
    if index is not None and not 0 <= index < len(entries):
        raise ValueError("Ungültige Annotationsauswahl.")
    previous = entries[index] if index is not None else None
    if previous is not None and previous.bbox is None and tuple(coordinates) == (None,) * 4:
        bbox = None
    else:
        if len(coordinates) != 4 or any(
            not (type(value) is int or type(value) is float and value.is_integer())
            for value in coordinates
        ):
            raise ValueError("Vier ganzzahlige XYXY-Koordinaten sind erforderlich.")
        left, top, right, bottom = map(int, coordinates)
        bbox = (left, top, right, bottom)
        validate_box(bbox, chart)
    issues = previous.issues if previous is not None and bbox == previous.bbox else ()
    entry = DraftAnnotation(kind, bbox, classification, issues)
    if index is None:
        return (*entries, entry)
    return (*entries[:index], entry, *entries[index + 1 :])


def make_review(
    chart: Chart,
    revision: str,
    decision: Literal["approved", "excluded"],
    reason: str,
    entries: Sequence[DraftAnnotation],
) -> Review:
    annotations = []
    if decision == "approved":
        for item in entries:
            if item.bbox is None or item.classification is None:
                raise ValueError("Mindestens eine Annotation ist noch offen.")
            if item.classification == "hard_negative":
                annotations.append(PatternAnnotation(item.kind, "hard_negative", item.bbox))
            else:
                annotations.append(
                    PatternAnnotation(item.kind, "positive", item.bbox, item.classification)
                )
    review = Review(chart.id, chart.sha256, revision, decision, reason.strip(), tuple(annotations))
    validate_review(review, chart)
    return review
