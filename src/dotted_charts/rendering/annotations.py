"""Derive provisional pattern boxes from the rendered plot and visible markers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from math import ceil, floor
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from dotted_charts.data.patterns import PatternKind, PatternRegion

Box = tuple[int, int, int, int]
_Issue = Literal["clipped", "out_of_view", "insufficient_context"]
_OVERLAY_COLORS = {
    "temporal_gap": "#d73027",
    "batching": "#542788",
    "cluster": "#008837",
    "outlier": "#0571b0",
}


@dataclass(frozen=True)
class AnnotationProposal:
    kind: PatternKind
    origin: Literal["injected", "natural"]
    bbox: Box | None
    issues: tuple[_Issue, ...] = ()


class _OverlayBox(Protocol):
    @property
    def kind(self) -> PatternKind: ...

    @property
    def bbox(self) -> Box | None: ...


def draw_overlay(
    png: bytes,
    proposals: Sequence[_OverlayBox],
    *,
    selected: int | None = None,
    corner: tuple[int, int] | None = None,
) -> bytes:
    """Draw proposal boxes on a copy of the clean image for inspection."""
    with Image.open(BytesIO(png)) as image, BytesIO() as output:
        overlay = image.convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for proposal in proposals:
            if proposal.bbox is not None:
                left, top, right, bottom = proposal.bbox
                color = _OVERLAY_COLORS[proposal.kind]
                draw.rectangle((left, top, right - 1, bottom - 1), outline=color, width=2)
        if selected is not None and (box := proposals[selected].bbox) is not None:
            left, top, right, bottom = box
            outline = (left, top, right - 1, bottom - 1)
            draw.rectangle(outline, outline="white", width=5)
            draw.rectangle(outline, outline="black", width=2)
        if corner is not None:
            x, y = corner
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="black", outline="white", width=2)
        overlay.save(output, format="PNG")
        return output.getvalue()


def _propose_annotations(
    events: pd.DataFrame,
    regions: Sequence[PatternRegion],
    centers: np.ndarray,
    to_pixel_x: Callable[[pd.DatetimeIndex], np.ndarray],
    plot: Bbox,
    radius: float,
    height: int,
    natural_gap_min: pd.Timedelta | None,
    visible_outliers: np.ndarray | None,
    natural_outlier_rows: Sequence[int],
) -> tuple[AnnotationProposal, ...]:
    x = centers[:, 0]
    proposals = []
    visible_injected_gaps = []
    injected_outlier_rows = set()
    if regions:
        # Case rows leave room for the full marker height. Only the time window cuts circles.
        distance = np.maximum(0, np.maximum(plot.x0 - x, x - plot.x1))
        visible = distance < radius
        event_index = pd.Index(events["event_id"])
        for region in regions:
            rows = event_index.get_indexer(region.event_ids)
            if (rows < 0).any():
                raise ValueError(
                    "a pattern region references event IDs absent from the modified chart"
                )
            if region.kind == "outlier":
                assert visible_outliers is not None
                center = centers[rows[0]] if len(rows) and visible_outliers[rows[0]] else None
                proposal = _outlier_proposal(center, plot, radius, height, "injected")
                if proposal.bbox is not None:
                    injected_outlier_rows.add(rows[0])
                proposals.append(proposal)
                continue
            visible_rows = rows[visible[rows]]
            if region.kind != "temporal_gap":
                proposal = _marker_proposal(
                    region.kind,
                    events,
                    len(rows),
                    visible_rows,
                    centers,
                    distance,
                    radius,
                    plot,
                    height,
                )
            else:
                flank_times = events["timestamp"].iloc[visible_rows]
                left, right = to_pixel_x(pd.DatetimeIndex([region.start, region.end]))
                proposal = _gap_proposal(
                    left,
                    right,
                    plot,
                    height,
                    "injected",
                    bool((flank_times < region.start).any()),
                    bool((flank_times >= region.end).any()),
                )
                if natural_gap_min is not None and proposal.bbox is not None:
                    visible_injected_gaps.append(region)
            proposals.append(proposal)

    if natural_gap_min is not None:
        visible_times = pd.DatetimeIndex(
            events.loc[(x >= plot.x0) & (x <= plot.x1), "timestamp"].unique()
        ).sort_values()
        ns_per_tick = pd.Timedelta(1, unit=visible_times.unit).value
        min_ns = (
            int(natural_gap_min.asm8.view("i8")) * pd.Timedelta(1, unit=natural_gap_min.unit).value
        )
        for index, (before, after) in enumerate(pairwise(visible_times.asi8)):
            if (int(after) - int(before)) * ns_per_tick < min_ns:
                continue
            neighbors = visible_times[index : index + 2]
            start, end = neighbors
            if any(start < gap.end and gap.start < end for gap in visible_injected_gaps):
                continue
            left, right = to_pixel_x(neighbors)
            proposals.append(_gap_proposal(left, right, plot, height, "natural", True, True))
    proposals.extend(
        _outlier_proposal(centers[row], plot, radius, height, "natural")
        for row in natural_outlier_rows
        if row not in injected_outlier_rows
    )
    return tuple(proposals)


def _outlier_proposal(
    center: np.ndarray | None,
    plot: Bbox,
    radius: float,
    height: int,
    origin: Literal["injected", "natural"],
) -> AnnotationProposal:
    if center is None:
        return AnnotationProposal("outlier", origin, None, ("out_of_view",))
    x, y = center
    box = _png_box(
        max(x - 2 * radius, plot.x0),
        max(y - 2 * radius, plot.y0),
        min(x + 2 * radius, plot.x1),
        min(y + 2 * radius, plot.y1),
        height,
    )
    clipped = x - radius < plot.x0 or x + radius > plot.x1
    return AnnotationProposal("outlier", origin, box, ("clipped",) if clipped else ())


def _gap_proposal(
    left: float,
    right: float,
    plot: Bbox,
    height: int,
    origin: Literal["injected", "natural"],
    before: bool,
    after: bool,
) -> AnnotationProposal:
    if right <= plot.x0 or left >= plot.x1:
        return AnnotationProposal("temporal_gap", origin, None, ("out_of_view",))
    issues: list[_Issue] = []
    if left < plot.x0 or right > plot.x1:
        issues.append("clipped")
    left, right = max(left, plot.x0), min(right, plot.x1)
    resolvable = right - left >= 1
    if not (before and after and resolvable):
        issues.append("insufficient_context")
    box = (
        _png_box(left, plot.y0, right, plot.y1, height)
        if resolvable and (before or after)
        else None
    )
    return AnnotationProposal("temporal_gap", origin, box, tuple(issues))


def _marker_proposal(
    kind: PatternKind,
    events: pd.DataFrame,
    member_count: int,
    visible_rows: np.ndarray,
    centers: np.ndarray,
    distance: np.ndarray,
    radius: float,
    plot: Bbox,
    height: int,
) -> AnnotationProposal:
    if not len(visible_rows):
        return AnnotationProposal(kind, "injected", None, ("out_of_view",))
    x, y = centers[visible_rows].T
    left, right = x.min() - radius, x.max() + radius
    issues: list[_Issue] = []
    if len(visible_rows) < member_count or left < plot.x0 or right > plot.x1:
        issues.append("clipped")
    visible_cases = events["case_id"].iloc[visible_rows]
    if (
        kind == "batching"
        and visible_cases.nunique() < 2
        or kind == "cluster"
        and (visible_cases.value_counts() >= 2).sum() < 3
    ):
        return AnnotationProposal(kind, "injected", None, (*issues, "insufficient_context"))

    # When a center lies outside the plot, the visible cap is shorter than the full circle.
    half_height = np.sqrt(radius**2 - distance[visible_rows] ** 2)
    box = _png_box(
        max(left, plot.x0),
        (y - half_height).min(),
        min(right, plot.x1),
        (y + half_height).max(),
        height,
    )
    if box is None:
        issues.append("insufficient_context")
    return AnnotationProposal(kind, "injected", box, tuple(issues))


def _png_box(left: float, bottom: float, right: float, top: float, height: int) -> Box | None:
    if left >= right or bottom >= top:
        return None
    return floor(left), floor(height - top), ceil(right), ceil(height - bottom)
