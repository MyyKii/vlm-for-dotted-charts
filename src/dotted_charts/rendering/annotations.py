"""Derive provisional pattern boxes from the rendered plot and visible markers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from math import ceil, floor, sqrt
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox
from PIL import Image, ImageDraw
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

if TYPE_CHECKING:
    from dotted_charts.data.patterns import Cluster, PatternKind, PatternRegion

Box = tuple[int, int, int, int]
_MIN_CLUSTER_POINTS = 7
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
    marker_visibility: np.ndarray | None,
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
                assert marker_visibility is not None
                center = centers[rows[0]] if len(rows) and marker_visibility[rows[0]] else None
                proposal = _outlier_proposal(center, plot, radius, height, "injected")
                if proposal.bbox is not None:
                    injected_outlier_rows.add(rows[0])
                proposals.append(proposal)
                continue
            if region.kind == "cluster":
                assert marker_visibility is not None
                members = _cluster_members(
                    centers,
                    marker_visibility,
                    rows,
                    plot,
                    radius,
                    events["case_id"].to_numpy(),
                    region.cluster,
                )
                if len(members):
                    left, bottom = centers[members].min(axis=0) - radius
                    right, top = centers[members].max(axis=0) + radius
                    clipped = left < plot.x0 or right > plot.x1 or len(members) < len(rows)
                    box = _png_box(max(left, plot.x0), bottom, min(right, plot.x1), top, height)
                    proposal = AnnotationProposal(
                        "cluster", "injected", box, ("clipped",) if clipped else ()
                    )
                else:
                    issue = (
                        "insufficient_context" if marker_visibility[rows].any() else "out_of_view"
                    )
                    proposal = AnnotationProposal("cluster", "injected", None, (issue,))
                proposals.append(proposal)
                continue
            visible_rows = rows[visible[rows]]
            if region.kind == "batching":
                proposal = _batch_proposal(
                    events,
                    len(rows),
                    visible_rows,
                    centers,
                    distance,
                    radius,
                    plot,
                    height,
                )
            elif region.kind == "temporal_gap":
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
            else:
                raise ValueError(f"unknown injection region kind: {region.kind}")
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


def _cluster_minimum(visible_count: int, plot: Bbox) -> int:
    # Reference density in a square one sixth of the short plot side. Its
    # square root scales the extra points sublinearly, independent of box area.
    reference_area = (min(plot.width, plot.height) / 6) ** 2
    added = ceil(sqrt(visible_count * reference_area / (plot.width * plot.height)))
    return max(_MIN_CLUSTER_POINTS, 6 + added)


def _cluster_members(
    centers: np.ndarray,
    visible: np.ndarray,
    rows: np.ndarray,
    plot: Bbox,
    radius: float,
    cases: np.ndarray,
    cluster: Cluster | None,
) -> np.ndarray:
    """Check a proposed group of moved events in raster space."""
    rows = np.sort(rows[visible[rows]])
    minimum = _cluster_minimum(int(visible.sum()), plot)
    if cluster is not None and cluster.min_points is not None:
        minimum = max(minimum, cluster.min_points)
    if len(rows) < minimum:
        return rows[:0]

    points = centers[rows].copy()
    points[:, 1] = np.rint(points[:, 1])
    distances = cdist(points, points)
    separated = []
    diameter = max(1.0, 2 * radius)
    for index, distance in enumerate(distances):
        if np.all(distance[separated] >= 0.8 * diameter):
            separated.append(index)
    if len(separated) < minimum:
        return rows[:0]

    # A short-link component can survive after a later step moves fringe markers.
    spacing = distances[np.ix_(separated, separated)]
    np.fill_diagonal(spacing, np.inf)
    link = 3 * max(diameter, np.median(spacing.min(axis=1)))
    _, labels = connected_components(distances <= link, directed=False)
    sizes = np.bincount(labels[separated])
    main = sizes.argmax()
    member_mask = labels == main
    count = sizes[main]
    if count < minimum or count < 0.75 * member_mask.sum():
        return rows[:0]
    if cluster is not None and cluster.min_cases is not None:
        if len(set(cases[rows[member_mask]])) < cluster.min_cases:
            return rows[:0]

    group = points[member_mask]
    low, high = group.min(axis=0), group.max(axis=0)
    major, minor = np.linalg.svd(group - group.mean(axis=0), compute_uv=False) / sqrt(len(group))
    if (
        minor < max(diameter / 2, major / 3)
        or (high - low).max() > 0.45 * min(plot.width, plot.height)
        or len(np.unique(group[:, 1])) < 3
    ):
        return rows[:0]

    background = visible.copy()
    background[rows[member_mask]] = False
    other = centers[background].copy()
    other[:, 1] = np.rint(other[:, 1])
    low = np.maximum(low - radius, plot.min)
    high = np.minimum(high + radius, plot.max)
    size = high - low
    area = np.prod(size)
    outer_low = np.maximum(low - size / 2, plot.min)
    outer_high = np.minimum(high + size / 2, plot.max)
    inner_count = ((other >= low) & (other <= high)).all(axis=1).sum()
    outer_count = ((other >= outer_low) & (other <= outer_high)).all(axis=1).sum()
    local_density = (outer_count - inner_count) / (np.prod(outer_high - outer_low) - area)
    if count < 2.5 * area * max(len(other) / (plot.width * plot.height), local_density):
        return rows[:0]
    return rows[member_mask]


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


def _batch_proposal(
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
        return AnnotationProposal("batching", "injected", None, ("out_of_view",))
    x, y = centers[visible_rows].T
    left, right = x.min() - radius, x.max() + radius
    issues: list[_Issue] = []
    if len(visible_rows) < member_count or left < plot.x0 or right > plot.x1:
        issues.append("clipped")
    if events["case_id"].iloc[visible_rows].nunique() < 2:
        return AnnotationProposal("batching", "injected", None, (*issues, "insufficient_context"))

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
    return AnnotationProposal("batching", "injected", box, tuple(issues))


def _png_box(left: float, bottom: float, right: float, top: float, height: int) -> Box | None:
    if left >= right or bottom >= top:
        return None
    return floor(left), floor(height - top), ceil(right), ceil(height - bottom)
