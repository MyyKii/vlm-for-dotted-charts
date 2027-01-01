"""Render comparable dotted chart pairs with Matplotlib Agg."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import groupby, pairwise
from math import ceil, floor, isfinite, sqrt
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from matplotlib import colormaps, rcParams
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Affine2D, Bbox, IdentityTransform
from PIL import Image
from scipy.spatial import cKDTree

from dotted_charts.data.event_logs import case_starts
from dotted_charts.data.workload import (
    WorkloadCriteria,
    WorkloadEvidence,
    WorkloadTransition,
    case_runs,
    first_event_rows,
    workload_evidence,
    workload_transition,
)
from dotted_charts.rendering.annotations import (
    AnnotationProposal,
    _detected_proposals,
    _injected_proposals,
    _png_box,
)

if TYPE_CHECKING:
    from dotted_charts.data.patterns import PatternRegion

# A binary-exact conversion from integer pixels to inches also works for odd image sizes.
_DPI = 128
_RIGHT_MARGIN = 70
_NATURAL_OUTLIER_MIN_PLOT_FRACTION = 0.05
_TICKS_PER_SECOND = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}


@dataclass(frozen=True)
class ChartStyle:
    width: int = 2400
    height: int = 1200
    marker_diameter_pt: float = 3.0
    alpha: float = 0.8
    palette: Sequence[str] | None = None


@dataclass(frozen=True)
class RenderedChart:
    png: bytes
    proposals: tuple[AnnotationProposal, ...]


def render_chart_pair(
    original: pd.DataFrame,
    modified: pd.DataFrame,
    *,
    regions: Sequence[PatternRegion] = (),
    window: tuple[str | pd.Timestamp, str | pd.Timestamp] | None = None,
    style: ChartStyle = ChartStyle(),
    natural_gaps: bool = False,
    natural_gap_min: str | pd.Timedelta = "30min",
    natural_outlier_min_distance_ratio: float | None = None,
    natural_workload_changes: bool = False,
    workload_criteria: WorkloadCriteria = WorkloadCriteria(),
    source_case_order: Sequence[str] | None = None,
) -> tuple[RenderedChart, RenderedChart]:
    """Render two clean PNGs and separate proposals from normalized event tables."""
    if not 0 < style.alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if type(natural_workload_changes) is not bool:
        raise ValueError("natural_workload_changes must be a boolean")
    ax, origin, rows, radius = _setup_pair_axes(original, modified, window, style)
    canvas = ax.get_figure().canvas
    renderer = canvas.get_renderer()
    colors = _activity_colors(original, modified, style.palette)
    threshold = pd.Timedelta(natural_gap_min) if natural_gaps else None
    if threshold is not None and (pd.isna(threshold) or threshold <= pd.Timedelta(0)):
        raise ValueError("natural_gap_min must be a positive duration")
    ratio = natural_outlier_min_distance_ratio
    if ratio is not None and not (type(ratio) in (int, float) and isfinite(ratio) and ratio > 1):
        raise ValueError("natural_outlier_min_distance_ratio must be finite and greater than 1")

    ax.set_xlabel("UTC", fontsize=8)
    ax.set_ylabel("Case", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5 if style.width >= 600 else 3))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda tick, _: _utc_tick(origin, tick)))
    low, high = ax.get_xlim()
    tick_labels = [
        label.get_window_extent(renderer)
        for label in ax.get_xticklabels()
        if low <= label.get_position()[0] <= high
    ]
    if any(first.x1 >= second.x0 for first, second in pairwise(tick_labels)):
        # Keep the usual ticks unless long timestamps collide on a narrow chart.
        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=max(1, round(ax.bbox.width) // (2 * _RIGHT_MARGIN)), min_n_ticks=1)
        )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=1))
    if not rows:
        ax.set_yticks([])

    def render(frame: pd.DataFrame, injected: Sequence[PatternRegion]) -> RenderedChart:
        # Keep all event IDs available to annotate regions with members outside the view.
        x = _elapsed(pd.DatetimeIndex(frame["timestamp"]), origin)
        y = frame["case_id"].map(rows).to_numpy(dtype=float, na_value=np.nan)
        centers = _display_points(ax, x, y)
        marker_visibility = None
        if ratio is not None or any(region.kind in ("cluster", "outlier") for region in injected):
            marker_visibility = _visible_markers(centers, ax.bbox, radius, style.alpha)
        raster_centers = centers.copy()
        raster_centers[:, 1] = np.rint(centers[:, 1])
        markers = ax.scatter(
            raster_centers[:, 0],
            raster_centers[:, 1],
            c=frame["activity"].map(colors).tolist(),
            marker="o",
            s=style.marker_diameter_pt**2,
            edgecolors="none",
            linewidths=0,
            alpha=style.alpha,
            clip_on=True,
            transform=IdentityTransform(),
            zorder=3,
        )
        canvas.draw()

        def to_pixel_x(times: pd.DatetimeIndex) -> np.ndarray:
            seconds = _elapsed(times, origin)
            return _display_points(ax, seconds, np.zeros_like(seconds))[:, 0]

        proposals = ()
        ordinary = tuple(region for region in injected if region.kind != "workload_change")
        height = canvas.get_width_height()[1]
        if ordinary:
            proposals = _injected_proposals(
                frame,
                ordinary,
                raster_centers,
                to_pixel_x,
                ax.bbox,
                radius,
                height,
                marker_visibility,
            )
        confirmed = [
            region
            for region, proposal in zip(ordinary, proposals, strict=True)
            if proposal.bbox is not None
        ]
        workload = tuple(region for region in injected if region.kind == "workload_change")
        detected_workload = ()
        if workload or natural_workload_changes:
            order = source_case_order
            if order is None:
                order = case_starts(original).index
            injected_workload, detected_workload = _workload_proposals(
                frame,
                raster_centers,
                case_runs(set(frame["case_id"]), order),
                workload,
                natural_workload_changes,
                ax,
                radius,
                style,
                workload_criteria,
            )
            proposals += injected_workload
        natural_rows = []
        if ratio is not None:
            visible_rows = np.flatnonzero(marker_visibility)
            clearance = _NATURAL_OUTLIER_MIN_PLOT_FRACTION * min(ax.bbox.width, ax.bbox.height)
            natural_rows = _natural_outlier_rows(
                centers, visible_rows, 2 * radius, ratio, clearance
            )
        if threshold is not None or natural_rows:
            proposals += _detected_proposals(
                frame,
                confirmed,
                raster_centers,
                to_pixel_x,
                ax.bbox,
                radius,
                height,
                threshold,
                natural_rows,
            )
        proposals += detected_workload
        with BytesIO() as output:
            Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB").save(
                output, format="PNG"
            )
            png = output.getvalue()
        markers.remove()
        return RenderedChart(png, proposals)

    left = render(original, ())
    if original is modified and not regions:
        return left, left
    return left, render(modified, regions)


def _visible_workload(
    points: np.ndarray,
    transition: WorkloadTransition,
    criteria: WorkloadCriteria,
    ax: Axes,
    radius: float,
    style: ChartStyle,
) -> bool:
    size, index = criteria.window_size, transition.index
    points = points[index - size : index + size].copy()
    points[:, 1] = np.rint(points[:, 1])
    if not _visible_markers(points, ax.bbox, radius, style.alpha).all():
        return False
    x = np.clip(points[:, 0], ax.bbox.x0, ax.bbox.x1)
    if len(np.unique(np.column_stack((np.floor(x), points[:, 1])), axis=0)) != len(points):
        return False
    for window in (slice(0, size), slice(size, None)):
        if (
            np.ptp(x[window]) < 2 * radius * criteria.min_horizontal_diameters
            or np.ptp(points[window, 1]) < 2 * radius * criteria.min_vertical_diameters
        ):
            return False
    sx, sy = ax.transData.get_affine().get_matrix().diagonal()[:2]
    angles = np.degrees(
        np.arctan2(sy * np.array([transition.before.rate, transition.after.rate]), sx)
    )
    return abs(angles[1] - angles[0]) >= criteria.min_angle_difference_deg


def _workload_proposals(
    frame: pd.DataFrame,
    centers: np.ndarray,
    runs: Iterable[tuple[str, ...]],
    injected: Sequence[PatternRegion],
    natural: bool,
    ax: Axes,
    radius: float,
    style: ChartStyle,
    criteria: WorkloadCriteria,
) -> tuple[tuple[AnnotationProposal, ...], tuple[AnnotationProposal, ...]]:
    injected_proposals = []
    detected_proposals = []
    natural_runs = []
    by_first = {region.event_ids[0]: region for region in injected}
    minimum_size = min(
        [criteria.window_size]
        + [(region.workload_criteria or criteria).window_size for region in injected]
    )
    runs = tuple(run for run in runs if len(run) >= 2 * minimum_size)
    case_order = [case for run in runs for case in run]
    rows_by_case = dict(zip(case_order, first_event_rows(frame, case_order), strict=True))

    def proposal(
        points: np.ndarray, index: int, window_size: int, origin: Literal["natural", "injected"]
    ) -> AnnotationProposal:
        members = points[index - window_size : index + window_size]
        left, bottom = members.min(axis=0) - radius
        right, top = members.max(axis=0) + radius
        box = _png_box(
            max(left, ax.bbox.x0),
            max(bottom, ax.bbox.y0),
            min(right, ax.bbox.x1),
            min(top, ax.bbox.y1),
            style.height,
        )
        clipped = left < ax.bbox.x0 or right > ax.bbox.x1
        return AnnotationProposal("workload_change", origin, box, ("clipped",) if clipped else ())

    for run in runs:
        rows = [rows_by_case[case] for case in run]
        starts = pd.DatetimeIndex(frame["timestamp"].iloc[rows])
        ids = frame["event_id"].iloc[rows].tolist()
        points = centers[rows]
        # An injected transition can use a different explicit criterion in a direct render.
        injected_at = {
            first + len(region.event_ids) // 2: region
            for first, event in enumerate(ids)
            if (region := by_first.get(event)) is not None
        }

        confirmed = set()
        for index, region in injected_at.items():
            settings = region.workload_criteria or criteria
            width = settings.window_size
            change = workload_transition(starts, index, settings)
            if (
                change
                and _visible_workload(points, change, settings, ax, radius, style)
                and change.direction == region.workload_direction
                and tuple(ids[index - width : index + width]) == region.event_ids
            ):
                confirmed.add((index, change.direction))
                injected_proposals.append(proposal(points, index, width, "injected"))
        if natural:
            natural_runs.append((starts, points, confirmed))

    size = criteria.window_size
    for starts, points, confirmed in natural_runs:

        def finish_group(valid: list[WorkloadEvidence], claimed: bool) -> None:
            if valid and not claimed:
                best = min(
                    (item.transition for item in valid),
                    key=lambda change: (
                        change.kink_distance(starts, size),
                        -change.ratio,
                        change.before.residual + change.after.residual,
                        change.index,
                    ),
                )
                detected_proposals.append(proposal(points, best.index, size, "natural"))

        evidence = (
            workload_evidence(starts, index, criteria)
            for index in range(size, len(starts) - size + 1)
        )
        for direction, group in groupby(evidence, lambda item: item and item.transition.direction):
            if direction is None:
                continue
            valid: list[WorkloadEvidence] = []
            claimed = False
            intermediate_at = -1

            for item in group:
                assert item is not None
                change = item.transition
                # A continuous strong inner contrast does not establish a separate regime.
                if item.inner.ratio(direction) < criteria.min_rate_ratio:
                    intermediate_at = change.index
                visible = item.is_valid(criteria) and _visible_workload(
                    points, change, criteria, ax, radius, style
                )
                if visible and any(
                    left.transition.index < intermediate_at
                    and item.follows_intermediate_regime(left, criteria)
                    for left in valid
                ):
                    finish_group(valid, claimed)
                    valid.clear()
                    claimed = False
                if visible:
                    valid.append(item)
                claimed |= (change.index, direction) in confirmed
            finish_group(valid, claimed)
    return tuple(injected_proposals), tuple(detected_proposals)


def _outlier_reference(distances: np.ndarray, diameter: float) -> float:
    return max(diameter, float(np.percentile(distances, 95)))


def _natural_outlier_rows(
    centers: np.ndarray, visible_rows: np.ndarray, diameter: float, ratio: float, clearance: float
) -> list[int]:
    if len(visible_rows) < 2:
        return []
    points = centers[visible_rows]
    distances, neighbors = cKDTree(points).query(points, k=3)
    nearest = distances[:, 1]
    candidates = np.flatnonzero(nearest >= max(ratio * diameter, clearance))
    if len(points) == 2:
        return visible_rows[candidates].tolist()
    indices = np.arange(len(points))
    # Coincident points can precede the query point at distance zero.
    nearest_other = np.where(neighbors[:, 0] == indices, neighbors[:, 1], neighbors[:, 0])
    outliers = []
    for candidate in candidates:
        background = indices != candidate
        # If the removed point was a nearest neighbor, its runner-up takes over.
        background_distances = np.where(nearest_other == candidate, distances[:, 2], nearest)[
            background
        ]
        # Candidates already meet the plot clearance, so only check the relative bound here.
        if nearest[candidate] >= ratio * _outlier_reference(background_distances, diameter):
            outliers.append(int(visible_rows[candidate]))
    return outliers


def _setup_pair_axes(
    original: pd.DataFrame,
    modified: pd.DataFrame,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp] | None,
    style: ChartStyle,
) -> tuple[Axes, pd.Timestamp, dict[str, int], float]:
    if any(type(size) is not int or size <= 0 for size in (style.width, style.height)):
        raise ValueError("width and height must be positive integer pixel dimensions")
    if not np.isfinite(style.marker_diameter_pt) or style.marker_diameter_pt <= 0:
        raise ValueError("marker_diameter_pt must be finite and positive")
    starts = case_starts(original)
    if set(starts.index) != set(modified["case_id"]):
        raise ValueError("the chart pair must contain the same cases")
    origin, end = _time_bounds(original, modified, window)
    span = _elapsed(pd.DatetimeIndex([end]), origin)[0]
    limits = (0.0, span) if span else (-0.5, 0.5)
    figure = Figure(figsize=(style.width / _DPI, style.height / _DPI), dpi=_DPI, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    # Text and ticks have fixed point sizes, so their margins need not scale with the canvas.
    # Allow for long fractional-second ticks and for case numbers above five digits.
    left = max(72, 38 + 8 * len(str(len(starts))))
    right, bottom, top = _RIGHT_MARGIN, 69, 10
    plot_width, plot_height = style.width - left - right, style.height - bottom - top
    renderer = canvas.get_renderer()
    radius = renderer.points_to_pixels(style.marker_diameter_pt) / 2
    if 2 * (radius + 1) >= min(plot_width, plot_height):
        raise ValueError(
            "axis labels and marker diameter leave no usable plot area at this resolution"
        )
    ax = figure.add_axes(
        (
            left / style.width,
            bottom / style.height,
            plot_width / style.width,
            plot_height / style.height,
        ),
        facecolor="white",
    )
    ax.set_xlim(*(_pad_limits(limits, radius + 1, ax.bbox.width) if window is None else limits))

    case_order = starts.index
    if window is not None:
        visible_cases = set()
        for frame in (original, modified):
            x = _elapsed(pd.DatetimeIndex(frame["timestamp"]), origin)
            centers = _display_points(ax, x, np.zeros_like(x))
            # Case rows have vertical padding and share the same raster pixel phase.
            centers[:, 1] = (ax.bbox.y0 + ax.bbox.y1) / 2
            visible_cases.update(
                frame.loc[_visible_markers(centers, ax.bbox, radius, style.alpha), "case_id"]
            )
        case_order = case_order[case_order.isin(visible_cases)]
    rows = {case_id: number for number, case_id in enumerate(case_order, start=1)}

    ax.set_ylim(*_pad_limits((0.5, max(len(rows), 1) + 0.5), radius + 1, ax.bbox.height))
    return ax, origin, rows, radius


def _visible_markers(centers: np.ndarray, plot: Bbox, radius: float, alpha: float) -> np.ndarray:
    x = centers[:, 0]
    distance = np.maximum(plot.x0 - x, x - plot.x1)
    visible = np.isfinite(centers[:, 1]) & (distance < radius)
    # A full pixel is guaranteed only when the disk covers its farthest corner
    # and the full-coverage alpha can be represented in the 8-bit raster.
    needs_raster = (distance >= -radius) | (radius < sqrt(2)) | (alpha < 1 / 255)
    for row in np.flatnonzero(visible & needs_raster):
        visible[row] = _marker_has_ink(centers[row], radius, plot, alpha)
    return visible


def _marker_has_ink(center: np.ndarray, radius: float, plot: Bbox, alpha: float) -> bool:
    # Use the same whole-pixel y phase as the scatter, independent of the case row.
    x, y = center
    y = np.rint(y)
    left, bottom = floor(x - radius), floor(y - radius)
    tile = RendererAgg(ceil(x + radius) - left, ceil(y + radius) - bottom, _DPI)
    gc = tile.new_gc()
    gc.set_clip_rectangle(plot.translated(-left, -bottom))
    gc.set_linewidth(0)
    gc.set_antialiased(rcParams["patch.antialiased"])
    transform = Affine2D().scale(radius).translate(x - left, y - bottom)
    tile.draw_path(gc, Path.unit_circle(), transform, (0, 0, 0, alpha))
    return bool(np.asarray(tile.buffer_rgba())[..., 3].any())


def _display_points(ax: Axes, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    points = ax.transData.transform(np.column_stack((x, y)))
    # The affine transform can round an exact window endpoint a fraction of a pixel outside.
    for limit, edge in zip(ax.get_xlim(), (ax.bbox.x0, ax.bbox.x1), strict=True):
        points[x == limit, 0] = edge
    return points


def _activity_colors(
    original: pd.DataFrame, modified: pd.DataFrame, palette: Sequence[str] | None
) -> dict[str, tuple[float, float, float]]:
    activities = sorted(set(original["activity"]) | set(modified["activity"]))
    if palette is None:
        source = (
            colormaps["tab20"].colors
            if len(activities) <= 20
            else colormaps["turbo"](np.linspace(0, 1, num=len(activities)))
        )
    else:
        source = palette
    colors = [to_rgb(color) for color in source[: len(activities)]]
    if len(colors) < len(activities):
        raise ValueError("palette must provide a color for each activity")
    if palette is not None and len(activities) <= 256 and len(set(colors)) < len(activities):
        raise ValueError("palette must provide a distinct color for each activity")
    return dict(zip(activities, colors, strict=True))


def _time_bounds(
    original: pd.DataFrame,
    modified: pd.DataFrame,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp] | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if window is None:
        if original.empty:
            raise ValueError("an empty chart pair requires an explicit time window")
        return (
            min(original["timestamp"].min(), modified["timestamp"].min()),
            max(original["timestamp"].max(), modified["timestamp"].max()),
        )
    start, end = (pd.Timestamp(value) for value in window)
    if start.tzinfo is None or end.tzinfo is None or start >= end:
        raise ValueError("window must contain two increasing timezone-aware timestamps")
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def _pad_limits(limits: tuple[float, float], margin: float, pixels: float) -> tuple[float, float]:
    low, high = limits
    pad = (high - low) * margin / (pixels - 2 * margin)
    return low - pad, high + pad


def _elapsed(times: pd.DatetimeIndex, origin: pd.Timestamp) -> np.ndarray:
    # Subtract whole seconds before casting to float to retain submicrosecond differences.
    scale = _TICKS_PER_SECOND[times.unit]
    seconds, fraction = np.divmod(times.asi8, scale)
    origin_scale = _TICKS_PER_SECOND[origin.unit]
    origin_second, origin_fraction = divmod(int(origin.asm8.view("i8")), origin_scale)
    return (seconds - origin_second) + (fraction / scale - origin_fraction / origin_scale)


def _utc_tick(origin: pd.Timestamp, elapsed: float) -> str:
    scale = _TICKS_PER_SECOND[origin.unit]
    second, fraction = divmod(int(origin.asm8.view("i8")), scale)
    tick_seconds, ns = divmod(round((elapsed + fraction / scale) * 1_000_000_000), 1_000_000_000)
    stamp = pd.Timestamp(second + tick_seconds, unit="s", tz="UTC")
    suffix = f".{ns:09d}".rstrip("0") if ns else ""
    return stamp.strftime("%Y-%m-%d\n%H:%M:%S") + suffix
