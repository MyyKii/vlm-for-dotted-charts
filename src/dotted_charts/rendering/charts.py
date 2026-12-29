"""Render comparable dotted chart pairs with Matplotlib Agg."""

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from math import ceil, floor

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Affine2D, Bbox
from PIL import Image

from dotted_charts.data.patterns import PatternRegion, case_starts
from dotted_charts.rendering.annotations import AnnotationProposal, _propose_annotations

# A binary-exact conversion from integer pixels to inches also works for odd image sizes.
_DPI = 128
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
) -> tuple[RenderedChart, RenderedChart]:
    """Render two clean PNGs and separate proposals from normalized event tables."""
    if any(type(size) is not int or size <= 0 for size in (style.width, style.height)):
        raise ValueError("width and height must be positive integer pixel dimensions")
    if not np.isfinite(style.marker_diameter_pt) or style.marker_diameter_pt <= 0:
        raise ValueError("marker_diameter_pt must be finite and positive")
    if not 0 < style.alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    starts = case_starts(original)
    if set(starts.index) != set(modified["case_id"]):
        raise ValueError("the chart pair must contain the same cases")
    colors = _activity_colors(original, modified, style.palette)
    origin, end = _time_bounds(original, modified, window)
    span = _elapsed(pd.DatetimeIndex([end]), origin)[0]
    limits = (0.0, span) if span else (-0.5, 0.5)
    threshold = pd.Timedelta(natural_gap_min) if natural_gaps else None
    if threshold is not None and (pd.isna(threshold) or threshold <= pd.Timedelta(0)):
        raise ValueError("natural_gap_min must be a positive duration")

    figure = Figure(figsize=(style.width / _DPI, style.height / _DPI), dpi=_DPI, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    # Text and ticks have fixed point sizes, so their margins need not scale with the canvas.
    # Allow for long fractional-second ticks and for case numbers above five digits.
    left = max(72, 38 + 8 * len(str(len(starts))))
    right, bottom, top = 70, 69, 10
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

    original_x = _elapsed(pd.DatetimeIndex(original["timestamp"]), origin)
    modified_x = _elapsed(pd.DatetimeIndex(modified["timestamp"]), origin)
    case_order = starts.index
    if window is not None:
        visible_cases = set()
        for frame, x in ((original, original_x), (modified, modified_x)):
            pixels = _display_points(ax, x, np.zeros_like(x))[:, 0]
            distance = np.maximum(ax.bbox.x0 - pixels, pixels - ax.bbox.x1)
            visible_cases.update(frame.loc[distance < radius, "case_id"])
        case_order = case_order[case_order.isin(visible_cases)]
    rows = {case_id: number for number, case_id in enumerate(case_order, start=1)}

    ax.set_ylim(*_pad_limits((0.5, max(len(rows), 1) + 0.5), radius + 1, ax.bbox.height))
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
            MaxNLocator(nbins=max(1, plot_width // (2 * right)), min_n_ticks=1)
        )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=1))
    if not rows:
        ax.set_yticks([])

    def render(
        frame: pd.DataFrame, x: np.ndarray, injected: Sequence[PatternRegion]
    ) -> RenderedChart:
        # Keep all event IDs available to annotate regions with members outside the view.
        y = frame["case_id"].map(rows).to_numpy(dtype=float, na_value=np.nan)
        markers = ax.scatter(
            x,
            y,
            c=frame["activity"].map(colors).tolist(),
            marker="o",
            s=style.marker_diameter_pt**2,
            edgecolors="none",
            linewidths=0,
            alpha=style.alpha,
            clip_on=True,
            zorder=3,
        )
        canvas.draw()
        proposals = ()
        if injected or threshold is not None:
            centers = _display_points(ax, x, y)

            def to_pixel_x(times: pd.DatetimeIndex) -> np.ndarray:
                seconds = _elapsed(times, origin)
                return _display_points(ax, seconds, np.zeros_like(seconds))[:, 0]

            proposals = _propose_annotations(
                frame,
                injected,
                centers,
                to_pixel_x,
                ax.bbox,
                radius,
                canvas.get_width_height()[1],
                threshold,
                lambda row: _marker_has_ink(markers, row, centers[row], radius, ax.bbox),
            )
        with BytesIO() as output:
            Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB").save(
                output, format="PNG"
            )
            png = output.getvalue()
        markers.remove()
        return RenderedChart(png, proposals)

    return render(original, original_x, ()), render(modified, modified_x, regions)


def _marker_has_ink(
    markers: PathCollection, row: int, center: np.ndarray, radius: float, plot: Bbox
) -> bool:
    # Let Agg quantize the same marker and clip on a transparent tile at the original pixel phase.
    x, y = center
    left, bottom = floor(x - radius), floor(y - radius)
    width, height = ceil(x + radius) - left, ceil(y + radius) - bottom
    tile = RendererAgg(width, height, markers.get_figure().dpi)
    marker = copy(markers)
    marker.stale_callback = None
    marker.set_offsets(markers.get_offsets()[[row]])
    colors = markers.get_facecolors()
    marker.set_facecolor(colors[row % len(colors)])
    marker.set_offset_transform(
        markers.get_offset_transform() + Affine2D().translate(-left, -bottom)
    )
    marker.set_clip_box(plot.translated(-left, -bottom))
    marker.draw(tile)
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
