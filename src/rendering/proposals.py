"""Project gap and injection proposals onto an existing chart export for review."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from itertools import pairwise
from math import ceil, floor, sqrt
from pathlib import Path

import pandas as pd

from data.event_logs.config import ACTIVITY_COLUMN, CASE_ID_COLUMN, TIMESTAMP_COLUMN
from data.event_logs.preprocessing import EVENT_ID_COLUMN
from rendering.export import injection_metadata, variant_reference
from rendering.geometry import PixelGeometry, data_to_pixel
from rendering.views import (
    ChartInputs,
    EffectiveView,
    ViewSpec,
    is_event_rendered,
    region_time_bounds,
    select_view,
)

NATURAL_GAP_MIN_DURATION = pd.Timedelta(minutes=30)
NATURAL_GAP_RULE = "natural_temporal_gap_v1"


def _natural_gap_intervals(
    timestamps: pd.Series,
) -> Iterator[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Yield adjacent visible UTC timestamps and their gap duration in nanoseconds."""
    for start, end in pairwise(sorted(timestamps.unique())):
        duration_ns = end.value - start.value
        if duration_ns >= NATURAL_GAP_MIN_DURATION.value:
            yield start, end, duration_ns


def _restore_saved_view(inputs: ChartInputs, record: dict) -> EffectiveView:
    saved = record["view"]
    start, end = saved["requested_time_window_utc"] or (None, None)
    context = saved["context_ns"]
    spec = ViewSpec(
        mode=saved["mode"],
        start_utc=start,
        end_utc=end,
        injection_id=saved["injection_id"],
        region_id=saved["region_id"],
        context=pd.Timedelta(context, unit="ns") if context is not None else None,
        case_ids=saved["case_filter"],
        activities=saved["activity_filter"],
    )
    if saved["case_order_source"] == "modified_fallback":
        inputs = replace(inputs, baseline=None)
    try:
        view = select_view(inputs, spec)
        event_count = len(view.events(record["role"]))
    except ValueError as error:
        raise ValueError(
            f"Cannot reproduce the saved view for {record['chart_id']}: {error}"
        ) from error
    if (
        view.case_order_source != saved["case_order_source"]
        or view.ordered_case_ids != tuple(saved["ordered_case_ids"])
        or tuple(time.isoformat() for time in view.time_bounds)
        != (saved["time_start_utc"], saved["time_end_utc"])
        or event_count != record["counts"]["events"]
    ):
        raise ValueError(f"Cannot reproduce the saved view for {record['chart_id']}")
    return view


def _temporal_gap_box(
    bounds: tuple[pd.Timestamp, pd.Timestamp], view: EffectiveView, geometry: PixelGeometry
) -> tuple[list[float] | None, list[str]]:
    start, end = bounds
    lower, upper = view.time_bounds
    flags = []
    if start < lower or end > upper:
        flags.append("gap_clipped")
    times = view.modified[TIMESTAMP_COLUMN]
    if not times.min() < start:
        flags.append("missing_context_before")
    if not times.max() >= end:
        flags.append("missing_context_after")
    return _gap_box(max(start, lower), min(end, upper), geometry), flags


def _gap_box(start: pd.Timestamp, end: pd.Timestamp, geometry: PixelGeometry) -> list[float] | None:
    if start >= end or not geometry.ordered_case_ids:
        return None
    case = geometry.ordered_case_ids[0]
    left, top, right, bottom = geometry.record["plot_rect_px"]
    x1, _ = data_to_pixel(start, case, geometry)
    x2, _ = data_to_pixel(end, case, geometry)
    x1, x2 = max(left, x1), min(right, x2)
    return [x1, top, x2, bottom] if x1 < x2 else None


def _batching_box(
    events: pd.DataFrame, region: dict, view: EffectiveView, geometry: PixelGeometry, style: dict
) -> tuple[list[float] | None, list[str]]:
    start, end = region_time_bounds(region)
    times = events[TIMESTAMP_COLUMN]
    inside = times.eq(start) if start == end else times.ge(start) & times.lt(end)
    scope = region["case_scope"]
    if scope["type"] == "selected":
        inside &= events[CASE_ID_COLUMN].isin(scope["case_ids"])
    if "activity_scope" in region:
        inside &= events[ACTIVITY_COLUMN].isin(region["activity_scope"])
    targets = events.loc[inside]
    rendered = [
        event_id for event_id in targets.index if is_event_rendered(event_id, view, role="modified")
    ]
    flags = ["filtered_batch_events"] if len(rendered) < len(targets) else []
    if not rendered or style["alpha"] == 0:
        return None, [*flags, "no_visible_markers"]

    positions = [
        data_to_pixel(time, case, geometry)
        for time, case in targets.loc[rendered, [TIMESTAMP_COLUMN, CASE_ID_COLUMN]].itertuples(
            index=False, name=None
        )
    ]
    xs, ys = zip(*positions, strict=True)
    # Scatter size is in points squared, with a circular path and zero edge width.
    radius = sqrt(style["marker_size"]) * style["dpi"] / 144
    left, top, right, bottom = geometry.record["plot_rect_px"]
    return [
        max(left, floor(min(xs) - radius)),
        max(top, floor(min(ys) - radius)),
        min(right, ceil(max(xs) + radius)),
        min(bottom, ceil(max(ys) + radius)),
    ], flags


def chart_proposals(
    record: dict, load_inputs: Callable[[Path], ChartInputs], *, natural_gaps: bool = False
) -> list[dict]:
    """Return original-pixel proposals for an export whose PNG hash was checked."""
    role = record["role"]
    include_injections = role == "modified" and bool(record["injections"])
    if not natural_gaps and not include_injections:
        return []
    source = record["source_variant"]
    inputs = load_inputs(Path(source["directory"]))
    identity, _ = variant_reference(inputs)
    if any(source.get(key) != value for key, value in identity.items()) or record[
        "injections"
    ] != injection_metadata(inputs):
        raise ValueError(f"Source variant differs from the saved export for {record['chart_id']}")
    view = _restore_saved_view(inputs, record)
    geometry = PixelGeometry.from_metadata(record)
    proposals = []
    injected_gaps = []
    indexed = None
    for injection in inputs.manifest["injections"] if include_injections else ():
        injection_id, label = injection["injection_id"], injection["pattern_type"]
        if label not in ("batching", "temporal_gap"):
            continue
        if label == "batching":
            if indexed is None:
                indexed = inputs.modified.set_index(EVENT_ID_COLUMN)
            targets = indexed.loc[injection["selection"]["resolved"]["event_ids"]]
        for region in injection["target_regions"]:
            region_id = region["region_id"]
            if label == "batching":
                box, flags = _batching_box(targets, region, view, geometry, record["style"])
            else:
                bounds = region_time_bounds(region)
                box, flags = _temporal_gap_box(bounds, view, geometry)
                if box is not None:
                    injected_gaps.append(bounds)
            proposals.append(
                {
                    "proposal_id": f"{record['chart_id']}.{injection_id}.{region_id}",
                    "label": label,
                    "bbox_xyxy": box,
                    "injection_id": injection_id,
                    "region_id": region_id,
                    "flags": flags,
                }
            )
    if natural_gaps:
        proposals.extend(_natural_gap_proposals(record, view.events(role), geometry, injected_gaps))
    return proposals


def _natural_gap_proposals(
    record: dict,
    events: pd.DataFrame,
    geometry: PixelGeometry,
    injected_gaps: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> list[dict]:
    if record["style"]["alpha"] == 0:
        return []
    prefix = f"{record['chart_id']}.{NATURAL_GAP_RULE}"
    proposals = []
    for start, end, duration_ns in _natural_gap_intervals(events[TIMESTAMP_COLUMN]):
        if any(start < gap_end and gap_start < end for gap_start, gap_end in injected_gaps):
            continue
        if (box := _gap_box(start, end, geometry)) is not None:
            proposals.append(
                {
                    "proposal_id": f"{prefix}.{start.value}.{end.value}",
                    "label": "temporal_gap",
                    "bbox_xyxy": box,
                    "source": "natural_gap",
                    "start_utc": start.isoformat(),
                    "end_utc": end.isoformat(),
                    "duration_seconds": duration_ns / 1_000_000_000,
                    "flags": [],
                }
            )
    return proposals
