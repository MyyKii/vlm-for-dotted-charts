"""Inject ordered time patterns into the normalized event table."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from math import ceil, isfinite
from typing import Literal, get_args

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.transforms import Bbox
from scipy.spatial import cKDTree

from dotted_charts.data.event_logs import case_starts
from dotted_charts.data.workload import (
    Direction,
    WorkloadCriteria,
    WorkloadTransition,
    arrival_transition,
    case_runs,
    first_event_rows,
    has_arrival_contrast,
    workload_transition,
)
from dotted_charts.rendering.annotations import _cluster_members, _cluster_minimum
from dotted_charts.rendering.charts import (
    ChartStyle,
    _display_points,
    _elapsed,
    _outlier_reference,
    _setup_pair_axes,
    _visible_markers,
    _visible_workload,
)

_UNITS = ("s", "ms", "us", "ns")
_MAX_TICK = np.iinfo(np.int64).max
TimeWindow = tuple[str | pd.Timestamp, str | pd.Timestamp]
PatternKind = Literal["temporal_gap", "batching", "cluster", "outlier", "workload_change"]
PATTERN_KINDS = get_args(PatternKind)


@dataclass(frozen=True)
class TemporalGap:
    duration: str | pd.Timedelta
    cutoff: str | pd.Timestamp | None = None
    injection_window: TimeWindow | None = None


@dataclass(frozen=True)
class Batching:
    size: int
    min_size: int
    jitter: str | pd.Timedelta = "0s"
    center: str | pd.Timestamp | None = None
    max_shift: str | pd.Timedelta | None = None
    injection_window: TimeWindow | None = None


@dataclass(frozen=True)
class Outlier:
    min_distance_ratio: float
    offset: str | pd.Timedelta
    injection_window: TimeWindow | None = None


@dataclass(frozen=True)
class Cluster:
    """Construct a compact point cloud in the visible chart."""

    min_points: int | None = None
    min_cases: int | None = None


@dataclass(frozen=True)
class WorkloadChange:
    direction: Direction
    start_index: int | None = None
    end_index: int | None = None
    length: int | None = None
    rate_factor: float | None = None
    rate_factor_range: tuple[float, float] = (2.5, 5.0)

    def __post_init__(self) -> None:
        if self.direction not in ("increase", "decrease"):
            raise ValueError("workload direction must be increase or decrease")
        for field in ("start_index", "end_index", "length"):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"workload {field} must be a positive integer")
        if self.end_index is not None and self.length is not None:
            raise ValueError("workload accepts end_index or length")
        bounds = self.rate_factor_range
        if (
            not isinstance(bounds, (tuple, list))
            or len(bounds) != 2
            or any(
                type(factor) not in (int, float) or not isfinite(factor) or factor <= 1
                for factor in bounds
            )
            or bounds[0] > bounds[1]
        ):
            raise ValueError(
                "workload rate_factor_range needs two ordered factors greater than one"
            )
        if self.rate_factor is not None and (
            type(self.rate_factor) not in (int, float)
            or not isfinite(self.rate_factor)
            or self.rate_factor <= 1
        ):
            raise ValueError("workload rate_factor must be finite and greater than one")


InjectionStep = TemporalGap | Batching | Cluster | Outlier | WorkloadChange


@dataclass(frozen=True)
class AppliedInjection:
    parameters: InjectionStep
    moved_count: int
    event_row: int | None = None
    target: pd.Timestamp | None = None
    placement: Literal["internal", "fallback"] | None = None
    cluster_moves: tuple[tuple[int, pd.Timestamp], ...] = ()
    workload_unit: str | None = None
    workload_transitions: tuple[WorkloadTransition | None, ...] = ()


@dataclass(frozen=True)
class PatternRegion:
    kind: PatternKind
    start: pd.Timestamp
    end: pd.Timestamp
    event_ids: tuple[str, ...]
    steps: tuple[int, ...]
    cluster: Cluster | None = None
    workload_criteria: WorkloadCriteria | None = None
    workload_direction: Direction | None = None


@dataclass(frozen=True)
class InvalidatedPattern:
    step: int
    reason: str


@dataclass(frozen=True)
class InjectionResult:
    original: pd.DataFrame
    modified: pd.DataFrame
    regions: tuple[PatternRegion, ...]
    effective_recipe: tuple[AppliedInjection, ...]
    selected_case_ids: tuple[str, ...]
    seed: int
    invalidated: tuple[InvalidatedPattern, ...]
    case_start_window: tuple[pd.Timestamp, pd.Timestamp] | None = None
    case_event_window: tuple[pd.Timestamp, pd.Timestamp] | None = None


@dataclass
class _Gap:
    start: int
    end: int


@dataclass
class _Batch:
    before: dict[int, int]
    min_size: int
    jitter: int


@dataclass
class _Outlier:
    row: int
    before: int
    min_distance_ratio: float


@dataclass(frozen=True)
class _Cluster:
    rows: np.ndarray
    parameters: Cluster


def inject_patterns(
    events: pd.DataFrame,
    recipe: Sequence[InjectionStep],
    *,
    seed: int,
    case_ids: Sequence[str] | None = None,
    case_count: int | None = None,
    case_start_window: TimeWindow | None = None,
    case_event_window: TimeWindow | None = None,
    window: TimeWindow | None = None,
    style: ChartStyle = ChartStyle(),
    workload_criteria: WorkloadCriteria = WorkloadCriteria(),
) -> InjectionResult:
    """Apply a recipe to complete cases from a Module 1 event table."""
    rng = np.random.default_rng(seed)
    workload = tuple(step for step in recipe if isinstance(step, WorkloadChange))
    if workload and len(workload) != len(recipe):
        raise ValueError("workload_change requires a separate recipe")
    start_window = _utc_window(case_start_window, "case_start_window")
    event_window = _utc_window(case_event_window, "case_event_window")
    selected = _select_cases(
        events,
        case_ids,
        case_count,
        start_window,
        event_window,
        rng.spawn(1)[0],
        contiguous=bool(workload),
    )
    original = events.loc[events["case_id"].isin(selected)].copy()
    modified = original.copy()
    if not recipe:
        return InjectionResult(
            original, modified, (), (), selected, seed, (), start_window, event_window
        )
    if workload:
        runs = tuple(case_runs(set(selected), case_starts(events).index))
        if len(runs) != 1:
            raise ValueError("workload_change requires a contiguous case selection")
        regions, applied, invalidated = _inject_workload_recipe(
            original,
            modified,
            runs[0],
            workload,
            rng,
            _utc_window(window, "Chart window"),
            style,
            workload_criteria,
        )
        return InjectionResult(
            original,
            modified,
            regions,
            applied,
            selected,
            seed,
            invalidated,
            start_window,
            event_window,
        )

    steps, unit = _prepare_recipe(recipe, original["timestamp"].dt.unit)
    needs_geometry = any(isinstance(step, (Cluster, Outlier)) for step in steps)
    chart_window = _utc_window(window, "Chart window") if needs_geometry else None
    try:
        times = original["timestamp"].dt.as_unit(unit).array.asi8.copy()
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Event timestamps cannot be represented at {unit} resolution") from error

    cases = original["case_id"].to_numpy()
    source_rows = original["source_row"].to_numpy()
    traces = ()
    if len(cases) and needs_geometry:
        starts = np.r_[0, np.flatnonzero(cases[1:] != cases[:-1]) + 1, len(cases)]
        by_case = {cases[first]: slice(int(first), int(stop)) for first, stop in pairwise(starts)}
        traces = tuple(by_case[case] for case in case_starts(original).index)
    applied = []
    pending: list[_Gap | _Batch | _Cluster | _Outlier] = []
    for step_number, step in enumerate(steps, start=1):
        # Replay uses the same step stream even when the case selection is now explicit.
        step_rng = rng.spawn(1)[0]
        try:
            if isinstance(step, TemporalGap):
                gap, cutoff, moved = _inject_gap(times, step, unit, step_rng)
                for earlier in pending:
                    _shift_pattern(earlier, cutoff, gap.end - gap.start)
                pending.append(gap)
                applied.append(
                    AppliedInjection(replace(step, cutoff=_timestamp(cutoff, unit)), moved)
                )
            elif isinstance(step, Batching):
                batch, center = _inject_batch(times, cases, source_rows, step, unit, step_rng)
                pending.append(batch)
                applied.append(
                    AppliedInjection(
                        replace(step, center=_timestamp(center, unit)), len(batch.before)
                    )
                )
            elif isinstance(step, Cluster):
                rows, targets = _inject_cluster(
                    original, times, traces, step, unit, chart_window, style, step_rng
                )
                times[rows] = targets
                pending.append(_Cluster(rows, step))
                applied.append(
                    AppliedInjection(
                        step,
                        len(rows),
                        cluster_moves=tuple(
                            (int(source_rows[row]), _timestamp(int(target), unit))
                            for row, target in zip(rows, targets, strict=True)
                        ),
                    )
                )
            else:
                row, target, placement = _outlier_target(
                    original, times, source_rows, traces, step, unit, chart_window, style
                )
                pending.append(_Outlier(row, int(times[row]), step.min_distance_ratio))
                times[row] = target
                applied.append(
                    AppliedInjection(
                        step,
                        1,
                        event_row=int(source_rows[row]),
                        target=_timestamp(target, unit),
                        placement=placement,
                    )
                )
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Injection step {step_number}: {error}") from error

    modified["timestamp"] = pd.DatetimeIndex(times.view(f"datetime64[{unit}]"), tz="UTC").array
    final_isolation = {}
    outliers = [pattern for pattern in pending if isinstance(pattern, _Outlier)]
    clusters = {
        step: pattern
        for step, pattern in enumerate(pending, start=1)
        if isinstance(pattern, _Cluster)
    }
    final_clusters = {}
    if outliers or clusters:
        points, visible, radius, plot = _visible_plot_points(
            original, modified, chart_window, style
        )
        if outliers:
            final_isolation = _final_outlier_isolation(outliers, points, visible, 2 * radius)
        final_clusters = {
            step: _cluster_members(
                points, visible, pattern.rows, plot, radius, cases, pattern.parameters
            )
            for step, pattern in clusters.items()
        }
    regions, invalidated = _final_regions(
        times, original["event_id"].to_numpy(), pending, unit, final_isolation, final_clusters
    )
    return InjectionResult(
        original,
        modified,
        regions,
        tuple(applied),
        selected,
        seed,
        invalidated,
        start_window,
        event_window,
    )


def _select_cases(
    events: pd.DataFrame,
    case_ids: Sequence[str] | None,
    case_count: int | None,
    start_window: tuple[pd.Timestamp, pd.Timestamp] | None,
    event_window: tuple[pd.Timestamp, pd.Timestamp] | None,
    rng: np.random.Generator,
    *,
    contiguous: bool = False,
) -> tuple[str, ...]:
    if start_window is None:
        available = sorted(events["case_id"].unique())
    else:
        start, end = start_window
        starts = events.groupby("case_id", sort=True)["timestamp"].min()
        available = starts.index[starts.between(start, end, inclusive="left")].tolist()
        if not available:
            raise ValueError("case_start_window contains no case starts")
    if event_window is not None:
        start, end = event_window
        active = set(
            events.loc[events["timestamp"].between(start, end, inclusive="left"), "case_id"]
        )
        available = [case for case in available if case in active]
        if not available:
            raise ValueError("case_event_window contains no events from eligible cases")
    if case_ids is not None:
        if case_count is not None:
            raise ValueError("Select cases with either case_ids or case_count")
        requested = set(case_ids)
        if not requested or len(requested) != len(case_ids) or not requested.issubset(available):
            raise ValueError("case_ids must contain distinct cases within the eligible selection")
        return tuple(sorted(requested))
    if case_count is not None:
        if (
            not isinstance(case_count, (int, np.integer))
            or isinstance(case_count, bool)
            or not 1 <= case_count <= len(available)
        ):
            raise ValueError("case_count must be a positive integer no greater than eligible cases")
        if contiguous:
            blocks = [
                (run, start)
                for run in case_runs(set(available), case_starts(events).index)
                for start in range(len(run) - case_count + 1)
            ]
            if not blocks:
                raise ValueError("no contiguous case selection of the requested case_count")
            run, start = blocks[int(rng.integers(len(blocks)))]
            return tuple(sorted(run[start : start + case_count]))
        return tuple(sorted(rng.choice(available, size=case_count, replace=False).tolist()))
    return tuple(available)


def _inject_workload_recipe(
    original: pd.DataFrame,
    modified: pd.DataFrame,
    order: tuple[str, ...],
    recipe: tuple[WorkloadChange, ...],
    rng: np.random.Generator,
    window: TimeWindow | None,
    style: ChartStyle,
    criteria: WorkloadCriteria,
) -> tuple[tuple[PatternRegion, ...], tuple[AppliedInjection, ...], tuple[InvalidatedPattern, ...]]:
    rows = first_event_rows(original, order)
    case_indices = modified["case_id"].map({case: i for i, case in enumerate(order)}).to_numpy()
    size = criteria.window_size
    applied = []

    def geometry(frame: pd.DataFrame) -> tuple[np.ndarray, Axes, float]:
        ax, origin, case_rows, radius = _setup_pair_axes(original, frame, window, style)
        starts = pd.DatetimeIndex(frame["timestamp"].iloc[rows])
        y = pd.Index(order).map(case_rows).to_numpy(dtype=float)
        return _display_points(ax, _elapsed(starts, origin), y), ax, radius

    for number, step in enumerate(recipe, start=1):
        step_rng = rng.spawn(1)[0]
        factor = step.rate_factor
        if factor is None:
            factor = float(step_rng.uniform(*step.rate_factor_range))
        scale = Fraction(factor)
        if step.direction == "increase":
            scale = 1 / scale
        starts = pd.DatetimeIndex(modified["timestamp"].iloc[rows])
        positions = (
            (step.start_index,)
            if step.start_index is not None
            else step_rng.permutation(np.arange(size, len(order) - size + 1)).tolist()
        )
        for index in positions:
            end = index + step.length if step.length is not None else step.end_index
            if not size <= index <= len(order) - size:
                continue
            if end is not None and not index + size <= end <= len(order) - size:
                continue
            boundaries = _workload_boundaries(index, end, step.direction)
            trends = [arrival_transition(starts, boundary, criteria) for boundary, _ in boundaries]
            if any(
                trend is None
                or trend.max_residual > criteria.max_normalized_residual
                or has_arrival_contrast(starts, trend, criteria)
                for trend in trends
            ):
                continue
            transformed = _scale_case_gaps(
                modified["timestamp"], case_indices, rows, index, end, scale
            )
            if transformed is None:
                continue
            timestamps, moved = transformed
            actual = timestamps[rows]
            changes = [
                workload_transition(actual, boundary, criteria) for boundary, _ in boundaries
            ]
            if not moved or any(
                change is None or change.direction != direction
                for change, (_, direction) in zip(changes, boundaries, strict=True)
            ):
                continue
            candidate = modified.assign(timestamp=timestamps)
            points, ax, radius = geometry(candidate)
            if not all(
                change is not None
                and _visible_workload(points, change, criteria, ax, radius, style)
                for change in changes
            ):
                continue
            modified["timestamp"] = timestamps
            effective = replace(
                step, start_index=index, end_index=end, length=None, rate_factor=factor
            )
            applied.append(AppliedInjection(effective, moved, workload_unit=timestamps.unit))
            break
        else:
            raise ValueError(f"Injection step {number}: no suitable workload_change position")

    starts = pd.DatetimeIndex(modified["timestamp"].iloc[rows])
    ids = modified["event_id"].iloc[rows].tolist()
    points, ax, radius = geometry(modified)
    regions = {}
    invalidated = []
    for number, application in enumerate(applied, start=1):
        step = application.parameters
        assert isinstance(step, WorkloadChange) and step.start_index is not None
        boundaries = _workload_boundaries(step.start_index, step.end_index, step.direction)
        actual = []
        for index, direction in boundaries:
            change = arrival_transition(starts, index, criteria)
            actual.append(change)
            if (
                change is None
                or change.direction != direction
                or not has_arrival_contrast(starts, change, criteria)
                or not _visible_workload(points, change, criteria, ax, radius, style)
            ):
                invalidated.append(
                    InvalidatedPattern(number, f"invalid workload transition at index {index}")
                )
                continue
            previous = regions.get(index)
            contributing = (*previous.steps, number) if previous else (number,)
            regions[index] = PatternRegion(
                "workload_change",
                starts[index - size],
                starts[index + size - 1],
                tuple(ids[index - size : index + size]),
                contributing,
                workload_criteria=criteria,
                workload_direction=direction,
            )
        applied[number - 1] = replace(application, workload_transitions=tuple(actual))
    return tuple(regions.values()), tuple(applied), tuple(invalidated)


def _workload_boundaries(
    start: int, end: int | None, direction: Direction
) -> tuple[tuple[int, Direction], ...]:
    if end is None:
        return ((start, direction),)
    return ((start, direction), (end, "decrease" if direction == "increase" else "increase"))


def _scale_case_gaps(
    times: pd.Series,
    case_indices: np.ndarray,
    start_rows: np.ndarray,
    start: int,
    end: int | None,
    scale: Fraction,
) -> tuple[pd.DatetimeIndex, int] | None:
    rounded = None
    for unit in _UNITS[_UNITS.index(times.dt.unit) :]:
        try:
            ticks = times.dt.as_unit(unit).array.asi8
        except (ValueError, OverflowError):
            break
        starts = ticks[start_rows].tolist()
        offsets = [0] * len(starts)
        offset = 0
        exact = True
        for index in range(start, end if end is not None else len(starts)):
            gap = starts[index] - starts[index - 1]
            if gap:
                scaled = gap * scale
                exact &= scaled.denominator == 1
                offset += max(1, round(scaled)) - gap
            offsets[index] = offset
        if end is not None:
            offsets[end:] = [offset] * (len(starts) - end)
        shifted = [
            int(value) + offsets[index] for value, index in zip(ticks, case_indices, strict=True)
        ]
        if min(shifted) < -_MAX_TICK or max(shifted) > _MAX_TICK:
            continue
        moved = sum(offsets[index] != 0 for index in case_indices)
        values = np.asarray(shifted, dtype=f"datetime64[{unit}]")
        rounded = pd.DatetimeIndex(values, tz="UTC"), moved
        if exact:
            break
    return rounded


def _prepare_recipe(
    recipe: Sequence[InjectionStep],
    unit: str,
) -> tuple[list[InjectionStep], str]:
    steps = []
    for step_number, step in enumerate(recipe, start=1):
        try:
            if isinstance(step, Cluster):
                for name, value in (("min_points", step.min_points), ("min_cases", step.min_cases)):
                    if value is not None and (type(value) is not int or value < 1):
                        raise ValueError(f"cluster {name} must be a positive integer")
                steps.append(step)
                continue
            if not isinstance(step, (TemporalGap, Batching, Outlier)):
                raise ValueError("expected TemporalGap, Batching, Cluster or Outlier")
            window = _utc_window(step.injection_window, "injection_window")
            position = None
            if isinstance(step, TemporalGap):
                duration = _positive_duration(step.duration, "gap duration")
                position = _utc_parameter(step.cutoff)
                steps.append(TemporalGap(duration, position, window))
                durations = (duration,)
            elif isinstance(step, Batching):
                max_shift = (
                    _positive_duration(step.max_shift, "max_shift")
                    if step.max_shift is not None
                    else None
                )
                jitter = pd.Timedelta(step.jitter)
                if pd.isna(jitter) or jitter < pd.Timedelta(0):
                    raise ValueError("jitter must be non-negative")
                if (
                    not isinstance(step.size, (int, np.integer))
                    or not isinstance(step.min_size, (int, np.integer))
                    or not 2 <= step.min_size <= step.size
                ):
                    raise ValueError("batch sizes must be integers with 2 <= min_size <= size")
                position = _utc_parameter(step.center)
                steps.append(
                    replace(
                        step,
                        jitter=jitter,
                        center=position,
                        max_shift=max_shift,
                        injection_window=window,
                    )
                )
                durations = (jitter, max_shift)
            else:
                ratio = step.min_distance_ratio
                if type(ratio) not in (int, float) or not isfinite(ratio) or ratio <= 1:
                    raise ValueError("outlier min_distance_ratio must be finite and greater than 1")
                offset = _positive_duration(step.offset, "outlier offset")
                steps.append(replace(step, offset=offset, injection_window=window))
                durations = (offset,)

            for stamp in (position, *(window or ())):
                if stamp is not None and _UNITS.index(stamp.unit) > _UNITS.index(unit):
                    unit = stamp.unit
            for finer_unit in _UNITS[_UNITS.index(unit) :]:
                try:
                    for duration in durations:
                        if duration is not None:
                            duration.as_unit(finer_unit, round_ok=False)
                except ValueError:
                    continue
                unit = finer_unit
                break
            else:
                raise ValueError("duration is not representable at the working resolution")
        except (ValueError, OverflowError, TypeError) as error:
            raise ValueError(f"Injection step {step_number}: {error}") from error
    return steps, unit


def _positive_duration(value: str | pd.Timedelta, name: str) -> pd.Timedelta:
    duration = pd.Timedelta(value)
    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError(f"{name} must be positive")
    return duration


def _utc_parameter(
    value: str | pd.Timestamp | None, field: str = "cutoff and center"
) -> pd.Timestamp | None:
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware timestamps")
    return stamp.tz_convert("UTC")


def _utc_window(window: TimeWindow | None, field: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if window is None:
        return None
    if not isinstance(window, (tuple, list)) or len(window) != 2:
        raise ValueError(f"{field} must contain two increasing timezone-aware timestamps")
    start, end = (_utc_parameter(value, field) for value in window)
    if start is None or end is None or start >= end:
        raise ValueError(f"{field} must contain two increasing timezone-aware timestamps")
    return start, end


def _ticks(value: pd.Timestamp | pd.Timedelta, unit: str) -> int:
    return int(value.as_unit(unit, round_ok=False).asm8.view("i8"))


def _tick_window(window: TimeWindow | None, unit: str) -> tuple[int, int]:
    if window is None:
        return -_MAX_TICK, _MAX_TICK + 1
    start, end = window
    return _ticks(start, unit), _ticks(end, unit)


def _timestamp(ticks: int, unit: str) -> pd.Timestamp:
    return pd.Timestamp(ticks, unit=unit, tz="UTC")


def _inject_gap(
    times: np.ndarray, step: TemporalGap, unit: str, rng: np.random.Generator
) -> tuple[_Gap, int, int]:
    if not len(times):
        raise ValueError("gap requires events on both sides of the cutoff")
    duration = _ticks(step.duration, unit)
    window_bounds = None
    if step.injection_window is not None:
        win_start, win_end = step.injection_window
        window_bounds = (_ticks(win_start, unit), _ticks(win_end, unit) - 1)
    if step.cutoff is None:
        event_times = np.unique(times)
        if window_bounds is not None:
            window_start, window_end = window_bounds
            in_window = event_times[(event_times >= window_start) & (event_times <= window_end)]
            candidates = in_window[1:]
            candidates = candidates[candidates <= window_end - duration]
            if not len(candidates):
                raise ValueError(
                    "no gap cutoff within injection_window leaves events on both sides of the gap"
                )
        else:
            if len(event_times) < 2:
                raise ValueError("gap requires at least two distinct event times")
            candidates = event_times[1:]
        cutoff = first_shifted = int(rng.choice(candidates))
        last = int(event_times[-1])
        suffix = times >= cutoff
    else:
        cutoff = _ticks(step.cutoff, unit)
        if window_bounds is not None and not window_bounds[0] <= cutoff <= window_bounds[1]:
            raise ValueError("gap cutoff is outside the configured injection_window")
        suffix = times >= cutoff
        first_shifted = int(np.min(times, where=suffix, initial=_MAX_TICK))
        last = int(times.max())

    moved = np.count_nonzero(suffix)
    if not 0 < moved < len(times):
        raise ValueError("gap requires events on both sides of the cutoff")
    if last + duration > _MAX_TICK:
        raise ValueError("gap shift exceeds the timestamp range")
    np.add(times, duration, out=times, where=suffix)
    # The injected empty interval starts after the pre-existing gap to the first moved event.
    return _Gap(first_shifted, first_shifted + duration), cutoff, moved


def _inject_batch(
    times: np.ndarray,
    cases: np.ndarray,
    source_rows: np.ndarray,
    step: Batching,
    unit: str,
    rng: np.random.Generator,
) -> tuple[_Batch, int]:
    if not len(times):
        raise ValueError("batch requires events from distinct cases")
    jitter = _ticks(step.jitter, unit)
    max_shift = _ticks(step.max_shift, unit) if step.max_shift is not None else None
    first, last = int(times.min()), int(times.max())
    window_start, window_end = -_MAX_TICK, _MAX_TICK
    if step.injection_window is not None:
        start, end = step.injection_window
        window_start, window_end = _ticks(start, unit), _ticks(end, unit) - 1
        first, last = max(first, window_start), min(last, window_end)

    candidates: dict[str, list[tuple[int, int, int]]] = {}
    for row in range(1, len(times)):
        case = cases[row]
        current = int(times[row])
        if case != cases[row - 1] or not window_start <= current <= window_end:
            continue
        lower = max(
            window_start, int(times[row - 1]) + int(source_rows[row - 1] > source_rows[row])
        )
        upper = window_end
        if row + 1 < len(times) and case == cases[row + 1]:
            upper = min(upper, int(times[row + 1]) - int(source_rows[row] > source_rows[row + 1]))
        if max_shift is not None:
            lower, upper = max(lower, current - max_shift), min(upper, current + max_shift)
        if lower < current or current < upper:
            candidates.setdefault(case, []).append((row, lower, upper))

    if step.center is None:
        # Choosing the center must not consume the random draws used for event placement.
        center = _choose_center(
            times, candidates, (first, last), jitter, step.size, step.min_size, rng.spawn(1)[0]
        )
    else:
        center = _ticks(step.center, unit)
        if (
            step.injection_window is not None or max_shift is not None
        ) and not first <= center <= last:
            raise ValueError(
                "batch center is outside the current log range or configured injection_window"
            )

    eligible = []
    for events in candidates.values():
        options = []
        for row, lower, upper in events:
            current = int(times[row])
            if current < center:
                low, high = max(lower, center - jitter, current + 1), min(upper, center)
            elif current > center:
                low, high = max(lower, center), min(upper, center + jitter, current - 1)
            else:
                continue
            if low <= high:
                options.append((row, low, high))
        if options:
            eligible.append(options)

    size = min(step.size, len(eligible))
    if size < step.min_size:
        raise ValueError(
            f"batch center can move {size} cases within the configured limits, "
            f"below minimum {step.min_size}"
        )
    before = {}
    for case_index in rng.choice(len(eligible), size=size, replace=False):
        options = eligible[case_index]
        row, low, high = options[rng.integers(len(options))]
        before[row] = int(times[row])
        times[row] = rng.integers(low, high, endpoint=True)
    return _Batch(before, step.min_size, jitter), center


def _choose_center(
    times: np.ndarray,
    candidates: dict[str, list[tuple[int, int, int]]],
    center_bounds: tuple[int, int],
    jitter: int,
    size: int,
    min_size: int,
    rng: np.random.Generator,
) -> int:
    first, last = center_bounds
    changes: dict[int, int] = {}
    for events in candidates.values():
        intervals = []
        for row, lower, upper in events:
            current = int(times[row])
            if lower < current:
                intervals.append((max(first, lower - jitter), min(last, current - 1)))
            if current < upper:
                intervals.append((max(first, current + 1), min(last, upper + jitter)))

        # Merge a case's closed intervals before counting how many cases can move.
        merged: list[tuple[int, int]] = []
        for start, end in sorted(intervals):
            if start > end:
                continue
            if merged and start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        for start, end in merged:
            changes[start] = changes.get(start, 0) + 1
            changes[end + 1] = changes.get(end + 1, 0) - 1

    active = best = 0
    optimal = []
    for (start, change), (stop, _) in pairwise(sorted(changes.items())):
        active += change
        score = min(active, size)
        if score > best:
            best, optimal = score, []
        if score == best and score >= min_size:
            optimal.append((start, stop))
    if best < min_size:
        raise ValueError(
            f"no batch center within the configured limits can move the minimum of {min_size} cases"
        )

    # A single offset weights each half-open interval by its number of representable ticks.
    total = sum(stop - start for start, stop in optimal)
    offset = int(rng.integers(total, dtype=np.uint64))
    for start, stop in optimal:
        length = stop - start
        if offset < length:
            return start + offset
        offset -= length
    raise AssertionError("batch center offset exceeds the optimal intervals")


def _outlier_distances(
    background: np.ndarray, destinations: np.ndarray, diameter: float
) -> tuple[np.ndarray, float]:
    if not len(background):
        return np.zeros(len(destinations)), diameter
    tree = cKDTree(background)
    reference = diameter
    if tree.n >= 2:
        distances, _ = tree.query(tree.data, k=2)
        reference = _outlier_reference(distances[:, 1], diameter)
    distances, _ = tree.query(destinations)
    return distances, reference


def _outlier_target(
    original: pd.DataFrame,
    times: np.ndarray,
    source_rows: np.ndarray,
    traces: tuple[slice, ...],
    step: Outlier,
    unit: str,
    window: TimeWindow | None,
    style: ChartStyle,
) -> tuple[int, int, Literal["internal", "fallback"]]:
    current = original.assign(
        timestamp=pd.DatetimeIndex(times.view(f"datetime64[{unit}]"), tz="UTC")
    )
    ax, origin, rows, radius = _setup_pair_axes(original, current, window, style)
    x = _elapsed(pd.DatetimeIndex(current["timestamp"]), origin)
    y = current["case_id"].map(rows).to_numpy(dtype=float)
    points = _display_points(ax, x, y)
    visible = _visible_markers(points, ax.bbox, radius, style.alpha)
    low, high = _tick_window(step.injection_window, unit)
    candidates = sorted(
        (
            trace.stop - 1
            for trace in traces
            if trace.stop - trace.start >= 2
            and visible[trace.stop - 1]
            and low <= times[trace.stop - 1] < high
        ),
        key=source_rows.__getitem__,
    )
    if not candidates or visible.sum() < 2:
        raise ValueError("outlier requires a visible eligible last event and another visible event")

    visible_times = times[visible]
    first_visible, last_visible = int(visible_times.min()), int(visible_times.max())
    chart_low, chart_high = (
        (_ticks(window[0].ceil(unit), unit), _ticks(window[1].floor(unit), unit))
        if window is not None
        else (first_visible, last_visible)
    )
    first = max(low, chart_low, first_visible)
    last = min(high - 1, chart_high, last_visible)
    visible_rows = np.flatnonzero(visible)
    neighbors = points[visible_rows]
    diameter = 2 * radius

    best_row, best_target, best_distance = -1, 0, 0.0
    if first <= last:
        bounds = pd.DatetimeIndex([_timestamp(first, unit), _timestamp(last, unit)])
        bounds_x = _display_points(ax, _elapsed(bounds, origin), np.zeros(2))[:, 0]
        left, right = bounds_x
        grid = np.empty(0, dtype=np.int64)
        if right > left:
            pixels = np.arange(ceil(left - 0.5), ceil(right - 0.5)) + 0.5
            fractions = (pixels - left) / (right - left)
            grid = np.unique(
                np.fromiter(
                    (
                        min(last, first + round(float(fraction) * (last - first)))
                        for fraction in fractions
                    ),
                    dtype=np.int64,
                )
            )
        for row in candidates:
            start = max(first, int(times[row]) + 1)
            if start > last:
                continue
            inside = grid[(grid > start) & (grid < last)]
            targets = (
                np.r_[np.int64(start), inside, np.int64(last)] if start < last else np.array([last])
            )
            seconds = _elapsed(
                pd.DatetimeIndex(targets.view(f"datetime64[{unit}]"), tz="UTC"), origin
            )
            destinations = _display_points(ax, seconds, np.full(len(targets), y[row]))
            nearest, reference = _outlier_distances(
                neighbors[visible_rows != row], destinations, diameter
            )
            allowed = (nearest / reference >= step.min_distance_ratio) & _visible_markers(
                destinations, ax.bbox, radius, style.alpha
            )
            if allowed.any():
                best = int(np.argmax(np.where(allowed, nearest, 0.0)))
                if nearest[best] > best_distance:
                    best_row, best_target, best_distance = row, int(targets[best]), nearest[best]
    if best_row >= 0:
        return best_row, best_target, "internal"

    target = last_visible + _ticks(step.offset, unit)
    if target > _MAX_TICK:
        raise ValueError("outlier fallback timestamp is outside the representable range")
    if target >= high:
        raise ValueError("outlier fallback timestamp is outside injection_window")
    if window is not None and not chart_low <= target <= chart_high:
        raise ValueError("outlier fallback timestamp is outside the Chart window")
    if window is None:
        # In a full view, every case stays on its row. Only the time scale can change.
        projected_times = times.copy()
        projected_times[candidates[0]] = target
        projected = original.assign(
            timestamp=pd.DatetimeIndex(projected_times.view(f"datetime64[{unit}]"), tz="UTC")
        )
        ax, origin, _, _ = _setup_pair_axes(original, projected, None, style)
        x = _elapsed(pd.DatetimeIndex(current["timestamp"]), origin)
        points = _display_points(ax, x, y)
        visible_rows = np.flatnonzero(_visible_markers(points, ax.bbox, radius, style.alpha))
        neighbors = points[visible_rows]
    seconds = _elapsed(pd.DatetimeIndex([_timestamp(target, unit)]), origin)[0]
    destinations = _display_points(ax, np.full(len(candidates), seconds), y[candidates])
    visible_destinations = _visible_markers(destinations, ax.bbox, radius, style.alpha)
    for row, destination in zip(
        np.asarray(candidates)[visible_destinations],
        destinations[visible_destinations],
        strict=True,
    ):
        nearest, reference = _outlier_distances(
            neighbors[visible_rows != row], destination[None, :], diameter
        )
        if nearest[0] / reference >= step.min_distance_ratio and nearest[0] > best_distance:
            best_row, best_distance = row, nearest[0]
    if best_row < 0:
        raise ValueError(
            "outlier fallback has no visible target meeting the global isolation threshold"
        )
    return best_row, target, "fallback"


def _inject_cluster(
    original: pd.DataFrame,
    times: np.ndarray,
    traces: tuple[slice, ...],
    step: Cluster,
    unit: str,
    window: TimeWindow | None,
    style: ChartStyle,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if not traces:
        raise ValueError("cluster requires cases with movable events")
    current = original.assign(
        timestamp=pd.DatetimeIndex(times.view(f"datetime64[{unit}]"), tz="UTC")
    )
    ax, origin, case_rows, marker_radius = _setup_pair_axes(original, current, window, style)
    x = _elapsed(pd.DatetimeIndex(current["timestamp"]), origin)
    y = current["case_id"].map(case_rows).to_numpy(dtype=float)
    points = _display_points(ax, x, y)
    visible = _visible_markers(points, ax.bbox, marker_radius, style.alpha)
    plot = ax.bbox
    minimum = max(_cluster_minimum(int(visible.sum()), plot), step.min_points or 0)
    min_cases = max(3, step.min_cases or 0)
    capacity = np.array([trace.stop - trace.start - 1 for trace in traces])
    if (capacity > 0).sum() < min_cases or capacity.sum() < minimum:
        raise ValueError("cluster has too few movable events across neighboring cases")

    # Give offscreen cases a provisional height between their visible neighbors.
    # A trial's actual row compaction is checked before accepting it.
    indices = np.arange(len(traces))
    first_rows = [trace.start for trace in traces]
    levels = points[first_rows, 1]
    shown = np.isfinite(levels)
    if shown.sum() >= 3:
        levels = np.interp(indices, indices[shown], levels[shown])
        pitch = np.ptp(levels) / (shown.sum() - 1)
    else:
        pitch = plot.height / len(traces)
        levels = plot.y0 + (indices + 0.5) * pitch

    short_side = min(plot.width, plot.height)
    # Leave room for the sampled ellipse to skip rows and still meet the case floor.
    rows_needed = max(minimum / max(1, np.median(capacity)), 0.75 * (step.min_cases or 0))
    base_radius = min(
        0.20 * short_side,
        max(max(2.8, rows_needed) * pitch, 10 * marker_radius, 0.027 * short_side),
    )
    origin_floor = origin.floor(unit)
    base_tick = _ticks(origin_floor, unit)
    ticks_per_second = _ticks(pd.Timedelta(seconds=1), unit)
    origin_offset = (origin - origin_floor) / pd.Timedelta(seconds=1)
    seconds_low, seconds_high = ax.get_xlim()
    ticks_per_pixel = (seconds_high - seconds_low) * ticks_per_second / plot.width
    starts = times[first_rows]
    cases = original["case_id"].to_numpy()

    for _ in range(24):
        y_radius = min(0.22 * short_side, base_radius * rng.uniform(0.85, 1.30))
        x_radius = y_radius * rng.uniform(0.75, 1.30)
        center_x = rng.uniform(plot.x0 + x_radius, plot.x1 - x_radius)
        center_y = rng.choice(levels[capacity > 0])
        chords = x_radius * np.sqrt(np.maximum(0, 1 - ((levels - center_y) / y_radius) ** 2))
        center_tick = base_tick + round(
            (seconds_low + origin_offset) * ticks_per_second
            + (center_x - plot.x0) * ticks_per_pixel
        )
        widths = np.rint(chords * ticks_per_pixel)
        slots = np.minimum(capacity, np.floor(chords / max(1, marker_radius)).astype(int))
        slots[(starts > center_tick) & ((starts - center_tick) >= widths)] = 0
        if slots.sum() < minimum or (
            step.min_cases is not None and np.count_nonzero(slots) < min_cases
        ):
            continue
        pool = np.repeat(indices, slots)
        weights = np.repeat(chords / np.maximum(1, slots), slots)
        count = min(len(pool), ceil(max(minimum, min_cases) * rng.uniform(1.25, 1.85)))
        picked = rng.choice(len(pool), size=count, replace=False, p=weights / weights.sum())
        per_case = np.bincount(pool[picked], minlength=len(traces))
        moves = {}
        for index in np.flatnonzero(per_case):
            trace = traces[index]
            stamps = times[trace]
            count = per_case[index]
            # Take the block around the insertion position, allowing earlier or
            # later events to supply it. The two unchanged neighbors bound it.
            first = int(
                np.clip(stamps.searchsorted(center_tick) - count // 2, 1, len(stamps) - count)
            )
            low = max(center_tick - int(widths[index]), int(stamps[first - 1]) + 1)
            high = center_tick + int(widths[index])
            if first + count < len(stamps):
                high = min(high, int(stamps[first + count]) - 1)
            if high - low + 1 < count:
                continue
            targets = np.sort(rng.integers(0, high - low - count + 2, size=count))
            targets += low + np.arange(count)
            moves.update(
                (trace.start + offset, int(target))
                for offset, target in enumerate(targets, first)
                if target != stamps[offset]
            )
        if len(moves) < minimum:
            continue
        rows = np.array(list(moves))
        targets = np.array(list(moves.values()), dtype=times.dtype)
        trial = times.copy()
        trial[rows] = targets
        candidate = original.assign(
            timestamp=pd.DatetimeIndex(trial.view(f"datetime64[{unit}]"), tz="UTC")
        )
        trial_points, trial_visible, radius, trial_plot = _visible_plot_points(
            original, candidate, window, style
        )
        if len(
            _cluster_members(trial_points, trial_visible, rows, trial_plot, radius, cases, step)
        ) == len(rows):
            return rows, targets
    raise ValueError(
        "cluster could not place a compact visible group with sufficient density contrast"
    )


def _visible_plot_points(
    original: pd.DataFrame,
    modified: pd.DataFrame,
    window: TimeWindow | None,
    style: ChartStyle,
) -> tuple[np.ndarray, np.ndarray, float, Bbox]:
    ax, origin, case_rows, radius = _setup_pair_axes(original, modified, window, style)
    x = _elapsed(pd.DatetimeIndex(modified["timestamp"]), origin)
    y = modified["case_id"].map(case_rows).to_numpy(dtype=float)
    points = _display_points(ax, x, y)
    visible = _visible_markers(points, ax.bbox, radius, style.alpha)
    return points, visible, radius, ax.bbox


def _final_outlier_isolation(
    outliers: list[_Outlier], points: np.ndarray, visible: np.ndarray, diameter: float
) -> dict[int, float]:
    if visible.sum() < 2:
        return {}
    visible_rows = np.flatnonzero(visible)
    neighbors = points[visible_rows]
    isolation = {}
    for row in {pattern.row for pattern in outliers if visible[pattern.row]}:
        nearest, reference = _outlier_distances(
            neighbors[visible_rows != row], points[[row]], diameter
        )
        isolation[row] = nearest[0] / reference
    return isolation


def _shift_pattern(
    pattern: _Gap | _Batch | _Cluster | _Outlier, cutoff: int, duration: int
) -> None:
    if isinstance(pattern, _Gap):
        if pattern.start >= cutoff:
            pattern.start += duration
        if pattern.end > cutoff:
            pattern.end += duration
    elif isinstance(pattern, _Outlier):
        if pattern.before >= cutoff:
            pattern.before += duration
    elif isinstance(pattern, _Batch):
        for row, before in pattern.before.items():
            if before >= cutoff:
                pattern.before[row] = before + duration


def _batch_region(
    times: np.ndarray, event_ids: np.ndarray, batch: _Batch, step: int, unit: str
) -> PatternRegion | None:
    members = sorted(
        (int(times[row]), row) for row, before in batch.before.items() if times[row] != before
    )
    left = best_start = best_size = 0
    for right, (time, _) in enumerate(members):
        while time - members[left][0] > 2 * batch.jitter:
            left += 1
        if right - left + 1 > best_size:
            best_start, best_size = left, right - left + 1
    if best_size < batch.min_size:
        return None
    group = members[best_start : best_start + best_size]
    return PatternRegion(
        "batching",
        _timestamp(group[0][0], unit),
        _timestamp(group[-1][0], unit),
        tuple(event_ids[row] for _, row in group),
        (step,),
    )


def _final_regions(
    times: np.ndarray,
    event_ids: np.ndarray,
    pending: list[_Gap | _Batch | _Cluster | _Outlier],
    unit: str,
    final_isolation: dict[int, float],
    final_clusters: dict[int, np.ndarray],
) -> tuple[tuple[PatternRegion, ...], tuple[InvalidatedPattern, ...]]:
    ordered = None
    valid_gaps = []
    invalidated = []
    instances = {}
    for step, pattern in enumerate(pending, start=1):
        if not isinstance(pattern, _Gap):
            region = None
            if isinstance(pattern, _Batch):
                region = _batch_region(times, event_ids, pattern, step, unit)
                reason = "too few moved events remain in the batch window"
            elif isinstance(pattern, _Cluster):
                rows = final_clusters[step]
                if len(rows):
                    region = PatternRegion(
                        "cluster",
                        _timestamp(int(times[rows].min()), unit),
                        _timestamp(int(times[rows].max()), unit),
                        tuple(sorted(event_ids[rows])),
                        (step,),
                        pattern.parameters if pattern.parameters != Cluster() else None,
                    )
                reason = (
                    "cluster is no longer a visible compact group with sufficient density contrast"
                )
                if pattern.parameters != Cluster():
                    reason += " and the configured minimum counts"
            else:
                row = pattern.row
                target = int(times[row])
                if (
                    target > pattern.before
                    and final_isolation.get(row, 0) >= pattern.min_distance_ratio
                ):
                    stamp = _timestamp(target, unit)
                    region = PatternRegion("outlier", stamp, stamp, (event_ids[row],), (step,))
                reason = "outlier is no longer visible, delayed or globally isolated"
            if region is None:
                invalidated.append(InvalidatedPattern(step, reason))
            else:
                key = (region.kind, region.start, region.end, region.event_ids)
                if key in instances:
                    previous = instances[key]
                    limits = region.cluster or previous.cluster
                    if region.cluster is not None and previous.cluster is not None:
                        limits = Cluster(
                            min_points=max(
                                region.cluster.min_points or 0, previous.cluster.min_points or 0
                            )
                            or None,
                            min_cases=max(
                                region.cluster.min_cases or 0, previous.cluster.min_cases or 0
                            )
                            or None,
                        )
                    region = replace(region, steps=(*previous.steps, step), cluster=limits)
                instances[key] = region
            continue
        gap = pattern
        if ordered is None:
            order = np.argsort(times, kind="stable")
            ordered = times[order]
        if gap.start <= int(ordered[0]) or gap.end > int(ordered[-1]):
            invalidated.append(InvalidatedPattern(step, "gap lacks boundary events"))
            continue
        left, right = ordered.searchsorted([gap.start, gap.end])
        if left == right:
            valid_gaps.append((gap.start, gap.end, step))
        else:
            invalidated.append(InvalidatedPattern(step, "gap is no longer empty"))

    merged = []
    for start, end, step in sorted(valid_gaps):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end, steps = merged[-1]
            steps.append(step)
            merged[-1] = (previous_start, max(previous_end, end), steps)
        else:
            merged.append((start, end, [step]))
    regions = list(instances.values())
    for start, end, steps in merged:
        boundary = ordered.searchsorted(start)
        left = ordered.searchsorted(ordered[boundary - 1])
        right = ordered.searchsorted(ordered[boundary], side="right")
        ids = tuple(event_ids[order[left:right]])
        regions.append(
            PatternRegion(
                "temporal_gap",
                _timestamp(start, unit),
                _timestamp(end, unit),
                ids,
                tuple(sorted(steps)),
            )
        )
    return tuple(sorted(regions, key=lambda region: region.steps)), tuple(invalidated)
