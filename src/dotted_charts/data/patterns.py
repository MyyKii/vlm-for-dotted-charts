"""Inject ordered time patterns into the normalized event table."""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from math import isfinite
from typing import Literal, get_args

import numpy as np
import pandas as pd

_UNITS = ("s", "ms", "us", "ns")
_MAX_TICK = np.iinfo(np.int64).max
TimeWindow = tuple[str | pd.Timestamp, str | pd.Timestamp]
PatternKind = Literal["temporal_gap", "batching", "cluster", "outlier"]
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
class Cluster:
    size: int
    duration: str | pd.Timedelta
    max_duration_ratio: float
    max_shift: str | pd.Timedelta | None = None
    injection_window: TimeWindow | None = None


@dataclass(frozen=True)
class Outlier:
    delay: str | pd.Timedelta
    min_distance: str | pd.Timedelta
    neighbor_cases: int
    injection_window: TimeWindow | None = None


InjectionStep = TemporalGap | Batching | Cluster | Outlier


@dataclass(frozen=True)
class AppliedInjection:
    parameters: InjectionStep
    moved_count: int
    sequence_bounds: tuple[tuple[int, int], ...] = ()
    event_row: int | None = None
    approximated_timestamps: int = 0


@dataclass(frozen=True)
class PatternRegion:
    kind: PatternKind
    start: pd.Timestamp
    end: pd.Timestamp
    event_ids: tuple[str, ...]
    steps: tuple[int, ...]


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


@dataclass(frozen=True)
class _Cluster:
    sequences: tuple[slice, ...]
    duration: int


@dataclass
class _Outlier:
    case_index: int
    before: int
    delay: int
    min_distance: int
    neighbors: int


def case_starts(events: pd.DataFrame) -> pd.Series:
    return events.groupby("case_id", sort=True)["timestamp"].min().sort_values(kind="stable")


def inject_patterns(
    events: pd.DataFrame,
    recipe: Sequence[InjectionStep],
    *,
    seed: int,
    case_ids: Sequence[str] | None = None,
    case_count: int | None = None,
    case_start_window: TimeWindow | None = None,
    case_event_window: TimeWindow | None = None,
) -> InjectionResult:
    """Apply a recipe to complete cases from a Module 1 event table."""
    rng = np.random.default_rng(seed)
    start_window = _utc_window(case_start_window, "case_start_window")
    event_window = _utc_window(case_event_window, "case_event_window")
    selected = _select_cases(
        events, case_ids, case_count, start_window, event_window, rng.spawn(1)[0]
    )
    original = events.loc[events["case_id"].isin(selected)].copy()
    modified = original.copy()
    if not recipe:
        return InjectionResult(
            original, modified, (), (), selected, seed, (), start_window, event_window
        )

    steps, unit = _prepare_recipe(recipe, original["timestamp"].dt.unit)
    try:
        times = original["timestamp"].dt.as_unit(unit).array.asi8.copy()
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Event timestamps cannot be represented at {unit} resolution") from error

    cases = original["case_id"].to_numpy()
    source_rows = original["source_row"].to_numpy()
    traces = ()
    if len(cases) and any(isinstance(step, (Cluster, Outlier)) for step in steps):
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
                cluster, moved, approximated = _inject_cluster(
                    times, source_rows, traces, step, unit, step_rng
                )
                pending.append(cluster)
                bounds = tuple(
                    (int(source_rows[rows.start]), int(source_rows[rows.stop - 1]))
                    for rows in cluster.sequences
                )
                applied.append(
                    AppliedInjection(step, moved, bounds, approximated_timestamps=approximated)
                )
            else:
                outlier = _inject_outlier(times, traces, step, unit, step_rng)
                pending.append(outlier)
                row = traces[outlier.case_index].stop - 1
                applied.append(AppliedInjection(step, 1, event_row=int(source_rows[row])))
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Injection step {step_number}: {error}") from error

    modified["timestamp"] = pd.DatetimeIndex(times.view(f"datetime64[{unit}]"), tz="UTC").array
    regions, invalidated = _final_regions(
        times, original["event_id"].to_numpy(), pending, unit, traces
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
        return tuple(sorted(rng.choice(available, size=case_count, replace=False).tolist()))
    return tuple(available)


def _prepare_recipe(
    recipe: Sequence[InjectionStep],
    unit: str,
) -> tuple[list[InjectionStep], str]:
    steps = []
    for step_number, step in enumerate(recipe, start=1):
        try:
            if not isinstance(step, (TemporalGap, Batching, Cluster, Outlier)):
                raise ValueError("expected TemporalGap, Batching, Cluster or Outlier")
            window = _utc_window(step.injection_window, "injection_window")
            position = None
            max_shift = (
                _positive_duration(step.max_shift, "max_shift")
                if isinstance(step, (Batching, Cluster)) and step.max_shift is not None
                else None
            )
            if isinstance(step, TemporalGap):
                duration = _positive_duration(step.duration, "gap duration")
                position = _utc_parameter(step.cutoff)
                steps.append(TemporalGap(duration, position, window))
                durations = (duration,)
            elif isinstance(step, Batching):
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
            elif isinstance(step, Cluster):
                if not isinstance(step.size, (int, np.integer)) or step.size < 3:
                    raise ValueError("cluster size must be an integer of at least 3")
                ratio = step.max_duration_ratio
                if type(ratio) not in (int, float) or not isfinite(ratio) or not 0 < ratio <= 1:
                    raise ValueError("max_duration_ratio must be in (0, 1]")
                duration = _positive_duration(step.duration, "cluster duration")
                steps.append(
                    replace(step, duration=duration, max_shift=max_shift, injection_window=window)
                )
                durations = (duration, max_shift)
                unit = "ns"
            else:
                if (
                    not isinstance(step.neighbor_cases, (int, np.integer))
                    or isinstance(step.neighbor_cases, bool)
                    or step.neighbor_cases < 0
                ):
                    raise ValueError("neighbor_cases must be a non-negative integer")
                delay = _positive_duration(step.delay, "outlier delay")
                distance = _positive_duration(step.min_distance, "outlier min_distance")
                steps.append(
                    replace(step, delay=delay, min_distance=distance, injection_window=window)
                )
                durations = (delay, distance)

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


def _round_offset(numerator: int, span: int) -> int:
    return (2 * numerator + span) // (2 * span)


def _compress(trace: np.ndarray, duration: int) -> tuple[list[int], int]:
    start = int(trace[0])
    span = int(trace[-1]) - start
    targets = []
    approximated = 0
    for time in trace:
        numerator = (int(time) - start) * duration
        targets.append(start + _round_offset(numerator, span))
        approximated += bool(numerator % span)
    return targets, approximated


def _inject_cluster(
    times: np.ndarray,
    source_rows: np.ndarray,
    traces: tuple[slice, ...],
    step: Cluster,
    unit: str,
    rng: np.random.Generator,
) -> tuple[_Cluster, int, int]:
    duration = _ticks(step.duration, unit)
    ratio = Fraction(str(step.max_duration_ratio))
    min_span = max(duration + 1, -(-duration * ratio.denominator // ratio.numerator))
    max_shift = _ticks(step.max_shift, unit) if step.max_shift is not None else None
    low, high = _tick_window(step.injection_window, unit)
    # Only source-row descents can turn a newly tied time pair into an order inversion.
    descents = np.flatnonzero(source_rows[:-1] > source_rows[1:])
    candidates: list[list[tuple[int, slice]]] = []
    for trace in traces:
        options = []
        for first in range(trace.start, trace.stop - 2):
            start = int(times[first])
            if start < low or start + duration >= high:
                continue
            if start + min_span > _MAX_TICK:
                continue
            earliest = bisect_left(times, start + min_span, first + 2, trace.stop)
            first_descent = bisect_left(descents, first)
            for last in range(earliest, trace.stop):
                span = int(times[last]) - start
                if max_shift is not None and span - duration > max_shift:
                    break
                last_descent = bisect_left(descents, last, first_descent)
                if any(
                    _round_offset((int(times[row]) - start) * duration, span)
                    == _round_offset((int(times[row + 1]) - start) * duration, span)
                    for row in descents[first_descent:last_descent]
                ):
                    continue
                options.append((start, slice(first, last + 1)))
                break
        candidates.append(options)

    # Slice the complete ordering so a case without candidates still breaks adjacency.
    for index in rng.permutation(max(0, len(traces) - step.size + 1)):
        block = candidates[index : index + step.size]
        if not all(block):
            continue
        choices = [iter(options) for options in block]
        current = [next(options) for options in choices]
        while True:
            earliest = min(range(len(current)), key=lambda i: current[i][0])
            if max(start for start, _ in current) - current[earliest][0] <= duration:
                sequences = tuple(rows for _, rows in current)
                moved = approximated = 0
                for rows in sequences:
                    targets, rounded = _compress(times[rows], duration)
                    moved += int(np.count_nonzero(times[rows] != targets))
                    approximated += rounded
                    times[rows] = targets
                return _Cluster(sequences, duration), moved, approximated
            # The earliest start must advance before this block can fit a common interval.
            following = next(choices[earliest], None)
            if following is None:
                break
            current[earliest] = following
    raise ValueError(f"no cluster of {step.size} adjacent cases fits the configured limits")


def _isolated(
    times: np.ndarray,
    traces: tuple[slice, ...],
    case_index: int,
    neighbors: int,
    target: int,
    distance: int,
) -> bool:
    for index in range(
        max(0, case_index - neighbors), min(len(traces), case_index + neighbors + 1)
    ):
        trace = traces[index]
        stop = trace.stop - int(index == case_index)
        right = bisect_left(times, target, trace.start, stop)
        if (
            right < stop
            and int(times[right]) - target < distance
            or right > trace.start
            and target - int(times[right - 1]) < distance
        ):
            return False
    return True


def _inject_outlier(
    times: np.ndarray,
    traces: tuple[slice, ...],
    step: Outlier,
    unit: str,
    rng: np.random.Generator,
) -> _Outlier:
    delay, distance = _ticks(step.delay, unit), _ticks(step.min_distance, unit)
    low, high = _tick_window(step.injection_window, unit)
    last = int(times.max()) if len(times) else 0
    for index in rng.permutation(len(traces)):
        trace = traces[index]
        if trace.stop - trace.start < 2:
            continue
        row = trace.stop - 1
        before = int(times[row])
        target = before + delay
        if before < low or target >= high or target > last:
            continue
        if _isolated(times, traces, index, step.neighbor_cases, target, distance):
            times[row] = target
            return _Outlier(index, before, delay, distance, step.neighbor_cases)
    raise ValueError("no outlier fits the configured delay, local distance and time limits")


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
    traces: tuple[slice, ...],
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
                starts = [int(times[rows.start]) for rows in pattern.sequences]
                ends = [int(times[rows.stop - 1]) for rows in pattern.sequences]
                # The target duration already met the original ratio for every sequence.
                if max(starts) - min(starts) <= pattern.duration and all(
                    0 < end - start <= pattern.duration
                    for start, end in zip(starts, ends, strict=True)
                ):
                    region = PatternRegion(
                        "cluster",
                        _timestamp(min(starts), unit),
                        _timestamp(max(ends), unit),
                        tuple(event for rows in pattern.sequences for event in event_ids[rows]),
                        (step,),
                    )
                reason = "cluster sequences no longer satisfy the compression limits"
            else:
                row = traces[pattern.case_index].stop - 1
                target = int(times[row])
                if target - pattern.before >= pattern.delay and _isolated(
                    times,
                    traces,
                    pattern.case_index,
                    pattern.neighbors,
                    target,
                    pattern.min_distance,
                ):
                    stamp = _timestamp(target, unit)
                    region = PatternRegion("outlier", stamp, stamp, (event_ids[row],), (step,))
                reason = "outlier no longer satisfies the minimum delay or local isolation"
            if region is None:
                invalidated.append(InvalidatedPattern(step, reason))
            else:
                key = (region.kind, region.start, region.end, region.event_ids)
                if key in instances:
                    region = replace(region, steps=(*instances[key].steps, step))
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
