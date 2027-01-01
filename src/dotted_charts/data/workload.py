"""Local arrival-rate evidence shared by injection and natural detection."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

Direction = Literal["increase", "decrease"]
_TICKS_PER_SECOND = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}


@dataclass(frozen=True)
class WorkloadCriteria:
    window_size: int = 10
    min_rate_ratio: float = 2.0
    max_normalized_residual: float = 0.15
    min_angle_difference_deg: float = 15.0
    min_horizontal_diameters: float = 2.0
    min_vertical_diameters: float = 2.0

    def __post_init__(self) -> None:
        if type(self.window_size) is not int or self.window_size < 4:
            raise ValueError("workload window_size must be an integer of at least four")
        for field in (
            "min_rate_ratio",
            "max_normalized_residual",
            "min_angle_difference_deg",
            "min_horizontal_diameters",
            "min_vertical_diameters",
        ):
            value = getattr(self, field)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"workload {field} must be finite")
        if self.min_rate_ratio <= 1:
            raise ValueError("workload min_rate_ratio must be greater than one")
        if not 0 <= self.max_normalized_residual <= 1:
            raise ValueError("workload max_normalized_residual must be in [0, 1]")
        if not 0 <= self.min_angle_difference_deg < 90:
            raise ValueError("workload min_angle_difference_deg must be in [0, 90)")
        if min(self.min_horizontal_diameters, self.min_vertical_diameters) < 0:
            raise ValueError("workload minimum extents must be non-negative")


@dataclass(frozen=True)
class ArrivalTrend:
    rate: float
    residual: float
    intercept: float


@dataclass(frozen=True)
class WorkloadTransition:
    index: int
    before: ArrivalTrend
    after: ArrivalTrend

    @property
    def direction(self) -> Direction:
        return "increase" if self.after.rate > self.before.rate else "decrease"

    @property
    def ratio(self) -> float:
        return max(self.before.rate, self.after.rate) / min(self.before.rate, self.after.rate)

    @property
    def max_residual(self) -> float:
        return max(self.before.residual, self.after.residual)

    def kink_distance(self, starts: pd.DatetimeIndex, window_size: int) -> float:
        """Distance in Case indices from the fitted intersection to the boundary."""
        ticks = starts.asi8
        elapsed = (int(ticks[self.index]) - int(ticks[self.index - window_size])) / (
            _TICKS_PER_SECOND[starts.unit]
        )
        # Express both fits relative to the first start on the right, with Case index zero.
        left_at_boundary = self.before.intercept + self.before.rate * elapsed - window_size
        intersection_time = (left_at_boundary - self.after.intercept) / (
            self.after.rate - self.before.rate
        )
        intersection_case = self.after.intercept + self.after.rate * intersection_time
        return max(0.0, -1.0 - intersection_case, intersection_case)


@dataclass(frozen=True)
class ArrivalContrast:
    before: ArrivalTrend
    after: ArrivalTrend

    def ratio(self, direction: Direction) -> float:
        faster, slower = (
            (self.after, self.before) if direction == "increase" else (self.before, self.after)
        )
        return faster.rate / slower.rate


@dataclass(frozen=True)
class WorkloadEvidence:
    transition: WorkloadTransition
    inner: ArrivalContrast
    outer: ArrivalContrast

    def is_valid(self, criteria: WorkloadCriteria) -> bool:
        return _has_arrival_contrast(self.transition, (self.inner, self.outer), criteria)

    def follows_intermediate_regime(
        self, previous: WorkloadEvidence, criteria: WorkloadCriteria
    ) -> bool:
        # Both inner halves must sample between the proposed boundaries.
        if self.transition.index - previous.transition.index < criteria.window_size // 2:
            return False
        left, right = previous.inner.after, self.inner.before
        return (
            max(left.residual, right.residual) <= criteria.max_normalized_residual
            and max(left.rate, right.rate) / min(left.rate, right.rate) < criteria.min_rate_ratio
        )


def first_event_rows(events: pd.DataFrame, case_order: Sequence[str]) -> np.ndarray:
    """Return positional rows for actual first events, including those outside the plot."""
    fields = ["timestamp"]
    if "source_row" in events:
        fields.append("source_row")
    ordered = events[["case_id", *fields]].assign(position=np.arange(len(events)))
    first = ordered.sort_values(fields, kind="stable").drop_duplicates("case_id")
    return first.set_index("case_id").loc[list(case_order), "position"].to_numpy(dtype=int)


def case_runs(cases: set[str], source_case_order: Sequence[str]) -> Iterator[tuple[str, ...]]:
    """Partition selected cases at any omission from the source chronology."""
    run = []
    for case in source_case_order:
        if case in cases:
            run.append(case)
        elif run:
            yield tuple(run)
            run.clear()
    if run:
        yield tuple(run)


def _trend(times: pd.DatetimeIndex) -> ArrivalTrend | None:
    ticks = times.asi8
    if ticks[0] == ticks[-1]:
        return None
    # Subtract exact timestamps before converting to seconds, avoiding epoch cancellation.
    relative = np.array([int(tick) - int(ticks[0]) for tick in ticks], dtype=float)
    relative /= _TICKS_PER_SECOND[times.unit]
    indices = np.arange(len(times))
    fit = theilslopes(indices, relative)
    if not isfinite(fit.slope) or fit.slope <= 0:
        return None
    residual = np.median(np.abs(indices - (fit.intercept + fit.slope * relative)))
    return ArrivalTrend(float(fit.slope), float(residual / (len(times) - 1)), float(fit.intercept))


def arrival_transition(
    starts: pd.DatetimeIndex, index: int, criteria: WorkloadCriteria
) -> WorkloadTransition | None:
    size = criteria.window_size
    if not size <= index <= len(starts) - size:
        return None
    before, after = _trend(starts[index - size : index]), _trend(starts[index : index + size])
    if before and after:
        return WorkloadTransition(index, before, after)
    return None


def _half_window_contrasts(
    starts: pd.DatetimeIndex, index: int, size: int
) -> Iterator[ArrivalContrast | None]:
    half = size // 2
    # For odd windows the middle observation on each side stays in the full fit only.
    for left, right in (
        (starts[index - half : index], starts[index : index + half]),
        (starts[index - size : index - size + half], starts[index + size - half : index + size]),
    ):
        before, after = _trend(left), _trend(right)
        yield ArrivalContrast(before, after) if before and after else None


def _has_arrival_contrast(
    transition: WorkloadTransition,
    contrasts: Iterable[ArrivalContrast | None],
    criteria: WorkloadCriteria,
) -> bool:
    return (
        transition.max_residual <= criteria.max_normalized_residual
        and transition.ratio >= criteria.min_rate_ratio
        and all(
            contrast is not None and contrast.ratio(transition.direction) >= criteria.min_rate_ratio
            for contrast in contrasts
        )
    )


def has_arrival_contrast(
    starts: pd.DatetimeIndex, transition: WorkloadTransition, criteria: WorkloadCriteria
) -> bool:
    contrasts = _half_window_contrasts(starts, transition.index, criteria.window_size)
    return _has_arrival_contrast(transition, contrasts, criteria)


def workload_evidence(
    starts: pd.DatetimeIndex, index: int, criteria: WorkloadCriteria
) -> WorkloadEvidence | None:
    """Keep directional evidence even at positions that cannot yield a proposal."""
    transition = arrival_transition(starts, index, criteria)
    if transition is None or transition.ratio < criteria.min_rate_ratio:
        return None
    inner, outer = _half_window_contrasts(starts, index, criteria.window_size)
    if (
        inner
        and outer
        and min(inner.ratio(transition.direction), outer.ratio(transition.direction)) > 1
    ):
        return WorkloadEvidence(transition, inner, outer)
    return None


def workload_transition(
    starts: pd.DatetimeIndex, index: int, criteria: WorkloadCriteria
) -> WorkloadTransition | None:
    transition = arrival_transition(starts, index, criteria)
    if transition and has_arrival_contrast(starts, transition, criteria):
        return transition
    return None
