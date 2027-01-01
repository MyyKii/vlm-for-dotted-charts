"""Local arrival-rate evidence shared by injection and natural detection."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

Direction = Literal["increase", "decrease"]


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
    relative /= {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[times.unit]
    indices = np.arange(len(times))
    fit = theilslopes(indices, relative)
    if not isfinite(fit.slope) or fit.slope <= 0:
        return None
    residual = np.median(np.abs(indices - (fit.intercept + fit.slope * relative)))
    return ArrivalTrend(float(fit.slope), float(residual / (len(times) - 1)))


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


def has_arrival_contrast(
    starts: pd.DatetimeIndex, transition: WorkloadTransition, criteria: WorkloadCriteria
) -> bool:
    if (
        transition.max_residual > criteria.max_normalized_residual
        or transition.ratio < criteria.min_rate_ratio
    ):
        return False
    index, size = transition.index, criteria.window_size
    half = size // 2
    # For odd windows the middle observation on each side stays in the full fit only.
    for left, right in (
        (starts[index - half : index], starts[index : index + half]),
        (starts[index - size : index - size + half], starts[index + size - half : index + size]),
    ):
        before, after = _trend(left), _trend(right)
        if before is None or after is None:
            return False
        faster, slower = (after, before) if transition.direction == "increase" else (before, after)
        if faster.rate / slower.rate < criteria.min_rate_ratio:
            return False
    return True


def workload_transition(
    starts: pd.DatetimeIndex, index: int, criteria: WorkloadCriteria
) -> WorkloadTransition | None:
    transition = arrival_transition(starts, index, criteria)
    if transition and has_arrival_contrast(starts, transition, criteria):
        return transition
    return None
