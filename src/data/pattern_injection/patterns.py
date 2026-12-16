"""Timestamp transformations; selection, validation, and persistence live in the engine."""

import pandas as pd

from data.event_logs.config import CASE_ID_COLUMN, TIMESTAMP_COLUMN
from data.event_logs.preprocessing import EVENT_ID_COLUMN


def _assign_timestamps(result: pd.DataFrame, mask: pd.Series, values: pd.Series) -> None:
    """Preserve input resolution when possible; promote explicitly for finer jitter."""
    try:
        compatible = values.array.as_unit(result[TIMESTAMP_COLUMN].dtype.unit, round_ok=False)
    except ValueError:
        result[TIMESTAMP_COLUMN] = result[TIMESTAMP_COLUMN].dt.as_unit("ns")
        compatible = values.array.as_unit("ns")
    result.loc[mask, TIMESTAMP_COLUMN] = compatible


def shift_suffix(
    frame: pd.DataFrame, parameters: dict, selection: dict, seed: int
) -> tuple[pd.DataFrame, list[dict]]:
    """Shift every event at/after the resolved cut-off; preserve all other values."""
    cutoff = pd.Timestamp(selection["resolved"]["cutoff_utc"])
    try:
        duration = pd.Timedelta(parameters["duration_minutes"], unit="min")
        if duration <= pd.Timedelta(0):
            raise ValueError("duration_minutes must resolve to a positive duration")
        result = frame.copy()
        mask = result[TIMESTAMP_COLUMN].ge(cutoff)
        _assign_timestamps(result, mask, result.loc[mask, TIMESTAMP_COLUMN] + duration)
        end = cutoff + duration
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Infeasible gap duration: {error}") from error
    return result, [
        {
            "region_id": "region_001",
            "coordinate_space": "final_event_log",
            "time_type": "interval",
            "start_utc": cutoff.isoformat(),
            "end_utc": end.isoformat(),
            "case_scope": {"type": "all"},
        }
    ]


def synchronize_events(
    frame: pd.DataFrame, parameters: dict, selection: dict, seed: int
) -> tuple[pd.DataFrame, list[dict]]:
    """Apply resolved order-preserving assignments, one eligible event per case."""
    resolved = selection["resolved"]
    assignments = {
        event_id: pd.Timestamp(timestamp)
        for event_id, timestamp in resolved["assigned_timestamps_utc"].items()
    }
    result = frame.copy()
    mask = result[EVENT_ID_COLUMN].isin(assignments)
    _assign_timestamps(result, mask, result.loc[mask, EVENT_ID_COLUMN].map(assignments))
    timestamps = list(assignments.values())
    start, latest = min(timestamps), max(timestamps)
    region = {
        "region_id": "region_001",
        "coordinate_space": "final_event_log",
        "case_scope": {"type": "selected", "case_ids": resolved["case_ids"]},
        "activity_scope": resolved["activities"],
    }
    if start == latest:
        region.update(time_type="instant", timestamp_utc=start.isoformat())
    else:
        try:
            end = latest + pd.Timedelta(1, unit="ns")
        except (ValueError, OverflowError) as error:
            raise ValueError("Batch region cannot include its latest timestamp") from error
        region.update(time_type="interval", start_utc=start.isoformat(), end_utc=end.isoformat())
    return result, [region]


def cluster_injection(
    frame: pd.DataFrame,
    parameters: dict,
    selection: dict,
    seed: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Compress all events of selected cases into [x_min, x_max] preserving order."""
    resolved = selection["resolved"]
    selected_cases = resolved["case_ids"]
    x_min = pd.Timestamp(resolved["x_min_utc"])
    x_max = pd.Timestamp(resolved["x_max_utc"])
    new_span = x_max - x_min
    result = frame.copy()

    for case_id in selected_cases:
        mask = result[CASE_ID_COLUMN] == case_id
        times = result.loc[mask, TIMESTAMP_COLUMN]
        t_start = times.min()
        t_end = times.max()
        old_span = t_end - t_start

        if old_span > pd.Timedelta(0):
            pct = (times - t_start) / old_span
            _assign_timestamps(result, mask, x_min + pct * new_span)
        else:
            result.loc[mask, TIMESTAMP_COLUMN] = x_min

    region = {
        "region_id": "region_001",
        "coordinate_space": "final_event_log",
        "time_type": "interval",
        "start_utc": x_min.isoformat(),
        "end_utc": (x_max + pd.Timedelta(1, unit="ns")).isoformat(),
        "case_scope": {"type": "selected", "case_ids": selected_cases},
    }
    return result, [region]



def outlier_injection(
    frame: pd.DataFrame,
    parameters: dict,
    selection: dict,
    seed: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Shift the last event of a random case far past the end of the log."""
    offset_minutes = parameters.get("offset_minutes", 10080)  # Default: +7 Tage
    result = frame.copy()

    resolved = selection.get("resolved", {})
    if "event_ids" in resolved and "case_ids" in resolved:
        case_id = resolved["case_ids"][0]
        event_id = resolved["event_ids"][0]
        mask = result[EVENT_ID_COLUMN] == event_id
    else:
        cases = sorted(result[CASE_ID_COLUMN].unique())
        case_id = pd.Series(cases).sample(1, random_state=seed).iloc[0]
        case_rows = result.loc[result[CASE_ID_COLUMN] == case_id]
        last_idx = case_rows[TIMESTAMP_COLUMN].idxmax()
        mask = result.index == last_idx

    new_ts = result[TIMESTAMP_COLUMN].max() + pd.Timedelta(minutes=offset_minutes)
    _assign_timestamps(result, mask, pd.Series(new_ts, index=result.index[mask]))

    region = {
        "region_id": "region_001",
        "coordinate_space": "final_event_log",
        "time_type": "instant",
        "timestamp_utc": new_ts.isoformat(),
        "case_scope": {"type": "selected", "case_ids": [case_id]},
    }
    return result, [region]


STRATEGIES = {
    "shift_suffix": shift_suffix,
    "synchronize_events": synchronize_events,
    "cluster_injection": cluster_injection,
    "outlier_injection": outlier_injection,
}