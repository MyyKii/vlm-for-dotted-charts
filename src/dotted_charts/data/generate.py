"""Turn an event log into the clean PNGs and records for one dataset group."""

from collections.abc import Sequence
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from urllib.parse import urlsplit

import pandas as pd
from matplotlib import style as mpl_style

from dotted_charts.data.dataset import (
    _STANDARD_COLUMNS,
    Chart,
    ChartGroup,
    GenerationProvenance,
    _read_json,
    rgb_hash,
    write_dataset,
)
from dotted_charts.data.event_logs import EventLog, case_starts, load_event_log
from dotted_charts.data.patterns import (
    Batching,
    Cluster,
    InjectionStep,
    Outlier,
    TemporalGap,
    TimeWindow,
    WorkloadChange,
    inject_patterns,
)
from dotted_charts.data.workload import WorkloadCriteria
from dotted_charts.rendering.charts import (
    _NATURAL_OUTLIER_MIN_PLOT_FRACTION,
    ChartStyle,
    render_chart_pair,
)


def generate_charts(
    log: EventLog,
    *,
    generation_id: str,
    source_ref: str,
    git_commit: str,
    seed: int,
    recipe: Sequence[InjectionStep] = (),
    case_ids: Sequence[str] | None = None,
    case_count: int | None = None,
    case_start_window: TimeWindow | None = None,
    case_event_window: TimeWindow | None = None,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp] | None = None,
    style: ChartStyle = ChartStyle(),
    natural_gaps: bool = False,
    natural_gap_min: str | pd.Timedelta = "30min",
    natural_outlier_min_distance_ratio: float | None = None,
    natural_workload_changes: bool = False,
    workload_criteria: WorkloadCriteria = WorkloadCriteria(),
    load_config_ref: str | None = None,
    git_dirty: bool | None = None,
) -> tuple[ChartGroup, tuple[bytes, ...]]:
    """Use a safe source alias and full-log case ordinals in published metadata."""
    if load_config_ref is None and set(log.columns.values()) - _STANDARD_COLUMNS:
        raise ValueError("custom source columns require an approved load_config_ref")
    with mpl_style.context("default"):
        injected = inject_patterns(
            log.events,
            recipe,
            seed=seed,
            case_ids=case_ids,
            case_count=case_count,
            case_start_window=case_start_window,
            case_event_window=case_event_window,
            window=window,
            style=style,
            workload_criteria=workload_criteria,
        )
        original, modified = render_chart_pair(
            injected.original,
            injected.modified if recipe else injected.original,
            regions=injected.regions,
            window=window,
            style=style,
            natural_gaps=natural_gaps,
            natural_gap_min=natural_gap_min,
            natural_outlier_min_distance_ratio=natural_outlier_min_distance_ratio,
            natural_workload_changes=natural_workload_changes,
            workload_criteria=workload_criteria,
            source_case_order=case_starts(log.events).index if natural_workload_changes else None,
        )
    selected = set(injected.selected_case_ids)
    ordinals = tuple(
        i for i, case in enumerate(sorted(log.events["case_id"].unique())) if case in selected
    )
    activity_count = injected.original["activity"].nunique()

    effective_recipe = []
    for applied in injected.effective_recipe:
        step = applied.parameters
        if isinstance(step, TemporalGap):
            record = {
                "kind": "temporal_gap",
                "duration": step.duration.isoformat(),
                "cutoff": step.cutoff.isoformat(),
                "cutoff_unit": step.cutoff.unit,
            }
        elif isinstance(step, Batching):
            record = {
                "kind": "batching",
                "size": int(step.size),
                "min_size": int(step.min_size),
                "jitter": step.jitter.isoformat(),
                "center": step.center.isoformat(),
                "center_unit": step.center.unit,
            }
        elif isinstance(step, Cluster):
            record = {
                "kind": "cluster",
                "target_unit": applied.cluster_moves[0][1].unit,
                "moves": [
                    {"event_row": row, "target": target.isoformat()}
                    for row, target in applied.cluster_moves
                ],
            }
            if step.min_points is not None:
                record["min_points"] = step.min_points
            if step.min_cases is not None:
                record["min_cases"] = step.min_cases
        elif isinstance(step, WorkloadChange):
            record = {
                "kind": "workload_change",
                "direction": step.direction,
                "start_index": step.start_index,
                "end_index": step.end_index,
                "rate_factor": step.rate_factor,
                "timestamp_unit": applied.workload_unit,
                "transition_rates": [
                    [change.before.rate, change.after.rate] if change else None
                    for change in applied.workload_transitions
                ],
            }
        else:
            record = {
                "kind": "outlier",
                "min_distance_ratio": step.min_distance_ratio,
                "offset": step.offset.isoformat(),
                "event_row": applied.event_row,
                "target": applied.target.isoformat(),
                "target_unit": applied.target.unit,
                "placement": applied.placement,
            }
        if isinstance(step, Batching) and step.max_shift is not None:
            record["max_shift"] = step.max_shift.isoformat()
        if isinstance(step, (TemporalGap, Batching, Outlier)) and step.injection_window is not None:
            record["injection_window"] = [
                endpoint.isoformat() for endpoint in step.injection_window
            ]
        record["moved_count"] = int(applied.moved_count)
        effective_recipe.append(record)

    start_window = injected.case_start_window
    event_window = injected.case_event_window
    uses_workload = natural_workload_changes or any(
        isinstance(step, WorkloadChange) for step in recipe
    )
    provenance = GenerationProvenance(
        source_ref=source_ref,
        source_sha256=log.source_sha256,
        source_columns=dict(log.columns) if load_config_ref is None else None,
        source_timezone=log.source_timezone,
        load_config_ref=load_config_ref,
        git_commit=git_commit,
        git_dirty=git_dirty,
        software={
            "python": python_version(),
            **{
                name: version(name)
                for name in ("pandas", "pm4py", "lxml", "numpy", "matplotlib", "pillow")
            },
            **(
                {"scipy": version("scipy")}
                if natural_outlier_min_distance_ratio is not None
                or uses_workload
                or any(isinstance(step, (Cluster, Outlier)) for step in recipe)
                else {}
            ),
        },
        seed=int(seed),
        case_ordinals=ordinals,
        case_start_window=(start_window[0].isoformat(), start_window[1].isoformat())
        if start_window is not None
        else None,
        case_event_window=(event_window[0].isoformat(), event_window[1].isoformat())
        if event_window is not None
        else None,
        recipe=tuple(effective_recipe),
        window=tuple(pd.Timestamp(endpoint).tz_convert("UTC").isoformat() for endpoint in window)
        if window
        else None,
        render={
            "marker_diameter_pt": style.marker_diameter_pt,
            "alpha": style.alpha,
            "palette": list(style.palette[:activity_count]) if style.palette is not None else None,
            "natural_gaps": natural_gaps,
            "natural_gap_min": pd.Timedelta(natural_gap_min).isoformat() if natural_gaps else None,
            **(
                {"workload": {**asdict(workload_criteria), "natural": natural_workload_changes}}
                if uses_workload
                else {}
            ),
            **(
                {
                    "natural_outlier_min_distance_ratio": natural_outlier_min_distance_ratio,
                    "natural_outlier_min_plot_fraction": _NATURAL_OUTLIER_MIN_PLOT_FRACTION,
                }
                if natural_outlier_min_distance_ratio is not None
                else {}
            ),
        },
    )
    outputs = (
        (("original", original), ("modified", modified)) if recipe else (("control", original),)
    )
    charts = []
    pngs = []
    for role, rendered in outputs:
        chart_id = f"{generation_id}-{role}" if recipe else generation_id
        charts.append(
            Chart(
                chart_id,
                role,
                f"images/{chart_id}.png",
                style.width,
                style.height,
                sha256(rendered.png).hexdigest(),
                tuple(proposal for proposal in rendered.proposals if proposal.bbox is not None),
                rgb_hash(rendered.png, chart_id, style.width, style.height),
            )
        )
        pngs.append(rendered.png)
    return ChartGroup(
        generation_id if recipe else None, log.source_group, provenance, tuple(charts)
    ), tuple(pngs)


def generate_dataset(config_path: Path, output: Path, *, git_commit: str, git_dirty: bool) -> None:
    """Translate a JSON configuration to the existing generation and storage interfaces."""
    config = _read_json(config_path.read_bytes(), config_path.name)
    if config.keys() != {"sources", "jobs", "splits"}:
        raise ValueError("config must contain exactly sources, jobs and splits")
    if not isinstance(config["sources"], dict) or not isinstance(config["jobs"], list):
        raise ValueError("config sources must be an object and jobs must be a list")
    if not isinstance(config["splits"], dict):
        raise ValueError("config splits must be an object")

    def jobs():
        logs = {}
        for number, job in enumerate(config["jobs"], start=1):
            try:
                options = {**job}
                source_ref = options.pop("source_ref")
                for field in ("case_ids", "case_start_window", "case_event_window", "window"):
                    if options.get(field) is not None and not isinstance(options[field], list):
                        raise ValueError(f"{field} must be a JSON array")
                if source_ref not in logs:
                    source_options = {**config["sources"][source_ref]}
                    source = source_options.pop("source")
                    if not isinstance(source, str):
                        raise ValueError("source must be a path or URL string")
                    if urlsplit(source).scheme not in {"http", "https"}:
                        source = config_path.parent / source
                    if "download_to" in source_options:
                        source_options["download_to"] = (
                            config_path.parent / source_options["download_to"]
                        )
                    logs[source_ref] = load_event_log(source, **source_options)
                steps = options.pop("recipe", [])
                if not isinstance(steps, list):
                    raise ValueError("recipe must be a JSON array")
                recipe = []
                for step in steps:
                    parameters = {**step}
                    match parameters.pop("kind"):
                        case "temporal_gap":
                            recipe.append(TemporalGap(**parameters))
                        case "batching":
                            recipe.append(Batching(**parameters))
                        case "cluster":
                            recipe.append(Cluster(**parameters))
                        case "outlier":
                            recipe.append(Outlier(**parameters))
                        case "workload_change":
                            recipe.append(WorkloadChange(**parameters))
                        case kind:
                            raise ValueError(f"unknown injection kind: {kind}")
                style = ChartStyle(**options.pop("style", {}))
                criteria = WorkloadCriteria(**options.pop("workload_criteria", {}))
                yield generate_charts(
                    logs[source_ref],
                    source_ref=source_ref,
                    git_commit=git_commit,
                    git_dirty=git_dirty,
                    recipe=recipe,
                    style=style,
                    workload_criteria=criteria,
                    **options,
                )
            except (KeyError, TypeError, ValueError, OSError) as error:
                raise ValueError(f"generation job {number}: {error}") from error

    write_dataset(output, jobs(), splits=config["splits"])
