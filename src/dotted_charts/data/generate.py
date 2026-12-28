"""Turn an event log into the clean PNGs and records for one dataset group."""

from collections.abc import Sequence
from hashlib import sha256
from importlib.metadata import version
from platform import python_version

import pandas as pd
from matplotlib import style as mpl_style

from dotted_charts.data.dataset import (
    _STANDARD_COLUMNS,
    Chart,
    ChartGroup,
    GenerationProvenance,
)
from dotted_charts.data.event_logs import EventLog
from dotted_charts.data.patterns import Batching, TemporalGap, inject_patterns
from dotted_charts.rendering.charts import ChartStyle, render_chart_pair


def generate_charts(
    log: EventLog,
    *,
    generation_id: str,
    source_ref: str,
    git_commit: str,
    seed: int,
    recipe: Sequence[TemporalGap | Batching] = (),
    case_ids: Sequence[str] | None = None,
    case_count: int | None = None,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp] | None = None,
    style: ChartStyle = ChartStyle(),
    natural_gaps: bool = False,
    natural_gap_min: str | pd.Timedelta = "30min",
    load_config_ref: str | None = None,
) -> tuple[ChartGroup, tuple[bytes, ...]]:
    """Use a safe source alias and full-log case ordinals in published metadata."""
    if load_config_ref is None and set(log.columns.values()) - _STANDARD_COLUMNS:
        raise ValueError("custom source columns require an approved load_config_ref")
    injected = inject_patterns(
        log.events, recipe, seed=seed, case_ids=case_ids, case_count=case_count
    )
    with mpl_style.context("default"):
        original, modified = render_chart_pair(
            injected.original,
            injected.modified,
            regions=injected.regions,
            window=window,
            style=style,
            natural_gaps=natural_gaps,
            natural_gap_min=natural_gap_min,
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
            effective_recipe.append(
                {
                    "kind": "temporal_gap",
                    "duration": step.duration.isoformat(),
                    "cutoff": step.cutoff.isoformat(),
                    "cutoff_unit": step.cutoff.unit,
                    "moved_count": int(applied.moved_count),
                }
            )
        else:
            effective_recipe.append(
                {
                    "kind": "batching",
                    "size": int(step.size),
                    "min_size": int(step.min_size),
                    "jitter": step.jitter.isoformat(),
                    "center": step.center.isoformat(),
                    "center_unit": step.center.unit,
                    "moved_count": int(applied.moved_count),
                }
            )

    provenance = GenerationProvenance(
        source_ref=source_ref,
        source_sha256=log.source_sha256,
        source_columns=dict(log.columns) if load_config_ref is None else None,
        source_timezone=log.source_timezone,
        load_config_ref=load_config_ref,
        git_commit=git_commit,
        software={
            "python": python_version(),
            **{
                name: version(name)
                for name in ("pandas", "pm4py", "lxml", "numpy", "matplotlib", "pillow")
            },
        },
        seed=int(seed),
        case_ordinals=ordinals,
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
                rendered.proposals,
            )
        )
        pngs.append(rendered.png)
    return ChartGroup(
        generation_id if recipe else None, log.source_group, provenance, tuple(charts)
    ), tuple(pngs)
