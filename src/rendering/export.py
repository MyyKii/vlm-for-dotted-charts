"""Explicit, traceable publication of clean chart PNGs and rendering metadata."""

import hashlib
import json
import os
import re
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from rendering.geometry import RENDERING_SCHEMA_VERSION
from rendering.renderer import (
    AXES_RECT,
    MAX_TIME_TICK_LABELS,
    RenderedChart,
    RenderStyle,
    render_charts,
)
from rendering.views import ChartInputs, ChartRole, EffectiveView, RenderRole, ViewSpec

DEFAULT_OUTPUT_ROOT = Path("data/generated/charts")
RENDERER_VERSION = 1
EXPORT_FILES = ("chart.png", "rendering.json")


def _stable_id(prefix: str, identity: dict) -> str:
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"{prefix}_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def variant_reference(inputs: ChartInputs) -> tuple[dict, dict]:
    """Return the stable variant identity and its recorded source provenance."""
    manifest = inputs.manifest
    source = manifest["source"]
    identity = {
        "dataset_id": manifest["dataset_id"],
        "variant_id": manifest["variant_id"],
        "split_group_id": manifest["split_group_id"],
        "variant_schema_version": manifest["schema_version"],
        "processed_sha256": source["processed_sha256"],
        "selected_baseline_sha256": source.get("selected_baseline_sha256"),
        "events_sha256": manifest["files"]["events.parquet"]["sha256"],
        "changes_sha256": manifest["files"]["changes.parquet"]["sha256"],
        "baseline_selection_method": source["selection"]["method"],
    }
    reference = {
        **identity,
        "directory": str(inputs.variant_dir),
        "manifest_file": "manifest.json",
        "processed_path": source["processed_path"],
        "resolved_processed_path": str(inputs.baseline_path),
    }
    for field in ("source_id", "source_sha256", "processed_metadata_sha256"):
        if field in source:
            reference[field] = source[field]
    return identity, reference


def _view_metadata(view: EffectiveView) -> dict:
    spec = view.spec
    start, end = view.time_bounds
    return {
        "mode": spec.mode,
        "requested_time_window_utc": [spec.start_utc.isoformat(), spec.end_utc.isoformat()]
        if spec.mode == "time_window"
        else None,
        "time_start_utc": start.isoformat(),
        "time_end_utc": end.isoformat(),
        "case_filter": list(spec.case_ids) if spec.case_ids is not None else None,
        "activity_filter": list(spec.activities) if spec.activities is not None else None,
        "injection_id": view.focus[0] if view.focus is not None else None,
        "region_id": view.focus[1] if view.focus is not None else None,
        "context_ns": spec.context.value if spec.context is not None else None,
        "ordered_case_ids": list(view.ordered_case_ids),
        "case_order_source": view.case_order_source,
    }


def injection_metadata(inputs: ChartInputs) -> list[dict]:
    """Return the injection fields recorded in an export."""
    return [
        {
            "injection_id": item["injection_id"],
            "pattern_type": item["pattern_type"],
            "target_regions": item["target_regions"],
            "changed_events": item["affected"]["event_count"],
        }
        for item in inputs.manifest["injections"]
    ]


def _chart_metadata(chart: RenderedChart, variant_identity: dict, shared: dict) -> dict:
    figure = chart.canvas.figure
    axes = figure.axes[0]
    style_metadata = shared["style"] | {
        "activity_colors": chart.activity_colors,
        "legend_displayed": chart.legend_displayed,
        "legend_activities": [label.get_text() for label in figure.legends[0].get_texts()]
        if chart.legend_displayed
        else [],
        "time_ticks": [
            {"date_num": float(position), "label": label.get_text()}
            for position, label in zip(axes.get_xticks(), axes.get_xticklabels(), strict=True)
        ],
        "time_tick_offset_label": axes.xaxis.offsetText.get_text(),
        "case_ticks": [
            {"row": row, "case_id": chart.view.ordered_case_ids[row]} for row in chart.case_ticks
        ],
    }
    geometry = chart.geometry.record
    view_id = _stable_id(
        "view",
        {
            "variant": variant_identity,
            "injections": shared["injections"],
            "view": shared["view"],
            "style": style_metadata,
            "geometry": geometry,
        },
    )
    digest_field = "selected_baseline_sha256" if chart.role == "baseline" else "events_sha256"
    input_digest = variant_identity[digest_field] or variant_identity["processed_sha256"]
    chart_id = _stable_id(chart.role, {"view_id": view_id, "input": input_digest})
    return shared | {
        "chart_id": chart_id,
        "view_id": view_id,
        "role": chart.role,
        "style": style_metadata,
        "geometry": geometry,
        "counts": asdict(chart.counts) | shared["counts"],
        "diagnostics": list(chart.diagnostics),
    }


def export_charts(
    inputs: ChartInputs,
    *,
    view: ViewSpec = ViewSpec(),
    role: RenderRole = "both",
    style: RenderStyle = RenderStyle(),
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> dict[ChartRole, Path]:
    """Explicitly save clean charts as PNG + JSON, reserving each output exclusively."""
    # Use the same dataset directory naming convention as the Phase-2 saver.
    dataset = re.sub(r"[^a-zA-Z0-9_-]+", "_", inputs.manifest["dataset_id"]).strip("_") or "dataset"
    parent = Path(output_root) / dataset / inputs.manifest["variant_id"]
    if parent.resolve().is_relative_to(inputs.variant_dir):
        raise ValueError(f"Chart output would modify the Phase-2 variant directory: {parent}")

    charts = render_charts(inputs, view=view, role=role, style=style)
    variant_identity, source_variant = variant_reference(inputs)
    effective_view = next(iter(charts.values())).view
    shared = {
        **{key: variant_identity[key] for key in ("dataset_id", "variant_id", "split_group_id")},
        "schema_version": RENDERING_SCHEMA_VERSION,
        "source_variant": source_variant,
        "injections": injection_metadata(inputs),
        "view": _view_metadata(effective_view),
        "style": {
            **asdict(style),
            "renderer_version": RENDERER_VERSION,
            "backend": "Agg",
            "software_versions": {
                name: version(name)
                for name in ("matplotlib", "pillow", "pandas", "numpy", "pyarrow")
            },
            "marker": "o",
            "marker_edge_width_pt": 0,
            "activity_color_source": effective_view.case_order_source,
            "title_displayed": False,
            "axes_rect_fraction": list(AXES_RECT),
            "max_time_tick_labels": MAX_TIME_TICK_LABELS,
        },
        "counts": {
            "filtering": {
                "time": view.mode != "full",
                "cases": view.case_ids is not None,
                "activities": view.activities is not None,
            },
        },
    }
    records = {
        item: _chart_metadata(chart, variant_identity, shared) for item, chart in charts.items()
    }
    outputs = {item: parent / record["chart_id"] for item, record in records.items()}
    for path in outputs.values():
        if os.path.lexists(path):
            raise FileExistsError(f"Chart output already exists: {path}")

    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".chart-", dir=parent) as directory:
        staged = Path(directory)
        for item, chart in charts.items():
            files = staged / item
            files.mkdir()
            png = chart.png_bytes()
            (files / "chart.png").write_bytes(png)
            records[item]["image_sha256"] = hashlib.sha256(png).hexdigest()
            (files / "rendering.json").write_text(
                json.dumps(
                    records[item], indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
                )
                + "\n",
                encoding="utf-8",
            )
        with ExitStack() as rollback:
            for path in outputs.values():
                path.mkdir()
                rollback.callback(path.rmdir)
            for item, path in outputs.items():
                for filename in EXPORT_FILES:
                    target = path / filename
                    os.link(staged / item / filename, target)
                    rollback.callback(target.unlink)
            rollback.pop_all()
    return outputs
