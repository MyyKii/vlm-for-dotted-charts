"""Generate a series of injection variants and chart exports from a JSON plan."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from data.pattern_injection.engine import create_variant, save_variant, validate_seed
from rendering.export import export_charts
from rendering.renderer import RenderStyle
from rendering.views import RenderRole, ViewSpec, load_chart_inputs


@dataclass(frozen=True)
class SeriesJob:
    recipe: list[dict]
    seed: int
    sample_cases: int | None
    view: ViewSpec
    role: RenderRole


def _read_job(entry: dict) -> SeriesJob:
    if not isinstance(entry, dict):
        raise ValueError("Expected a JSON object")
    unknown = entry.keys() - {"recipe", "recipe_file", "seed", "sample_cases", "view", "role"}
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    if ("recipe" in entry) == ("recipe_file" in entry):
        raise ValueError("Choose exactly one of recipe or recipe_file")
    recipe = (
        json.loads(Path(entry["recipe_file"]).read_bytes())
        if "recipe_file" in entry
        else entry["recipe"]
    )
    if not isinstance(recipe, list) or not all(isinstance(item, dict) for item in recipe):
        raise ValueError("Expected an ordered recipe list")
    seed = entry.get("seed", 42)
    validate_seed(seed)
    sample_cases = entry.get("sample_cases")
    if sample_cases is not None and (type(sample_cases) is not int or sample_cases < 1):
        raise ValueError("sample_cases must be a positive integer")
    role = entry["role"]
    if role not in ("baseline", "modified", "both"):
        raise ValueError("role must be baseline, modified, or both")
    return SeriesJob(recipe, seed, sample_cases, ViewSpec(**entry["view"]), role)


def main(argv: list[str] | None = None) -> int:
    """Check a series plan or generate its artifacts using the existing pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Series plan, relative to the repository root"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Check settings and show planned counts"
    )
    args = parser.parse_args(argv)
    context = str(args.config)
    try:
        plan = json.loads(args.config.read_bytes())
        source = Path(plan["input"])
        if not source.is_file() or not source.with_suffix(".json").is_file():
            raise ValueError(f"Expected a prepared Parquet file and its JSON sidecar at {source}")
        variant_root, chart_root = Path(plan["variant_root"]), Path(plan["chart_root"])
        style = RenderStyle(**plan.get("render_style", {}))
        if not isinstance(plan["jobs"], list) or not plan["jobs"]:
            raise ValueError("Expected a nonempty jobs list")
        jobs = []
        for index, entry in enumerate(plan["jobs"], 1):
            context = f"Job {index}"
            jobs.append(_read_job(entry))
        chart_count = len(jobs) + sum(job.role == "both" for job in jobs)
        print(f"Planned: {len(jobs)} variants, {chart_count} chart exports", flush=True)
        if args.dry_run:
            return 0

        for index, job in enumerate(jobs, 1):
            context = f"Job {index}/{len(jobs)}"
            print(context, flush=True)
            events, manifest, changes = create_variant(
                source, job.recipe, sample_cases=job.sample_cases, seed=job.seed
            )
            variant = save_variant(events, manifest, changes, variant_root)
            charts = export_charts(
                load_chart_inputs(variant),
                view=job.view,
                role=job.role,
                style=style,
                output_root=chart_root,
            )
            for role, path in charts.items():
                print(f"{role}: {path}", flush=True)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        print(f"{context}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
