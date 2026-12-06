"""Generate a series of injection variants and chart exports from a JSON plan."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from data.pattern_injection.engine import create_variant, save_variant, validate_seed
from rendering.export import export_charts
from rendering.renderer import RenderStyle
from rendering.views import RenderRole, ViewSpec, load_chart_inputs
from training.dataset import read_cohort_plan, split_targets


@dataclass(frozen=True)
class SeriesJob:
    recipe: list[dict]
    seed: int
    sample_cases: int | None
    view: ViewSpec
    role: RenderRole


@dataclass(frozen=True)
class SeriesPlan:
    source: Path
    provenance: dict
    variant_root: Path
    chart_root: Path
    style: RenderStyle
    jobs: list[SeriesJob]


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


def _read_plan(path: Path) -> SeriesPlan:
    plan = json.loads(path.read_bytes())
    source = Path(plan["input"])
    sidecar = source.with_suffix(".json")
    if not source.is_file() or not sidecar.is_file():
        raise ValueError(f"Expected a prepared Parquet file and its JSON sidecar at {source}")
    provenance = json.loads(sidecar.read_bytes())
    group = provenance.get("split_group_id")
    if not isinstance(group, str) or not group.strip():
        raise ValueError(f"Phase-1 provenance requires split_group_id at {sidecar}")
    if not isinstance(plan["jobs"], list) or not plan["jobs"]:
        raise ValueError("Expected a nonempty jobs list")
    jobs = []
    for index, entry in enumerate(plan["jobs"], 1):
        try:
            jobs.append(_read_job(entry))
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Job {index}: {error}") from error
    return SeriesPlan(
        source,
        provenance,
        Path(plan["variant_root"]),
        Path(plan["chart_root"]),
        RenderStyle(**plan.get("render_style", {})),
        jobs,
    )


def main(argv: list[str] | None = None) -> int:
    """Check a series plan or generate its artifacts using the existing pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        required=True,
        help="Per-source series plan. Repeat to check multiple plans together.",
    )
    parser.add_argument("--cohort", type=Path, help="Cohort target and split_groups JSON")
    parser.add_argument(
        "--dry-run", action="store_true", help="Check settings and show planned counts"
    )
    args = parser.parse_args(argv)
    context = str(args.cohort or args.config[0])
    try:
        groups, target = read_cohort_plan(args.cohort) if args.cohort else ({}, None)
        planned_by_group = Counter()
        source_splits = {}
        plans = {}
        for context in args.config:
            if context.resolve() in plans:
                raise ValueError("Pass each series plan only once")
            plan = plans[context.resolve()] = _read_plan(context)
            group = plan.provenance["split_group_id"]
            if target is not None:
                if group not in groups:
                    raise ValueError(f"No split assignment for {group!r}")
                for key in ("source_sha256", "processed_sha256"):
                    fingerprint = plan.provenance.get(key)
                    if (
                        fingerprint
                        and source_splits.setdefault(fingerprint, groups[group]) != groups[group]
                    ):
                        raise ValueError(f"Shared source crosses splits for {group!r}")
            planned_by_group[group] += len(plan.jobs) + sum(job.role == "both" for job in plan.jobs)
        variants = sum(len(plan.jobs) for plan in plans.values())
        print(f"Planned: {variants} variants, {planned_by_group.total()} chart exports", flush=True)
        planned_by_split = Counter()
        for group, count in sorted(planned_by_group.items()):
            split = groups.get(group)
            print(f"{group}{f' ({split})' if split else ''}: {count} planned", flush=True)
            if split is not None:
                planned_by_split[split] += count
        if target is not None:
            for split, expected in split_targets(target).items():
                count = planned_by_split[split]
                print(
                    f"{split}: {count} planned / {expected} target ({count - expected:+d})",
                    flush=True,
                )
        if args.dry_run:
            return 0

        for path, plan in plans.items():
            for index, job in enumerate(plan.jobs, 1):
                context = f"{path} · Job {index}/{len(plan.jobs)}"
                print(context, flush=True)
                events, manifest, changes = create_variant(
                    plan.source, job.recipe, sample_cases=job.sample_cases, seed=job.seed
                )
                variant = save_variant(events, manifest, changes, plan.variant_root)
                charts = export_charts(
                    load_chart_inputs(variant),
                    view=job.view,
                    role=job.role,
                    style=plan.style,
                    output_root=plan.chart_root,
                )
                for role, chart_path in charts.items():
                    print(f"{role}: {chart_path}", flush=True)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        print(f"{context}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
