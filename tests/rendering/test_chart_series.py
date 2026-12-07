import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_chart_series.py"


def test_comparison_training_plan_budgets_500_new_exports():
    plan_path = SCRIPT.parents[1] / "configs" / "series" / "bpic2012-temporal-gap-batching-v1.json"
    plan = json.loads(plan_path.read_bytes())
    jobs = plan["jobs"]
    assert plan["input"] == "data/processed/BPI_Challenge_2012.parquet"
    assert plan["chart_root"] == "data/generated/charts/bpic2012-temporal-gap-batching-v1"
    assert len({job["seed"] for job in jobs}) == len(jobs)
    assert Counter(job["role"] for job in jobs) == {"both": 175, "modified": 75, "baseline": 75}
    assert Counter(tuple(item["preset"] for item in job["recipe"]) for job in jobs) == {
        ("gap_medium",): 100,
        ("batch_small",): 100,
        ("batch_small", "gap_medium"): 50,
        (): 75,
    }
    assert sum(1 + (job["role"] == "both") for job in jobs) == 500


def test_comparison_validation_plan_budgets_63_bpic2013_exports():
    configs = SCRIPT.parents[1] / "configs" / "series"
    plan = json.loads((configs / "bpic2013-incidents-temporal-gap-batching-v1.json").read_bytes())
    training = json.loads((configs / "bpic2012-temporal-gap-batching-v1.json").read_bytes())
    jobs = plan["jobs"]
    assert plan["input"] == "data/processed/BPI_Challenge_2013_incidents.parquet"
    assert plan["chart_root"] != training["chart_root"]
    assert plan["render_style"] == training["render_style"]
    assert len({job["seed"] for job in jobs}) == len(jobs)
    assert Counter(job["role"] for job in jobs) == {"both": 22, "modified": 10, "baseline": 9}
    assert Counter(tuple(item["preset"] for item in job["recipe"]) for job in jobs) == {
        ("gap_medium",): 13,
        ("batch_small",): 13,
        ("batch_small", "gap_medium"): 6,
        (): 9,
    }
    assert sum(1 + (job["role"] == "both") for job in jobs) == 63


@pytest.fixture
def series_plan(source_path, tmp_path):
    recipe_path = tmp_path / "control.json"
    recipe_path.write_text("[]", encoding="utf-8")
    view = {
        "mode": "time_window",
        "start_utc": "2026-01-01T08:00:00Z",
        "end_utc": "2026-01-01T22:00:00Z",
    }
    return {
        "input": str(source_path),
        "variant_root": str(tmp_path / "variants"),
        "chart_root": str(tmp_path / "charts"),
        "render_style": {"width_px": 600, "height_px": 300},
        "jobs": [
            {
                "seed": 51,
                "role": "both",
                "view": view,
                "recipe": [
                    {"preset": "gap_medium", "target": {"cutoff_utc": "2026-01-01T12:00:00Z"}}
                ],
            },
            {"role": "modified", "view": view, "recipe_file": str(recipe_path)},
        ],
    }


def _run_plan(tmp_path, plan, *options):
    config = tmp_path / "series.json"
    config.write_text(json.dumps(plan), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(config), *options],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_dry_run_counts_exports_without_writing(series_plan, tmp_path):
    result = _run_plan(tmp_path, series_plan, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "Planned: 2 variants, 3 chart exports" in result.stdout
    assert not (tmp_path / "charts").exists()
    assert not (tmp_path / "variants").exists()


def test_series_exports_inline_and_referenced_recipes(series_plan, tmp_path):
    result = _run_plan(tmp_path, series_plan)
    assert result.returncode == 0, result.stderr
    manifests = list((tmp_path / "variants").glob("*/*/manifest.json"))
    sidecars = list((tmp_path / "charts").glob("*/*/*/rendering.json"))
    assert len(manifests) == 2
    assert len(sidecars) == 3
    records = [json.loads(path.read_bytes()) for path in sidecars]
    assert sorted(record["role"] for record in records) == ["baseline", "modified", "modified"]
    assert all(record["view"]["mode"] == "time_window" for record in records)


def test_invalid_later_job_fails_before_writing(series_plan, tmp_path):
    series_plan["jobs"][1]["recipe"] = []
    result = _run_plan(tmp_path, series_plan)
    assert result.returncode == 1
    assert "Job 2: Choose exactly one of recipe or recipe_file" in result.stderr
    assert not (tmp_path / "variants").exists()


def test_cohort_counts_both_roles_and_reports_shortfalls(series_plan, tmp_path):
    cohort = tmp_path / "cohort.json"
    cohort.write_text(
        json.dumps(
            {
                "target_train_charts": 500,
                "split_groups": {
                    "fixture-family": "train",
                    "other": "validation",
                    "held-out": "test",
                },
            }
        )
    )
    result = _run_plan(tmp_path, series_plan, "--cohort", str(cohort), "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "fixture-family (train): 3 planned" in result.stdout
    assert "train: 3 planned / 500 target (-497)" in result.stdout
    assert "validation: 0 planned / 63 target (-63)" in result.stdout
    assert "test: 0 planned / 62 target (-62)" in result.stdout
    assert not (tmp_path / "variants").exists() and not (tmp_path / "charts").exists()

    cohort.write_text(
        json.dumps({"target_train_charts": 500, "split_groups": {"fixture-family": "train"}})
    )
    result = _run_plan(tmp_path, series_plan, "--cohort", str(cohort), "--dry-run")
    assert result.returncode == 1
    assert "separate source groups" in result.stderr


def test_cross_split_source_in_later_plan_stops_generation(series_plan, source_path, tmp_path):
    other_source = source_path.with_name("duplicate.parquet")
    other_source.write_bytes(source_path.read_bytes())
    provenance = json.loads(source_path.with_suffix(".json").read_bytes())
    other_source.with_suffix(".json").write_text(
        json.dumps(provenance | {"split_group_id": "other", "processed_file": other_source.name})
    )
    second = tmp_path / "second.json"
    second.write_text(json.dumps(series_plan | {"input": str(other_source)}))
    cohort = tmp_path / "cohort.json"
    cohort.write_text(
        json.dumps(
            {
                "target_train_charts": 5000,
                "split_groups": {
                    "fixture-family": "train",
                    "other": "validation",
                    "held-out": "test",
                },
            }
        )
    )
    result = _run_plan(tmp_path, series_plan, "--config", str(second), "--cohort", str(cohort))
    assert result.returncode == 1
    assert "Shared source crosses splits" in result.stderr
    assert not (tmp_path / "variants").exists() and not (tmp_path / "charts").exists()
