import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_chart_series.py"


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
