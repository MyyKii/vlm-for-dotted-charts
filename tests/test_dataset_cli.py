import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import pytest

from dotted_charts.data import dataset
from dotted_charts.data.dataset import load_dataset
from dotted_charts.review import app as dashboard
from dotted_charts.review.annotations import make_review, open_annotations
from dotted_charts.review.store import load_review_pool, save_group_reviews

_REPO = Path(__file__).resolve().parents[1]
_HF = "a" * 40


def test_git_exposes_only_the_shared_review_file():
    paths = [
        "reviews/reviews.jsonl",
        "reviews/dataset-v1/reviews.jsonl",
        "reviews/dataset-v1/markus.jsonl",
        "reviews/markus.jsonl",
        "reviews/reviews.jsonl.lock",
        "reviews/dataset-v1/images/large.png",
        "reviews/dataset-v1/notes.txt",
        "datasets/local/images/chart.png",
        "data/raw/source.xes.gz",
    ]
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", *paths],
        cwd=_REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines() == paths[1:]


def _review(chart, entries):
    return make_review(
        chart,
        "Team Reviewer",
        {
            "id": chart.id,
            "decision": "approved",
            "annotations": [{**item, "bbox": list(item["bbox"])} for item in entries],
        },
    )


def _run(script, *args):
    return subprocess.run(
        [sys.executable, str(_REPO / "scripts" / script), *map(str, args)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_local_cli_pipeline(tmp_path, monkeypatch):
    for name in ("orders", "support"):
        rows = ["case_id,activity,timestamp"]
        for case in range(3):
            for activity, minute in zip("ABC", (case, 10 + case, 20 + case), strict=True):
                rows.append(
                    f"{case},{activity if name == 'orders' else 'X'},2025-01-01T00:{minute:02}:00Z"
                )
        (tmp_path / f"{name}.csv").write_text("\n".join(rows))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO, text=True).strip()
    config = tmp_path / "input.json"
    settings = {
        "sources": {
            name: {"source": f"{name}.csv", "source_group": name} for name in ("orders", "support")
        },
        "jobs": [
            {
                "source_ref": "orders",
                "generation_id": "pair",
                "seed": 42,
                "case_start_window": ["2025-01-01T00:00:00Z", "2025-01-01T00:03:00Z"],
                "case_count": 3,
                "recipe": [
                    {"kind": "temporal_gap", "duration": "2min", "cutoff": "2025-01-01T00:10:00Z"},
                    {
                        "kind": "batching",
                        "size": 3,
                        "min_size": 2,
                        "max_shift": "2min",
                        "injection_window": ["2025-01-01T00:12:00Z", "2025-01-01T00:15:00Z"],
                    },
                ],
                "window": ["2025-01-01T00:00:00Z", "2025-01-01T00:16:00Z"],
                "style": {"width": 640, "height": 320},
            },
            {
                "source_ref": "support",
                "generation_id": "control",
                "seed": 42,
                "case_count": 2,
                "case_event_window": ["2025-01-01T00:10:00Z", "2025-01-01T00:13:00Z"],
                "window": ["2025-01-01T00:00:00Z", "2025-01-01T00:30:00Z"],
                "natural_gaps": True,
                "natural_gap_min": "2min",
            },
        ],
        "splits": {"orders": "train", "support": "test"},
    }
    config.write_text(json.dumps(settings))
    local, replay = tmp_path / "new" / "nested" / "local", tmp_path / "replay"
    work = local / "reviews.jsonl"
    args = ("--config", config, "--output")
    for target in (local, replay):
        run = _run("generate_dataset.py", *args, target)
        assert run.returncode == 0, run.stderr

    loaded = load_dataset(local)
    original_manifest = (local / "charts.jsonl").read_bytes()
    repeated = _run("generate_dataset.py", *args, local)
    assert repeated.returncode != 0
    assert (local / "charts.jsonl").read_bytes() == original_manifest
    assert (local / "charts.jsonl").read_bytes() == (replay / "charts.jsonl").read_bytes()
    assert [c.role for g in loaded.groups for c in g.charts] == ["original", "modified", "control"]
    assert [s["kind"] for s in loaded.groups[0].provenance.recipe] == ["temporal_gap", "batching"]
    record = loaded.groups[0].provenance
    assert record.case_start_window == ("2025-01-01T00:00:00+00:00", "2025-01-01T00:03:00+00:00")
    assert record.case_ordinals == (0, 1, 2)
    assert record.recipe[1]["max_shift"] == "P0DT0H2M0S"
    assert record.recipe[1]["injection_window"] == [
        "2025-01-01T00:12:00+00:00",
        "2025-01-01T00:15:00+00:00",
    ]
    assert {p.kind for p in loaded.groups[0].charts[1].proposals if p.bbox} == {
        "temporal_gap",
        "batching",
    }
    assert loaded.groups[0].charts[0].width == 640
    assert loaded.groups[1].provenance.window is not None
    assert loaded.groups[1].provenance.case_event_window == (
        "2025-01-01T00:10:00+00:00",
        "2025-01-01T00:13:00+00:00",
    )
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=_REPO, text=True)
    assert all(g.provenance.git_commit == commit for g in loaded.groups)
    assert all(g.provenance.git_dirty is bool(status) for g in loaded.groups)

    launch = Mock()
    monkeypatch.setattr(dashboard, "reviewer_name", lambda _: "Team Reviewer")
    monkeypatch.setattr(dashboard, "create_app", Mock(return_value=launch))
    monkeypatch.setattr(
        sys,
        "argv",
        ["dotted_charts.review.app", "--dataset", str(local)],
    )
    dashboard.main()
    assert dashboard.create_app.call_args.args == (loaded, work, "Team Reviewer")
    launch.launch.assert_called_once()

    assert not work.exists()
    saved = {}
    for group in loaded.groups:
        records = [_review(chart, []) for chart in group.charts]
        saved = save_group_reviews(loaded, work, group, records, previous=saved)
    assert load_review_pool(loaded, work) == saved
    assert len(saved) == 3


def test_upload_cli_accepts_repository_override(monkeypatch, capsys):
    upload = Mock(return_value=_HF)
    monkeypatch.setattr(dataset, "upload_dataset", upload)
    path = _REPO / "scripts" / "upload_dataset.py"
    monkeypatch.setattr(sys, "argv", [str(path), "--dataset", "local", "--repo", "team/charts"])
    run_path(str(path), run_name="__main__")
    upload.assert_called_once_with(Path("local"), "team/charts")
    assert _HF in capsys.readouterr().out


def test_injection_recipe_and_manual_cluster_round_trip_through_cli_review(tmp_path):
    rows = ["case_id,activity,timestamp"]
    for case, minutes in (
        ("z", (0, 5, 19, 26)),
        ("a", (1, 6, 21, 28)),
        ("m", (2, 7, 22, 29)),
        ("x", (23, 32)),
        ("batch", (24, 45, 47, 48)),
        ("batch2", (25, 45, 47, 48)),
        # Coincident background pairs keep the outlier reference distances local.
        ("background", tuple(minute for minute in range(60, 481, 60) for _ in range(2))),
    ):
        for index, minute in enumerate(minutes):
            hour, minute = divmod(minute, 60)
            rows.append(f"{case},activity-{index},2025-01-01T{hour:02}:{minute:02}:00Z")
    (tmp_path / "source.csv").write_text("\n".join(rows))
    config = tmp_path / "input.json"
    config.write_text(
        json.dumps(
            {
                "sources": {"demo": {"source": "source.csv", "source_group": "demo"}},
                "jobs": [
                    {
                        "source_ref": "demo",
                        "generation_id": "mixed-patterns",
                        "seed": 12,
                        "style": {"width": 1600, "height": 320},
                        "recipe": [
                            {
                                "kind": "temporal_gap",
                                "duration": "2min",
                                "cutoff": "2025-01-01T00:30:00Z",
                                "injection_window": [
                                    "2025-01-01T00:30:00Z",
                                    "2025-01-01T00:31:00Z",
                                ],
                            },
                            {
                                "kind": "outlier",
                                "min_distance_ratio": 1.01,
                                "offset": "8min",
                                "injection_window": [
                                    "2025-01-01T00:34:00Z",
                                    "2025-01-01T00:44:00Z",
                                ],
                            },
                            {
                                "kind": "batching",
                                "size": 3,
                                "min_size": 2,
                                "max_shift": "2min",
                                "center": "2025-01-01T00:48:00Z",
                            },
                        ],
                    }
                ],
                "splits": {"demo": "train"},
            }
        )
    )
    local, replay = (tmp_path / name for name in ("local", "replay"))
    work = local / "reviews.jsonl"
    for output in (local, replay):
        run = _run("generate_dataset.py", "--config", config, "--output", output)
        assert run.returncode == 0, run.stderr

    loaded = load_dataset(local)
    assert (local / "charts.jsonl").read_bytes() == (replay / "charts.jsonl").read_bytes()
    (group,) = loaded.groups
    gap, outlier, batch = group.provenance.recipe
    assert batch["kind"] == "batching"
    assert gap["cutoff"] == "2025-01-01T00:30:00+00:00"
    assert outlier["event_row"] == 13
    assert outlier["placement"] == "internal"
    assert outlier["target_unit"] == "us"
    assert "scipy" in group.provenance.software
    original, modified = group.charts
    injected_kinds = {"temporal_gap", "batching", "outlier"}
    assert {p.kind for p in modified.proposals if p.bbox} == injected_kinds
    assert all(proposal.kind != "cluster" for proposal in modified.proposals)
    modified_entries = open_annotations(modified, None)
    modified_entries.append(
        {"kind": "cluster", "classification": "visible", "bbox": (110, 30, 180, 90)}
    )
    save_group_reviews(
        loaded,
        work,
        group,
        [_review(original, []), _review(modified, modified_entries)],
        previous={},
    )

    reviews = load_review_pool(loaded, work)
    assert {a.kind for a in reviews[modified.id].annotations} == injected_kinds | {"cluster"}
    negative = reviews[original.id]
    assert negative.decision == "approved" and not negative.annotations


def test_injected_cluster_round_trips_from_recipe_to_review(tmp_path):
    from datetime import UTC, datetime, timedelta

    start = datetime(2025, 1, 1, tzinfo=UTC)
    rows = ["case_id,activity,timestamp"]
    for case in range(100):
        for second in (case, 2400 + case, 2500 + case):
            rows.append(f"{case},work,{(start + timedelta(seconds=second)).isoformat()}")
    (tmp_path / "source.csv").write_text("\n".join(rows))
    config = tmp_path / "cluster.json"
    config.write_text(
        json.dumps(
            {
                "sources": {"demo": {"source": "source.csv", "source_group": "demo"}},
                "jobs": [
                    {
                        "source_ref": "demo",
                        "generation_id": "cluster",
                        "seed": 42,
                        "window": [start.isoformat(), (start + timedelta(minutes=30)).isoformat()],
                        "recipe": [{"kind": "cluster", "min_points": 30, "min_cases": 8}],
                    }
                ],
                "splits": {"demo": "train"},
            }
        )
    )
    local = tmp_path / "local"
    run = _run("generate_dataset.py", "--config", config, "--output", local)
    assert run.returncode == 0, run.stderr
    loaded = load_dataset(local)
    (group,) = loaded.groups
    (step,) = group.provenance.recipe
    assert step["kind"] == "cluster"
    assert (step["min_points"], step["min_cases"]) == (30, 8)
    assert step["moved_count"] == len(step["moves"]) >= 30
    assert len({move["event_row"] // 3 for move in step["moves"]}) >= 8
    assert len({move["event_row"] for move in step["moves"]}) == len(step["moves"])
    assert all(
        start < datetime.fromisoformat(move["target"]) < start + timedelta(minutes=30)
        for move in step["moves"]
    )
    original, modified = group.charts
    assert original.proposals == ()
    (proposal,) = modified.proposals
    assert proposal.kind == "cluster"
    left, top, right, bottom = proposal.bbox
    assert 0 < left < right < modified.width and 0 < top < bottom < modified.height
    adjusted = (left - 1, top - 1, right + 1, bottom + 1)
    entries = [{"kind": "cluster", "classification": "visible", "bbox": adjusted}]
    saved = save_group_reviews(
        loaded,
        local / "reviews.jsonl",
        group,
        [_review(original, []), _review(modified, entries)],
        previous={},
    )
    assert saved[modified.id].annotations[0].bbox == adjusted

    manifest = local / "charts.jsonl"
    record = json.loads(manifest.read_text())
    stored_step = record["provenance"]["recipe"][0]
    stored_step["min_cases"] = stored_step["moved_count"] + 1
    manifest.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="cluster min_cases"):
        load_dataset(local)

    stored_step["min_cases"] = 8
    moves = stored_step["moves"]
    moves[1]["event_row"] = moves[0]["event_row"]
    manifest.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="duplicate cluster event row"):
        load_dataset(local)
