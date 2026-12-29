import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import pytest

from dotted_charts.data import dataset
from dotted_charts.data.dataset import Review, load_dataset, save_reviewer_review
from dotted_charts.review import app as dashboard

_REPO = Path(__file__).resolve().parents[1]
_HF = "a" * 40


def test_git_exposes_only_dataset_scoped_jsonl_submissions():
    paths = [
        "reviews/dataset-v1/markus.jsonl",
        "reviews/markus.jsonl",
        "reviews/dataset-v1/markus.lock",
        "reviews/dataset-v1/images/large.png",
        "reviews/dataset-v1/notes.txt",
        "datasets/candidate/images/chart.png",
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
        "git_commit": "0" * 40,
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
    candidate, replay, work, release = (
        tmp_path / name for name in ("candidate", "replay", "reviews", "release")
    )
    args = ("--config", config, "--output")
    bad = _run("generate_dataset.py", *args, candidate)
    assert bad.returncode != 0 and "git_commit" in bad.stderr and not candidate.exists()
    settings["git_commit"] = commit
    config.write_text(json.dumps(settings))
    for target in (candidate, replay):
        run = _run("generate_dataset.py", *args, target)
        assert run.returncode == 0, run.stderr

    loaded = load_dataset(candidate)
    assert loaded.revision == load_dataset(replay).revision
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
    monkeypatch.setattr(dashboard, "create_app", Mock(return_value=launch))
    monkeypatch.setattr(
        sys,
        "argv",
        ["dotted_charts.review.app", "--dataset", str(candidate), "--reviews-dir", str(work)],
    )
    dashboard.main()
    assert dashboard.create_app.call_args.args == (loaded, work)
    launch.launch.assert_called_once()

    args = ("--dataset", candidate, "--reviews-dir", work, "--output", release)
    failure = _run("finalize_dataset.py", *args)
    assert failure.returncode != 0 and "missing reviews" in failure.stderr and not release.exists()
    saved = {}
    for group in loaded.groups:
        for chart in group.charts:
            review = Review(chart.id, chart.sha256, loaded.revision, "approved", "Checked", ())
            saved = save_reviewer_review(loaded, work, "markus", review, previous=saved)
    run = _run("finalize_dataset.py", *args)
    assert run.returncode == 0, run.stderr
    released = load_dataset(release, require_reviewed=True)
    assert released.review_base_revision == loaded.revision
    assert len(released.reviews) == 3
    assert not list((candidate / "reviews").iterdir())


@pytest.mark.parametrize(
    ("script", "function", "arguments", "call"),
    [
        (
            "generate_dataset.py",
            "publish_candidate",
            ["--dataset", "candidate", "--expected-parent", _HF],
            (Path("candidate"), "team/charts"),
        ),
        (
            "finalize_dataset.py",
            "publish_reviews",
            ["--reviews-dir", "submissions", "--base-revision", _HF],
            ("team/charts", Path("submissions")),
        ),
    ],
)
def test_explicit_hf_modes_delegate_to_existing_publishers(
    monkeypatch, capsys, script, function, arguments, call
):
    publish = Mock(return_value=_HF)
    monkeypatch.setattr(dataset, function, publish)
    path = _REPO / "scripts" / script
    monkeypatch.setattr(sys, "argv", [str(path), *arguments, "--publish-repo", "team/charts"])
    run_path(str(path), run_name="__main__")
    publish.assert_called_once_with(*call, expected_parent=_HF)
    assert _HF in capsys.readouterr().out
