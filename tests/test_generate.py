import json
from dataclasses import replace
from io import BytesIO

import pandas as pd
import pytest
from matplotlib import rc_context, rcParams
from PIL import Image

from dotted_charts.data.dataset import load_dataset, write_dataset
from dotted_charts.data.event_logs import load_event_log
from dotted_charts.data.generate import generate_charts, generate_dataset
from dotted_charts.data.patterns import Outlier, TemporalGap
from dotted_charts.rendering.charts import ChartStyle
from dotted_charts.review.annotations import open_annotations


def test_natural_outlier_in_control_survives_round_trip_as_unconfirmed_proposal(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(
        "case_id,activity,timestamp\n"
        "a,dense,2025-01-01T10:00:10Z\n"
        "a,dense,2025-01-01T10:00:11Z\n"
        "a,dense,2025-01-01T10:00:12Z\n"
        "b,isolated,2025-01-01T10:00:11Z\n"
    )
    config = tmp_path / "input.json"
    config.write_text(
        json.dumps(
            {
                "sources": {"demo": {"source": source.name, "source_group": "demo"}},
                "jobs": [
                    {
                        "source_ref": "demo",
                        "generation_id": "control",
                        "seed": 7,
                        "style": {"width": 420, "height": 240},
                        "window": ["2025-01-01T10:00:00Z", "2025-01-01T10:01:00Z"],
                        "natural_outlier_min_distance_ratio": 1.5,
                    }
                ],
                "splits": {"demo": "train"},
            }
        )
    )
    root = tmp_path / "dataset"
    generate_dataset(config, root, git_commit="a" * 40, git_dirty=False)
    loaded = load_dataset(root)
    (group,) = loaded.groups
    (chart,) = group.charts
    (proposal,) = chart.proposals
    (draft,) = open_annotations(chart, None)

    assert group.provenance.render["natural_outlier_min_distance_ratio"] == 1.5
    assert group.provenance.render["natural_outlier_min_plot_fraction"] == 0.05
    assert "scipy" in group.provenance.software
    assert (chart.role, proposal.kind, proposal.origin) == ("control", "outlier", "natural")
    assert draft["bbox"] == proposal.bbox and draft["bbox"] is not None
    assert draft["classification"] == "visible"
    assert not (root / "reviews.jsonl").exists()


@pytest.mark.parametrize(
    "ambient_style",
    [{}, {"axes.grid": True, "text.color": "purple", "font.family": "monospace"}],
    ids=["default", "changed-style"],
)
def test_generated_pair_round_trip_keeps_clean_bytes_and_effective_provenance(
    tmp_path, ambient_style
):
    raw = tmp_path / "private-source.csv"
    raw.write_text(
        "case_id,activity,timestamp,secret\n"
        "private-case-01,start,2025-01-01T10:00:00Z,private-value\n"
        "private-case-02,end,2025-01-01T11:00:00Z,private-value\n"
        "private-case-02,finish,2025-01-01T12:00:00Z,private-value\n",
        encoding="utf-8",
    )
    log = load_event_log(raw, source_group="orders")
    generated = generate_charts(
        log,
        generation_id="view-01",
        source_ref="source-01",
        git_commit="a" * 40,
        seed=7,
        recipe=[TemporalGap("30min", "2025-01-01T11:00:00.000000001Z")],
        style=ChartStyle(width=321, height=179),
        natural_gaps=True,
        window=("2025-01-01T09:00:00Z", "2025-01-01T13:00:00Z"),
    )
    root = tmp_path / "dataset"
    write_dataset(root, [generated], splits={"orders": "train"})
    loaded = load_dataset(root)

    (group,) = loaded.groups
    assert group == generated[0]
    assert [chart.role for chart in group.charts] == ["original", "modified"]
    assert group.provenance.case_ordinals == (0, 1)
    assert group.provenance.source_sha256 == log.source_sha256
    assert group.provenance.recipe[0]["cutoff"] == "2025-01-01T11:00:00.000000001+00:00"
    assert group.provenance.recipe[0]["cutoff_unit"] == "ns"
    assert group.provenance.window == ("2025-01-01T09:00:00+00:00", "2025-01-01T13:00:00+00:00")
    for chart, png in zip(group.charts, generated[1], strict=True):
        assert (root / chart.path).read_bytes() == png
        with Image.open(BytesIO(png)) as image:
            assert image.size == (321, 179)
    metadata = (root / "charts.jsonl").read_text()
    assert len(metadata.splitlines()) == 1
    for private in ("private-case", "private-value", "private-source.csv"):
        assert private not in metadata
    assert {path.name for path in root.iterdir()} == {
        "charts.jsonl",
        "splits.json",
        "images",
        "README.md",
    }
    provenance = group.provenance
    step = provenance.recipe[0]
    original_cases = sorted(log.events["case_id"].unique())
    with rc_context(ambient_style):
        before = {key: rcParams[key] for key in ambient_style}
        _, replayed_pngs = generate_charts(
            log,
            generation_id="view-01",
            source_ref="source-01",
            git_commit="a" * 40,
            seed=provenance.seed,
            recipe=[
                TemporalGap(
                    step["duration"], pd.Timestamp(step["cutoff"]).as_unit(step["cutoff_unit"])
                )
            ],
            case_ids=[original_cases[index] for index in provenance.case_ordinals],
            style=ChartStyle(width=321, height=179),
            natural_gaps=True,
            window=provenance.window,
        )
        assert {key: rcParams[key] for key in ambient_style} == before
    assert replayed_pngs == generated[1]
    with pytest.raises(FileExistsError):
        write_dataset(root, [generated], splits=loaded.splits)


def test_custom_source_columns_require_an_approved_configuration_reference(tmp_path):
    raw = tmp_path / "source.csv"
    raw.write_text("secret_case,activity,timestamp\na,start,2025-01-01T10:00:00Z\n")
    log = load_event_log(raw, source_group="orders", columns={"case_id": "secret_case"})
    config = dict(
        generation_id="control",
        source_ref="source-01",
        git_commit="a" * 40,
        seed=3,
        style=ChartStyle(width=321, height=179),
    )
    with pytest.raises(ValueError, match="load_config_ref"):
        generate_charts(log, **config)

    (group, pngs) = generate_charts(log, load_config_ref="approved-mapping-01", **config)
    assert group.provenance.load_config_ref == "approved-mapping-01"
    assert group.provenance.source_columns is None
    assert group.pair_id is None
    assert len(pngs) == 1
    assert group.charts[0].role == "control"
    assert log.events.timestamp.iloc[0] == pd.Timestamp("2025-01-01T10:00:00Z")


def test_temporal_gap_injection_window_is_recorded_in_effective_provenance(tmp_path):
    raw = tmp_path / "source.csv"
    raw.write_text(
        "case_id,activity,timestamp\n"
        "a,start,2025-01-01T09:00:00Z\n"
        "a,mid,2025-01-01T10:00:00Z\n"
        "b,work,2025-01-01T10:30:00Z\n"
        "b,end,2025-01-01T12:00:00Z\n",
        encoding="utf-8",
    )
    log = load_event_log(raw, source_group="orders")
    window = ("2025-01-01T10:00:00Z", "2025-01-01T11:30:00Z")
    group, _ = generate_charts(
        log,
        generation_id="gap-window",
        source_ref="source-01",
        git_commit="a" * 40,
        seed=5,
        recipe=[TemporalGap("30min", injection_window=window)],
        style=ChartStyle(width=321, height=179),
        window=window,
    )
    step = group.provenance.recipe[0]
    assert step["injection_window"] == [
        "2025-01-01T10:00:00+00:00",
        "2025-01-01T11:30:00+00:00",
    ]
    cutoff = pd.Timestamp(step["cutoff"])
    assert pd.Timestamp(window[0]) <= cutoff < pd.Timestamp(window[1])


@pytest.mark.parametrize("explicit_window", [False, True])
def test_outlier_fallback_records_placement_and_renders_a_visible_marker(tmp_path, explicit_window):
    source = tmp_path / "source.csv"
    source.write_text(
        "case_id,activity,timestamp\n"
        "a,start,2025-01-01T10:00:00Z\n"
        "a,work,2025-01-01T10:00:01Z\n"
        "a,work,2025-01-01T10:00:09Z\n"
        "a,finish,2025-01-01T10:00:10Z\n"
    )
    log = load_event_log(source, source_group="demo")
    window = ("2025-01-01T10:00:00+00:00", "2025-01-01T10:00:30+00:00") if explicit_window else None
    options = dict(
        generation_id="outlier-01",
        source_ref="source-01",
        git_commit="a" * 40,
        seed=7,
        style=ChartStyle(width=420, height=240),
        window=window,
    )
    group, pngs = generate_charts(log, recipe=[Outlier(2, "20s")], **options)
    root = tmp_path / "dataset"
    write_dataset(root, [(group, pngs)], splits={"demo": "train"})
    (loaded,) = load_dataset(root).groups
    assert loaded == group
    assert group.provenance.window == window
    assert "scipy" in group.provenance.software
    (step,) = group.provenance.recipe
    assert step["placement"] == "fallback"
    assert step["target"] == "2025-01-01T10:00:30+00:00"
    assert step["event_row"] == 3
    assert group.charts[0].proposals == ()
    (proposal,) = group.charts[1].proposals
    assert proposal.kind == "outlier" and proposal.bbox is not None
    assert ("clipped" in proposal.issues) == explicit_window

    replay = [Outlier(step["min_distance_ratio"], step["offset"])]
    assert generate_charts(log, recipe=replay, case_ids=["a"], **options) == (group, pngs)

    old_step = {
        "kind": "outlier",
        "moved_count": 1,
        "delay": "PT20S",
        "min_distance": "PT1S",
        "neighbor_cases": 1,
        "event_row": 3,
    }
    legacy = replace(group, provenance=replace(group.provenance, recipe=(old_step,)))
    with pytest.raises(ValueError, match="invalid effective recipe fields"):
        write_dataset(tmp_path / "legacy", [(legacy, pngs)], splits={"demo": "train"})


def test_offscreen_injection_stays_in_provenance_without_a_proposed_box(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(
        "case_id,activity,timestamp\na,start,2025-01-01T10:00:00Z\na,end,2025-01-01T11:00:00Z\n"
    )
    log = load_event_log(source, source_group="demo")
    generated = generate_charts(
        log,
        generation_id="offscreen",
        source_ref="demo",
        git_commit="a" * 40,
        seed=7,
        recipe=[TemporalGap("30min", "2025-01-01T10:30:00Z")],
        window=("2025-01-01T09:55:00Z", "2025-01-01T10:20:00Z"),
        style=ChartStyle(width=420, height=240),
    )
    root = tmp_path / "dataset"
    write_dataset(root, [generated], splits={"demo": "train"})
    (group,) = load_dataset(root).groups
    assert group.provenance.recipe[0]["kind"] == "temporal_gap"
    assert group.charts[1].proposals == ()
