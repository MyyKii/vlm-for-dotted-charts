import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image, ImageColor

from data.pattern_injection.engine import create_variant, save_variant
from rendering.export import export_charts
from rendering.geometry import PixelGeometry, data_to_pixel
from rendering.overlays import draw_boxes
from rendering.proposals import _natural_gap_intervals, chart_proposals
from rendering.renderer import RenderStyle
from rendering.review import (
    carry_forward_reviews,
    draft_dataset,
    open_or_create_draft,
    prepare_review,
    read_review_progress,
    save_review,
)
from rendering.views import ViewSpec, load_chart_inputs
from training.dataset import checked_box, load_dataset

STYLE = RenderStyle(700, 420, 144, marker_size=36, alpha=1, palette="tab10")


def _draft(root, *directories):
    return draft_dataset(
        directories,
        {"fixture-family": "train"},
        root=root,
        dataset_version="review-v1",
        annotation_policy_version="v1",
        include_proposals=True,
    )


def _export(root, variant, *, view=ViewSpec(), role="modified", style=STYLE):
    return export_charts(
        load_chart_inputs(variant), view=view, role=role, style=style, output_root=root / "charts"
    )


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        ([], []),
        (["09:00:00"], []),
        (["09:00:00", "09:00:00"], []),
        (["09:00:00", "09:29:59"], []),
        (["09:30:00", "09:00:00"], [("09:00:00", "09:30:00", 30)]),
        (
            ["10:20:00", "09:40:00", "09:42:00", "09:00:00", "09:40:00"],
            [("09:00:00", "09:40:00", 40), ("09:42:00", "10:20:00", 38)],
        ),
    ],
)
def test_natural_gap_intervals(times, expected):
    timestamps = pd.to_datetime([f"2026-01-01T{time}Z" for time in times], utc=True)
    assert [
        (start.strftime("%H:%M:%S"), end.strftime("%H:%M:%S"), duration_ns)
        for start, end, duration_ns in _natural_gap_intervals(pd.Series(timestamps))
    ] == [(start, end, pd.Timedelta(minutes=minutes).value) for start, end, minutes in expected]


def test_natural_gap_uses_saved_baseline_not_its_modified_partner(gap_path, tmp_path):
    spec = ViewSpec(mode="time_window", start_utc="2026-01-01T12:00Z", end_utc="2026-01-01T14:00Z")
    charts = _export(tmp_path, gap_path, view=spec, role="both")
    baseline, modified = (
        json.loads((charts[role] / "rendering.json").read_bytes())
        for role in ("baseline", "modified")
    )
    assert baseline["counts"]["events"] == 3 and modified["counts"]["events"] == 0

    (proposal,) = chart_proposals(baseline, load_chart_inputs, natural_gaps=True)
    assert proposal["source"] == "natural_gap" and proposal["duration_seconds"] == 3600
    assert proposal["start_utc"] == "2026-01-01T12:00:00+00:00"
    assert proposal["end_utc"] == "2026-01-01T13:00:00+00:00"
    assert "injection_id" not in proposal and proposal["flags"] == []
    geometry = PixelGeometry.from_metadata(baseline)
    left, top, _, bottom = geometry.record["plot_rect_px"]
    right, _ = data_to_pixel(proposal["end_utc"], geometry.ordered_case_ids[0], geometry)
    assert proposal["bbox_xyxy"] == pytest.approx((left, top, right, bottom))
    with Image.open(charts["baseline"] / "chart.png") as image:
        assert image.convert("RGB").getpixel(
            (int((left + right) / 2), int((top + bottom) / 2))
        ) == (
            255,
            255,
            255,
        )
    assert chart_proposals(modified, load_chart_inputs, natural_gaps=True) == chart_proposals(
        modified, load_chart_inputs
    )


@pytest.mark.parametrize(
    ("view", "starts", "ends"),
    [
        (ViewSpec(), [8, 10, 12, 13, 14, 16, 18], [10, 12, 13, 14, 16, 18, 19]),
        (ViewSpec(case_ids=["case-a"]), [8, 12], [12, 18]),
        (ViewSpec(activities=["Work"]), [10, 12], [12, 14]),
    ],
)
def test_control_gaps_follow_view_filters_and_have_stable_ids(
    control_path, tmp_path, view, starts, ends
):
    chart = _export(tmp_path, control_path, view=view)["modified"]
    record = json.loads((chart / "rendering.json").read_bytes())
    proposals = chart_proposals(record, load_chart_inputs, natural_gaps=True)
    assert [pd.Timestamp(proposal["start_utc"]).hour for proposal in proposals] == starts
    assert [pd.Timestamp(proposal["end_utc"]).hour for proposal in proposals] == ends
    assert len({proposal["proposal_id"] for proposal in proposals}) == len(starts)
    assert proposals == chart_proposals(record, load_chart_inputs, natural_gaps=True)


def test_batch_chart_also_proposes_an_exact_30_minute_natural_gap(source_path, tmp_path):
    recipe = [
        {
            "preset": "batch_small",
            "parameters": {"num_events": 2, "jitter_seconds": 0},
            "target": {
                "event_ids": ["case-a-End", "case-c-End"],
                "center_utc": "2026-01-01T17:30Z",
            },
        }
    ]
    variant = save_variant(*create_variant(source_path, recipe), tmp_path / "injected")
    view = ViewSpec(mode="time_window", start_utc="2026-01-01T17:15Z", end_utc="2026-01-01T18:01Z")
    chart = _export(tmp_path, variant, view=view)["modified"]
    record = json.loads((chart / "rendering.json").read_bytes())
    batch, gap = chart_proposals(record, load_chart_inputs, natural_gaps=True)
    assert [batch] == chart_proposals(record, load_chart_inputs)
    assert batch["label"] == "batching" and batch["bbox_xyxy"] is not None
    assert gap["label"] == "temporal_gap" and gap["duration_seconds"] == 1800
    assert gap["start_utc"] == "2026-01-01T17:30:00+00:00"
    assert gap["end_utc"] == "2026-01-01T18:00:00+00:00"
    assert gap["bbox_xyxy"] is not None


@pytest.mark.parametrize("separate_gap", [False, True])
def test_natural_gaps_skip_overlaps_but_can_touch_an_injected_gap(
    source_path, tmp_path, separate_gap
):
    recipe = [
        {
            "preset": "batch_small",
            "parameters": {"num_events": 2, "jitter_seconds": 0},
            "target": {
                "event_ids": ["case-a-Work", "case-b-Work"],
                "center_utc": "2026-01-01T09:30Z",
            },
        },
        {"preset": "gap_medium", "target": {"cutoff_utc": "2026-01-01T12:00Z"}},
    ]
    variant = save_variant(*create_variant(source_path, recipe), tmp_path / "injected")
    view = ViewSpec(
        mode="time_window",
        start_utc="2026-01-01T09:00Z",
        end_utc="2026-01-01T15:01Z" if separate_gap else "2026-01-01T14:01Z",
    )
    chart = _export(tmp_path, variant, view=view)["modified"]
    record = json.loads((chart / "rendering.json").read_bytes())
    batch, injected_gap = chart_proposals(record, load_chart_inputs)
    proposals = chart_proposals(record, load_chart_inputs, natural_gaps=True)
    assert proposals[:2] == [batch, injected_gap]
    assert batch["bbox_xyxy"] is not None and injected_gap["bbox_xyxy"] is not None
    if separate_gap:
        (_, _, gap) = proposals
        assert gap["label"] == "temporal_gap" and gap["source"] == "natural_gap"
        assert gap["start_utc"] == "2026-01-01T14:00:00+00:00"
        assert gap["end_utc"] == "2026-01-01T15:00:00+00:00"
    else:
        assert len(proposals) == 2


def test_natural_gap_boxes_keep_subpixel_width_and_skip_hidden_events(control_path, tmp_path):
    view = ViewSpec(mode="time_window", start_utc="2026-01-01T00:00Z", end_utc="2030-01-01T00:00Z")
    for alpha in (1, 0):
        chart = _export(tmp_path, control_path, view=view, style=replace(STYLE, alpha=alpha))[
            "modified"
        ]
        record = json.loads((chart / "rendering.json").read_bytes())
        proposals = chart_proposals(record, load_chart_inputs, natural_gaps=True)
        if alpha == 0:
            assert proposals == []
        else:
            assert len(proposals) == 7
            for proposal in proposals:
                left, _, right, _ = checked_box(proposal["bbox_xyxy"], (700, 420))
                assert 0 < right - left < 1


def test_missing_baseline_requires_source_only_when_natural_gaps_are_enabled(
    gap_path, source_path, tmp_path
):
    chart = _export(tmp_path, gap_path, role="baseline")["baseline"]
    record = json.loads((chart / "rendering.json").read_bytes())
    source_path.unlink()
    assert chart_proposals(record, lambda _: pytest.fail("Loaded a disabled proposal source")) == []
    with pytest.raises(ValueError, match="Cannot reproduce the saved view.*baseline"):
        chart_proposals(record, load_chart_inputs, natural_gaps=True)


def test_reopening_draft_reuses_proposals_and_keeps_saved_review(gap_path, tmp_path):
    chart = _export(tmp_path, gap_path)["modified"]
    path = tmp_path / "pilot" / "draft.json"
    options = {"root": tmp_path, "annotation_policy_version": "v1"}
    draft = open_or_create_draft(path, [chart], {"fixture-family": "train"}, **options)
    del draft["proposal_settings"]
    path.write_text(json.dumps(draft))
    sample_id = draft["samples"][0]["sample_id"]
    _, review = prepare_review(draft, sample_id, root=tmp_path)
    review[0]["visibility"] = "visible"
    dataset_path = path.with_name("dataset.json")
    save_review(dataset_path, draft, sample_id, review, root=tmp_path, whole_chart_reviewed=True)
    saved_artifacts = (path.read_bytes(), dataset_path.read_bytes())

    reopened = open_or_create_draft(
        path,
        [tmp_path / "unavailable-chart"],
        {},
        **options,
        natural_gap_groups=("fixture-family",),
    )

    assert reopened == draft
    assert (path.read_bytes(), dataset_path.read_bytes()) == saved_artifacts


def test_new_proposal_draft_carries_reviews_and_publishes_without_proposal_settings(
    control_path, tmp_path
):
    pair = _export(tmp_path, control_path, role="both")
    blank = _export(
        tmp_path,
        control_path,
        view=ViewSpec(
            mode="time_window", start_utc="2026-01-01T01:00Z", end_utc="2026-01-01T02:00Z"
        ),
    )["modified"]
    charts = [*pair.values(), blank]
    groups = {"fixture-family": "train", "other-family": "validation"}
    options = {"root": tmp_path, "annotation_policy_version": "v1"}
    old_path = tmp_path / "v1" / "draft.json"
    old = open_or_create_draft(old_path, charts, groups, **options)
    sample_id = old["samples"][0]["sample_id"]
    annotation = {
        "instance_id": "manual",
        "label": "temporal_gap",
        "visibility": "visible",
        "bbox_xyxy": [100, 100, 150, 200],
    }
    previous_dataset = old_path.with_name("dataset.json")
    save_review(
        previous_dataset, old, sample_id, [annotation], root=tmp_path, whole_chart_reviewed=True
    )
    old_bytes = previous_dataset.read_bytes()

    path = tmp_path / "v2" / "draft.json"
    draft = open_or_create_draft(
        path, charts, groups, **options, natural_gap_groups=("fixture-family",)
    )
    assert old["proposal_settings"]["natural_gaps"]["split_group_ids"] == []
    assert draft["proposal_settings"]["natural_gaps"] == {
        "split_group_ids": ["fixture-family"],
        "rule": "natural_temporal_gap_v1",
        "min_duration_seconds": 1800,
    }
    assert [len(row["proposals"]) for row in draft["samples"]] == [7, 7, 0]
    assert all(sample.targets == () for sample in load_dataset(path, root=tmp_path).samples)
    dataset_path = path.with_name("dataset.json")
    progress = carry_forward_reviews(dataset_path, draft, previous_dataset, root=tmp_path)
    assert progress == read_review_progress(dataset_path, draft)
    assert "proposal_settings" not in progress
    assert all("proposals" not in row for row in progress["samples"])
    assert progress["samples"][0]["instances"] == [annotation]
    assert [row["review_status"] for row in progress["samples"]] == [
        "verified",
        "pending",
        "pending",
    ]
    assert previous_dataset.read_bytes() == old_bytes

    draft_without_matching_groups = draft_dataset(
        [pair["modified"]],
        groups,
        dataset_version="v3",
        **options,
        natural_gap_groups=("other-family",),
    )
    assert draft_without_matching_groups["samples"][0]["proposals"] == []


@pytest.mark.parametrize(
    ("start", "end", "flags"),
    [
        ("08", "18", []),
        ("13", "18", ["gap_clipped", "missing_context_before"]),
        ("12", "18", ["missing_context_before"]),
        ("08", "13", ["gap_clipped", "missing_context_after"]),
        ("12", "14", ["missing_context_before", "missing_context_after"]),
        ("08", "12", ["gap_clipped", "missing_context_after"]),
        ("14", "18", ["gap_clipped", "missing_context_before"]),
    ],
)
def test_gap_clips_to_plot_and_flags_missing_context(gap_path, tmp_path, start, end, flags):
    spec = ViewSpec(
        mode="time_window", start_utc=f"2026-01-01T{start}:00Z", end_utc=f"2026-01-01T{end}:00Z"
    )
    chart = _export(tmp_path, gap_path, view=spec)["modified"]
    record = json.loads((chart / "rendering.json").read_text())
    geometry = PixelGeometry.from_metadata(record)
    sample = _draft(tmp_path, chart)["samples"][0]
    (proposal,) = sample["proposals"]
    assert sample["image_sha256"] == record["image_sha256"]
    assert sample["review_status"] == "pending" and sample["instances"] == []
    assert proposal["label"] == "temporal_gap" and proposal["flags"] == flags
    assert (proposal["injection_id"], proposal["region_id"]) == ("inj_001", "region_001")
    assert _draft(tmp_path, chart)["samples"][0]["proposals"] == [proposal]
    if (start, end) == ("12", "14"):
        assert record["counts"]["events"] == 0
    if max("12", start) >= min("14", end):
        assert proposal["bbox_xyxy"] is None
        return
    case = geometry.ordered_case_ids[0]
    x1, _ = data_to_pixel(f"2026-01-01T{max('12', start)}:00Z", case, geometry)
    x2, _ = data_to_pixel(f"2026-01-01T{min('14', end)}:00Z", case, geometry)
    _, top, _, bottom = geometry.record["plot_rect_px"]
    assert proposal["bbox_xyxy"] == pytest.approx((x1, top, x2, bottom))
    with Image.open(chart / "chart.png") as image:
        assert image.convert("RGB").getpixel((int((x1 + x2) / 2), int((top + bottom) / 2))) == (
            255,
            255,
            255,
        )


@pytest.mark.parametrize(
    ("spec", "cases"),
    [
        (ViewSpec(), ("case-a", "case-c")),
        (ViewSpec(case_ids=["case-a", "case-b"]), ("case-a",)),
        (ViewSpec(activities=["Work"]), ()),
        (
            ViewSpec(
                mode="time_window", start_utc="2026-01-01T08:00Z", end_utc="2026-01-01T17:00Z"
            ),
            (),
        ),
    ],
)
def test_exact_batch_uses_marker_extent_and_visible_event_ids(batch_path, tmp_path, spec, cases):
    chart = _export(tmp_path, batch_path, view=spec)["modified"]
    record = json.loads((chart / "rendering.json").read_text())
    geometry = PixelGeometry.from_metadata(record)
    (proposal,) = _draft(tmp_path, chart)["samples"][0]["proposals"]
    assert proposal["label"] == "batching"
    assert ("filtered_batch_events" in proposal["flags"]) == (len(cases) < 2)
    if not cases:
        assert proposal["bbox_xyxy"] is None
        return
    x1, y1, x2, y2 = proposal["bbox_xyxy"]
    # A size of 36 at 144 DPI gives a twelve-pixel marker diameter.
    centers = [data_to_pixel("2026-01-01T17:00Z", case, geometry) for case in cases]
    assert 12 <= x2 - x1 <= 14
    assert y1 <= min(y for _, y in centers) - 6
    assert y2 >= max(y for _, y in centers) + 6
    color = ImageColor.getrgb(record["style"]["activity_colors"]["End"])
    with Image.open(chart / "chart.png") as image:
        for x, y in centers:
            assert x1 < x < x2 and y1 < y < y2
            assert image.getpixel((int(x), int(y)))[:3] == color


def test_draft_guard_applies_to_proposals_and_empty_lists(gap_path, control_path, tmp_path):
    pair = _export(tmp_path, gap_path, role="both")
    control = _export(tmp_path, control_path)["modified"]
    draft = _draft(tmp_path, pair["modified"], pair["baseline"], control)
    assert [len(row["proposals"]) for row in draft["samples"]] == [1, 0, 0]
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(draft))
    assert all(not sample.is_resolved for sample in load_dataset(path, root=tmp_path).samples)
    for row in draft["samples"]:
        row["review_status"] = "verified"
        path.write_text(json.dumps(draft))
        with pytest.raises(ValueError, match="Draft proposals.*require pending review"):
            load_dataset(path, root=tmp_path)
        row["review_status"] = "pending"


def test_proposals_require_bound_png_and_variant(batch_path, tmp_path):
    chart = _export(tmp_path, batch_path)["modified"]
    sidecar = chart / "rendering.json"
    original = sidecar.read_bytes()
    record = json.loads(original)
    record["source_variant"]["events_sha256"] = "0" * 64
    sidecar.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Source variant differs"):
        _draft(tmp_path, chart)
    sidecar.write_bytes(original)
    with (chart / "chart.png").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="PNG hash"):
        _draft(tmp_path, chart)


def test_review_publishes_instances_and_preserves_original_proposals(
    gap_path, batch_path, tmp_path, monkeypatch
):
    pair = _export(tmp_path, gap_path, role="both")
    batch = _export(tmp_path, batch_path, view=ViewSpec(activities=["Work"]))["modified"]
    draft = _draft(tmp_path, pair["modified"], pair["baseline"], batch)
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(draft))
    original_draft = draft_path.read_bytes()
    positive_id, negative_id, unboxed_id = (row["sample_id"] for row in draft["samples"])
    sample, review = prepare_review(draft, positive_id, root=tmp_path)
    proposed = draft["samples"][0]["proposals"][0]
    assert review[0]["label"] == proposed["label"]
    assert review[0]["bbox_xyxy"] == proposed["bbox_xyxy"]
    assert review[0]["visibility"] is None and "evidence" not in review[0]

    chart_hash = hashlib.sha256(sample.image_path.read_bytes()).hexdigest()
    with sample.load_image() as chart:
        with draw_boxes(chart, [(review[0]["bbox_xyxy"], "Proposal", "red")]) as marked:
            assert chart.tobytes() != marked.tobytes()
    assert hashlib.sha256(sample.image_path.read_bytes()).hexdigest() == chart_hash

    path = tmp_path / "dataset.json"
    with pytest.raises(ValueError, match="reviewed the whole chart"):
        save_review(path, draft, negative_id, [], whole_chart_reviewed=False, root=tmp_path)
    _, unboxed = prepare_review(draft, unboxed_id, root=tmp_path)
    assert unboxed[0]["bbox_xyxy"] is None
    for decision in ("visible", "partial", "hard_negative"):
        unboxed[0]["visibility"] = decision
        with pytest.raises(ValueError, match="requires a box"):
            save_review(path, draft, unboxed_id, unboxed, whole_chart_reviewed=True, root=tmp_path)
    assert not path.exists()

    review[0]["visibility"] = "visible"
    review[0]["bbox_xyxy"][0] += 1
    review.append(
        {
            "instance_id": "additional-batch",
            "label": "batching",
            "visibility": "hard_negative",
            "bbox_xyxy": [100, 100, 120, 140],
        }
    )
    assert save_review(
        path, draft, positive_id, review, whole_chart_reviewed=True, root=tmp_path
    ).is_resolved
    _, negative = prepare_review(draft, negative_id, root=tmp_path)
    assert negative == []
    assert save_review(
        path, draft, negative_id, negative, whole_chart_reviewed=True, root=tmp_path
    ).is_resolved
    box = (100.0, 110.0, 130.0, 170.0)
    unboxed[0]["bbox_xyxy"] = box
    unboxed[0]["visibility"] = "partial"
    assert save_review(
        path, draft, unboxed_id, unboxed, whole_chart_reviewed=True, root=tmp_path
    ).is_resolved
    (reopened,) = load_dataset(path, root=tmp_path).select("train", [unboxed_id])
    assert reopened.targets[0].bbox_xyxy == box
    unboxed[0]["visibility"] = "rejected"
    assert save_review(
        path, draft, unboxed_id, unboxed, whole_chart_reviewed=True, root=tmp_path
    ).is_resolved

    published = load_dataset(path, root=tmp_path)
    positive, negative, rejected = published.select("train")
    assert [row.sample_id for row in (positive, negative, rejected)] == [
        positive_id,
        negative_id,
        unboxed_id,
    ]
    assert [target.label for target in positive.targets] == ["temporal_gap"]
    assert positive.instances[1].bbox_xyxy == (100, 100, 120, 140)
    assert positive.instances[1].visibility == "hard_negative"
    assert positive.targets[0].bbox_xyxy == tuple(review[0]["bbox_xyxy"])
    assert positive.targets[0].bbox_xyxy != tuple(proposed["bbox_xyxy"])
    assert negative.targets == rejected.targets == ()
    assert (
        rejected.instances[0].visibility == "rejected" and rejected.instances[0].bbox_xyxy is None
    )
    rows = json.loads(path.read_bytes())["samples"]
    assert all("proposals" not in row for row in rows)
    assert set(rows[0]["instances"][0]) == {"instance_id", "label", "visibility", "bbox_xyxy"}
    assert draft_path.read_bytes() == original_draft
    assert json.dumps(draft).encode() == original_draft

    original = path.read_bytes()
    reordered = list(reversed(draft["samples"]))
    extra_metadata = [reordered[-1] | {"unexpected": True}, *draft["samples"][1:]]
    for changed in (
        draft | {"dataset_version": "other"},
        draft | {"samples": reordered},
        draft | {"samples": extra_metadata},
    ):
        with pytest.raises(ValueError, match="same draft cohort"):
            save_review(path, changed, negative_id, [], whole_chart_reviewed=True, root=tmp_path)
    assert path.read_bytes() == original

    lock = path.with_name(".dataset.json.lock")
    lock.touch()
    with pytest.raises(FileExistsError):
        save_review(path, draft, negative_id, [], whole_chart_reviewed=True, root=tmp_path)
    assert path.read_bytes() == original
    lock.unlink()

    def fail_publication(staged, destination):
        assert staged.read_bytes() and destination == path
        raise OSError("simulated publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_publication)
        with pytest.raises(OSError, match="simulated publication failure"):
            save_review(path, draft, negative_id, [], whole_chart_reviewed=True, root=tmp_path)
    assert path.read_bytes() == original and not lock.exists()

    unexpected_proposals = json.loads(original)
    unexpected_proposals["samples"][0]["proposals"] = []
    path.write_text(json.dumps(unexpected_proposals))
    with pytest.raises(ValueError, match="same draft cohort"):
        save_review(path, draft, negative_id, [], whole_chart_reviewed=True, root=tmp_path)
