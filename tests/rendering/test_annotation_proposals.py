import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image, ImageColor

from rendering.export import export_charts
from rendering.geometry import PixelGeometry, data_to_pixel
from rendering.overlays import draw_boxes
from rendering.renderer import RenderStyle
from rendering.review import (
    draft_dataset,
    open_or_create_draft,
    prepare_review,
    save_review,
)
from rendering.views import ViewSpec, load_chart_inputs
from training.dataset import load_dataset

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


def _export(root, variant, *, view=ViewSpec(), role="modified"):
    return export_charts(
        load_chart_inputs(variant), view=view, role=role, style=STYLE, output_root=root / "charts"
    )


def test_reopening_draft_reuses_proposals_and_keeps_saved_review(gap_path, tmp_path):
    chart = _export(tmp_path, gap_path)["modified"]
    path = tmp_path / "pilot" / "draft.json"
    options = {"root": tmp_path, "annotation_policy_version": "v1"}
    draft = open_or_create_draft(path, [chart], {"fixture-family": "train"}, **options)
    sample_id = draft["samples"][0]["sample_id"]
    _, review = prepare_review(draft, sample_id, root=tmp_path)
    review[0]["visibility"] = "visible"
    dataset_path = path.with_name("dataset.json")
    save_review(dataset_path, draft, sample_id, review, root=tmp_path, whole_chart_reviewed=True)
    saved_artifacts = (path.read_bytes(), dataset_path.read_bytes())

    reopened = open_or_create_draft(path, [tmp_path / "unavailable-chart"], {}, **options)

    assert reopened == draft
    assert (path.read_bytes(), dataset_path.read_bytes()) == saved_artifacts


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
                mode="time_window", start_utc="2026-01-01T08:00Z", end_utc="2026-01-01T11:00Z"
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
    centers = [data_to_pixel("2026-01-01T11:00Z", case, geometry) for case in cases]
    assert 12 <= x2 - x1 <= 14
    assert y1 <= min(y for _, y in centers) - 6
    assert y2 >= max(y for _, y in centers) + 6
    color = ImageColor.getrgb(record["style"]["activity_colors"]["Start"])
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
