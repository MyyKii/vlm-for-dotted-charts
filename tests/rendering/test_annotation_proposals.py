import hashlib
import json

import pytest
from PIL import Image, ImageColor

from rendering.export import export_charts
from rendering.geometry import PixelGeometry, data_to_pixel
from rendering.overlays import draw_boxes
from rendering.renderer import RenderStyle
from rendering.views import ViewSpec, load_chart_inputs
from training.dataset import draft_dataset, load_dataset, prepare_review, save_review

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


@pytest.mark.parametrize(
    ("start", "end", "flags"),
    [
        ("08", "18", []),
        ("13", "18", ["gap_clipped", "missing_context_before"]),
        ("12", "18", ["missing_context_before"]),
        ("08", "13", ["gap_clipped", "missing_context_after"]),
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
    assert all(not sample.eligible for sample in load_dataset(path, root=tmp_path).samples)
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
    gap_path, batch_path, tmp_path
):
    pair = _export(tmp_path, gap_path, role="both")
    batch = _export(tmp_path, batch_path)["modified"]
    draft = _draft(tmp_path, pair["modified"], pair["baseline"], batch)
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(draft))
    original_draft = draft_path.read_bytes()
    positive_id, negative_id, ambiguous_id = (row["sample_id"] for row in draft["samples"])
    sample, review = prepare_review(draft, positive_id, root=tmp_path)
    proposed = draft["samples"][0]["proposals"][0]
    assert review[0]["label"] == proposed["label"]
    assert review[0]["bbox_xyxy"] == proposed["bbox_xyxy"]
    assert review[0]["visibility"] is None and review[0]["evidence"] == ""

    chart_hash = hashlib.sha256(sample.image_path.read_bytes()).hexdigest()
    with sample.load_image() as chart:
        with draw_boxes(chart, [(review[0]["bbox_xyxy"], "Proposal", "red")]) as marked:
            assert chart.tobytes() != marked.tobytes()
    assert hashlib.sha256(sample.image_path.read_bytes()).hexdigest() == chart_hash

    path = tmp_path / "dataset.json"
    with pytest.raises(ValueError, match="reviewed the whole chart"):
        save_review(path, draft, negative_id, [], whole_chart_reviewed=False, root=tmp_path)
    review[0].update(visibility="visible", evidence="  ")
    with pytest.raises(ValueError, match="requires a box and evidence"):
        save_review(path, draft, positive_id, review, whole_chart_reviewed=True, root=tmp_path)
    assert not path.exists()

    review[0]["bbox_xyxy"][0] += 1
    review[0]["evidence"] = "The event dots leave a blank band in the middle."
    review.append(
        {
            "instance_id": "additional-batch",
            "label": "batching",
            "visibility": "visible",
            "bbox_xyxy": [100, 100, 120, 140],
            "evidence": "Two rows have dots in a narrow vertical band.",
        }
    )
    assert save_review(
        path, draft, positive_id, review, whole_chart_reviewed=True, root=tmp_path
    ).eligible
    _, negative = prepare_review(draft, negative_id, root=tmp_path)
    assert negative == []
    assert save_review(
        path, draft, negative_id, negative, whole_chart_reviewed=True, root=tmp_path
    ).eligible
    _, ambiguous = prepare_review(draft, ambiguous_id, root=tmp_path)
    ambiguous[0]["visibility"] = "ambiguous"
    assert not save_review(
        path, draft, ambiguous_id, ambiguous, whole_chart_reviewed=True, root=tmp_path
    ).eligible

    published = load_dataset(path, root=tmp_path)
    positive, negative = published.select("train")
    assert [row.sample_id for row in (positive, negative)] == [positive_id, negative_id]
    assert [target.label for target in positive.targets] == ["temporal_gap", "batching"]
    assert positive.targets[0].bbox_xyxy == tuple(review[0]["bbox_xyxy"])
    assert positive.targets[0].bbox_xyxy != tuple(proposed["bbox_xyxy"])
    assert positive.targets[0].evidence == review[0]["evidence"]
    assert negative.targets == () and published.samples[2].instances[0].visibility == "ambiguous"
    assert all("proposals" not in row for row in json.loads(path.read_bytes())["samples"])
    assert draft_path.read_bytes() == original_draft
    assert json.dumps(draft).encode() == original_draft

    original = path.read_bytes()
    with pytest.raises(ValueError, match="same draft cohort"):
        save_review(
            path,
            draft | {"dataset_version": "other"},
            negative_id,
            [],
            whole_chart_reviewed=True,
            root=tmp_path,
        )
    assert path.read_bytes() == original
