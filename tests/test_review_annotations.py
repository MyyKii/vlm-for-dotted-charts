import pytest

from dotted_charts.data.dataset import Chart, PatternAnnotation
from dotted_charts.rendering.annotations import AnnotationProposal
from dotted_charts.review.annotations import (
    annotation_at,
    box_from_clicks,
    displayed_image_point,
    edit_annotation,
    make_review,
    open_annotations,
)

_CHART = Chart(
    "chart",
    "control",
    "images/chart.png",
    300,
    180,
    "a" * 64,
    (AnnotationProposal("temporal_gap", "natural", (30, 20, 200, 150)),),
)


def test_reverse_corner_clicks_include_the_last_pixels():
    assert box_from_clicks(_CHART, [299, 179], [20, 30]) == (20, 30, 300, 180)
    assert box_from_clicks(_CHART, [0, 0], [0, 0]) == (0, 0, 1, 1)
    with pytest.raises(ValueError):
        box_from_clicks(_CHART, [300, 10], [0, 0])


@pytest.mark.parametrize(
    ("viewport", "last", "outside"),
    [
        ((200, 90), (174.875, 89.875), [(175, 89), (174, 90), (24.875, 0)]),
        ((150, 100), (149.875, 94.875), [(150, 94), (149, 95), (0, 4.875)]),
        ((500, 300), (399.75, 239.75), [(400, 239), (399, 240), (99.75, 60)]),
    ],
)
def test_display_coordinates_include_last_pixel_but_reject_letterbox(viewport, last, outside):
    assert displayed_image_point(_CHART, (*last, *viewport)) == (299, 179)
    for point in outside:
        assert displayed_image_point(_CHART, (*point, *viewport)) is None


def test_draft_supports_hit_testing_add_correct_and_delete():
    entries = open_annotations(_CHART, None)
    box = box_from_clicks(_CHART, [10, 10], [39, 39])
    entries = edit_annotation(entries, None, _CHART, "batching", "hard_negative", box)
    assert annotation_at(entries, (35, 25)) == 1  # More specific overlapping box.
    entries = edit_annotation(entries, 0, _CHART, "batching", "partial", (50.0, 30.0, 220.0, 140.0))
    assert annotation_at(entries, (100, 50)) == 0
    assert annotation_at(entries, (220, 60)) is None
    with pytest.raises(ValueError):
        edit_annotation(entries, 0, _CHART, "batching", "visible", (20.5, 0, 301, 10))
    saved = make_review(_CHART, "b" * 40, "approved", "Checked both regions", entries)
    assert saved.annotations == (
        PatternAnnotation("batching", "positive", (50, 30, 220, 140), "partial"),
        PatternAnnotation("batching", "hard_negative", (10, 10, 40, 40)),
    )
    reopened = open_annotations(_CHART, saved)
    updated = make_review(_CHART, "b" * 40, "approved", "Removed wrong box", reopened[1:])
    assert updated.annotations == saved.annotations[1:]


def test_pending_suggestions_are_not_targets_and_negative_requires_explicit_approval():
    entries = open_annotations(_CHART, None)
    with pytest.raises(ValueError, match="offen"):
        make_review(_CHART, "b" * 40, "approved", "Checked", entries)
    negative = make_review(_CHART, "b" * 40, "approved", "False suggestion", ())
    excluded = make_review(_CHART, "b" * 40, "excluded", "Unreadable", entries)
    assert negative.decision == "approved" and negative.annotations == ()
    assert excluded.decision == "excluded" and excluded.annotations == ()
