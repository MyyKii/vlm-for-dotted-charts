import pytest

from dotted_charts.data.dataset import Chart
from dotted_charts.rendering.annotations import AnnotationProposal
from dotted_charts.review.annotations import make_review, open_annotations
from dotted_charts.review.store import PatternAnnotation

_CHART = Chart(
    "chart",
    "control",
    "images/chart.png",
    300,
    180,
    "a" * 64,
    (
        AnnotationProposal("temporal_gap", "natural", (30, 20, 200, 150)),
        AnnotationProposal("outlier", "injected", None, ("out_of_view",)),
    ),
    "b" * 64,
)


def test_opening_an_unreviewed_chart_only_shows_proposals_with_boxes():
    assert open_annotations(_CHART, None) == [
        {
            "kind": "temporal_gap",
            "bbox": (30, 20, 200, 150),
            "classification": "visible",
            "proposal_index": 0,
            "origin": "natural",
        }
    ]


def test_a_chart_review_round_trips_the_three_classifications():
    entries = [
        {"kind": "temporal_gap", "bbox": [30, 20, 200, 150], "classification": "partial"},
        {"kind": "batching", "bbox": [10, 10, 40, 40], "classification": "hard_negative"},
        {"kind": "outlier", "bbox": [280, 150, 300, 180], "classification": "visible"},
    ]
    review = make_review(
        _CHART,
        "First Reviewer",
        {"id": _CHART.id, "decision": "approved", "annotations": entries},
    )
    assert review.annotations == (
        PatternAnnotation("temporal_gap", "positive", (30, 20, 200, 150), "partial"),
        PatternAnnotation("batching", "hard_negative", (10, 10, 40, 40)),
        PatternAnnotation("outlier", "positive", (280, 150, 300, 180), "visible"),
    )
    assert open_annotations(_CHART, review) == [
        {**entry, "bbox": tuple(entry["bbox"]), "proposal_index": None, "origin": "manual"}
        for entry in entries
    ]


@pytest.mark.parametrize("classification", ["not_visible", "uncertain", "rejected"])
def test_removed_classifications_are_rejected(classification):
    with pytest.raises(ValueError):
        make_review(
            _CHART,
            "First Reviewer",
            {
                "id": _CHART.id,
                "decision": "approved",
                "annotations": [
                    {"kind": "batching", "bbox": [10, 10, 40, 40], "classification": classification}
                ],
            },
        )
