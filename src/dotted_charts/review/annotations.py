"""Translate between the browser's chart draft and the dataset review contract."""

from datetime import UTC, datetime

from dotted_charts.data.dataset import Chart
from dotted_charts.review.store import PatternAnnotation, Review, validate_proposal_index


def open_annotations(chart: Chart, saved: Review | None) -> list[dict]:
    if saved is not None:
        return [
            {
                "kind": item.kind,
                "bbox": item.bbox,
                "classification": item.visibility if item.type == "positive" else "hard_negative",
                "proposal_index": item.proposal_index,
                "origin": (
                    "manual"
                    if item.proposal_index is None
                    else chart.proposals[item.proposal_index].origin
                ),
            }
            for item in saved.annotations
        ]
    return [
        {
            "kind": item.kind,
            "bbox": item.bbox,
            "classification": "visible",
            "proposal_index": index,
            "origin": item.origin,
        }
        for index, item in enumerate(chart.proposals)
        if item.bbox is not None
    ]


def make_review(chart: Chart, reviewer: str, draft: object, saved: Review | None = None) -> Review:
    if not isinstance(draft, dict) or draft.get("id") != chart.id:
        raise ValueError(f"The draft does not match chart {chart.id}.")
    decision = draft.get("decision")
    if decision not in ("approved", "excluded"):
        raise ValueError("Each chart requires a final decision.")
    entries = draft.get("annotations")
    if not isinstance(entries, list):
        raise ValueError("Invalid pattern list.")

    annotations = []
    if decision == "approved":
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Invalid pattern.")
            kind, box, classification = (
                entry.get("kind"),
                entry.get("bbox"),
                entry.get("classification"),
            )
            if (
                not isinstance(kind, str)
                or not isinstance(box, list)
                or len(box) != 4
                or any(type(value) is not int for value in box)
            ):
                raise ValueError("A class and four integer XYXY coordinates are required.")
            index = entry.get("proposal_index")
            if index is not None:
                validate_proposal_index(chart, index)
            if classification == "hard_negative":
                annotations.append(
                    PatternAnnotation(kind, "hard_negative", tuple(box), proposal_index=index)
                )
            elif classification in ("visible", "partial"):
                annotations.append(
                    PatternAnnotation(kind, "positive", tuple(box), classification, index)
                )
            else:
                raise ValueError("Invalid pattern classification.")

    confirmed = tuple(annotations)
    if saved is not None and (saved.decision, saved.annotations) == (decision, confirmed):
        return saved
    return Review(
        chart.id,
        chart.sha256,
        decision,
        confirmed,
        reviewer,
        datetime.now(UTC).isoformat(),
    )
