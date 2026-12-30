"""Translate between the browser's chart draft and the dataset review contract."""

from datetime import UTC, datetime

from dotted_charts.data.dataset import Chart
from dotted_charts.review.store import PatternAnnotation, Review


def open_annotations(chart: Chart, saved: Review | None) -> list[dict]:
    if saved is not None:
        return [
            {
                "kind": item.kind,
                "bbox": item.bbox,
                "classification": item.visibility if item.type == "positive" else "hard_negative",
            }
            for item in saved.annotations
        ]
    return [
        {"kind": item.kind, "bbox": item.bbox, "classification": "visible"}
        for item in chart.proposals
        if item.bbox is not None
    ]


def make_review(chart: Chart, reviewer: str, draft: object, saved: Review | None = None) -> Review:
    if not isinstance(draft, dict) or draft.get("id") != chart.id:
        raise ValueError(f"Der Entwurf passt nicht zu Chart {chart.id}.")
    decision = draft.get("decision")
    if decision not in ("approved", "excluded"):
        raise ValueError("Für jeden Chart ist eine abschließende Entscheidung erforderlich.")
    entries = draft.get("annotations")
    if not isinstance(entries, list):
        raise ValueError("Ungültige Pattern-Liste.")

    annotations = []
    if decision == "approved":
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Ungültiges Pattern.")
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
                raise ValueError("Eine Klasse und vier ganzzahlige XYXY-Koordinaten sind nötig.")
            if classification == "hard_negative":
                annotations.append(PatternAnnotation(kind, "hard_negative", tuple(box)))
            elif classification in ("visible", "partial"):
                annotations.append(PatternAnnotation(kind, "positive", tuple(box), classification))
            else:
                raise ValueError("Ungültige Pattern-Einstufung.")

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
