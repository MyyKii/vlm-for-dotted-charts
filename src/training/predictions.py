"""Canonical detections in original PNG pixel coordinates."""

from dataclasses import dataclass

from training.dataset import LABELS, Box, Size, checked_box


@dataclass(frozen=True)
class Detection:
    label: str
    bbox_xyxy: Box
    confidence: float | None = None
    explanation: str | None = None


def parse_detections(value: object, size: Size) -> tuple[Detection, ...]:
    """Validate complete image-space predictions before matching."""
    if not isinstance(value, list):
        raise ValueError("predictions must be a list")
    detections = []
    for row in value:
        if not isinstance(row, dict) or row.get("label") not in LABELS:
            raise ValueError("Each prediction requires a supported label")
        confidence = row.get("confidence")
        if confidence is not None and (
            type(confidence) not in (int, float) or not 0 <= confidence <= 1
        ):
            raise ValueError("confidence must be between 0 and 1")
        explanation = row.get("explanation")
        if explanation is not None and not isinstance(explanation, str):
            raise ValueError("explanation must be text")
        detections.append(
            Detection(
                row["label"], checked_box(row.get("bbox_xyxy"), size), confidence, explanation
            )
        )
    return tuple(detections)
