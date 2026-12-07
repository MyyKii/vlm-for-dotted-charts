"""Chart presence and one-to-one localization metrics for one model run."""

from collections.abc import Sequence
from dataclasses import dataclass

from scipy.optimize import linear_sum_assignment

from training.dataset import LABELS, Box, Sample
from training.predictions import Detection, parse_detections

IOU_THRESHOLD = 0.5
STRICT_IOU_THRESHOLD = 0.75


def iou(first: Box, second: Box) -> float:
    """Intersection over union for two positive-area xyxy boxes."""
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    return intersection / ((bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - intersection)


def _overlaps(truth: Sequence[Box], predictions: Sequence[Box]) -> list[list[float]]:
    return [[iou(target, prediction) for prediction in predictions] for target in truth]


def _assign(overlaps: list[list[float]], threshold: float) -> list[tuple[int, int, float]]:
    if not overlaps or not overlaps[0]:
        return []
    # One extra valid match outweighs the greatest possible difference in total IoU.
    bonus = min(len(overlaps), len(overlaps[0])) + 1
    weights = [[bonus + value if value >= threshold else 0 for value in row] for row in overlaps]
    rows, columns = linear_sum_assignment(weights, maximize=True)
    return [
        (int(i), int(j), overlaps[i][j])
        for i, j in zip(rows, columns, strict=True)
        if weights[i][j]
    ]


def match_boxes(truth: Sequence[Box], predictions: Sequence[Box]) -> list[tuple[int, int, float]]:
    """Maximize valid match count at the primary threshold, then total IoU."""
    return _assign(_overlaps(truth, predictions), IOU_THRESHOLD)


@dataclass
class _Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def update(self, matches: int, targets: int, predictions: int) -> None:
        self.tp += matches
        self.fp += predictions - matches
        self.fn += targets - matches

    def metrics(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.tp / max(1, self.tp + self.fp),
            "recall": self.tp / max(1, self.tp + self.fn),
            "f1": 2 * self.tp / max(1, 2 * self.tp + self.fp + self.fn),
        }


def predictions_for_sample(row: dict, sample: Sample) -> tuple[tuple[Detection, ...], str | None]:
    """Return an empty prediction set and an error for an invalid model response."""
    if row.get("status") != "ok":
        error = row.get("error")
        return (), error if isinstance(
            error, str
        ) and error else f"Invalid prediction status {row.get('status')!r}"
    try:
        return parse_detections(row.get("predictions"), sample.size), None
    except ValueError as error:
        return (), str(error)


def evaluate(samples: Sequence[Sample], rows: Sequence[dict]) -> dict:
    """Score one complete prediction set against the same eligible sample IDs."""
    sample_ids = {sample.sample_id for sample in samples}
    if not samples or len(sample_ids) != len(samples) or any(not s.is_resolved for s in samples):
        raise ValueError("Evaluation requires unique eligible samples")
    by_id = {}
    for row in rows:
        sample_id = row.get("sample_id") if isinstance(row, dict) else None
        if not isinstance(sample_id, str) or sample_id not in sample_ids or sample_id in by_id:
            raise ValueError(f"Unknown or duplicate prediction sample_id {sample_id!r}")
        by_id[sample_id] = row
    if missing := sample_ids - by_id.keys():
        raise ValueError(f"Missing predictions for {sorted(missing)}")

    chart = {label: _Counts() for label in LABELS}
    instance = {label: _Counts() for label in LABELS}
    strict_instance = {label: _Counts() for label in LABELS}
    negative_fp = {label: 0 for label in LABELS}
    hard_negative_counts = {
        label: {"regions": 0, "regions_with_fp": 0, "false_positives": 0} for label in LABELS
    }
    negative_count = negative_charts_with_fp = 0
    invalid_outputs = []
    details = []
    for sample in samples:
        detections, error = predictions_for_sample(by_id[sample.sample_id], sample)
        if error is not None:
            invalid_outputs.append({"sample_id": sample.sample_id, "error": error})
        targets = sample.targets
        hard_negatives = sample.hard_negatives
        is_negative = not targets
        negative_count += is_negative
        negative_charts_with_fp += is_negative and bool(detections)
        matches = []
        hard_negative_hits = []
        for label in LABELS:
            truth = [item for item in targets if item.label == label]
            found = [(index, item) for index, item in enumerate(detections) if item.label == label]
            overlaps = _overlaps(
                [item.bbox_xyxy for item in truth], [item.bbox_xyxy for _, item in found]
            )
            paired = _assign(overlaps, IOU_THRESHOLD)
            chart[label].update(
                int(bool(truth) and bool(found)), int(bool(truth)), int(bool(found))
            )
            instance[label].update(len(paired), len(truth), len(found))
            strict_instance[label].update(
                len(_assign(overlaps, STRICT_IOU_THRESHOLD)), len(truth), len(found)
            )
            if is_negative:
                negative_fp[label] += len(found)
            regions = [item for item in hard_negatives if item.label == label]
            if regions:
                counts = hard_negative_counts[label]
                counts["regions"] += len(regions)
                matched = {j for _, j, _ in paired}
                hit_regions = set()
                for j, (prediction_index, detection) in enumerate(found):
                    if j in matched:
                        continue
                    region_ids = [
                        item.instance_id
                        for item in regions
                        if iou(item.bbox_xyxy, detection.bbox_xyxy) >= IOU_THRESHOLD
                    ]
                    if region_ids:
                        hit_regions.update(region_ids)
                        counts["false_positives"] += 1
                        hard_negative_hits.append(
                            {"prediction_index": prediction_index, "instance_ids": region_ids}
                        )
                counts["regions_with_fp"] += len(hit_regions)
            matches.extend(
                {
                    "instance_id": truth[i].instance_id,
                    "prediction_index": found[j][0],
                    "iou": overlap,
                }
                for i, j, overlap in paired
            )
        details.append(
            {
                "sample_id": sample.sample_id,
                "matches": matches,
                "hard_negative_false_positives": hard_negative_hits,
                "error": error,
                "has_errors": error is not None
                or len(matches) != len(targets)
                or len(matches) != len(detections),
            }
        )
    return {
        "iou_threshold": IOU_THRESHOLD,
        "strict_iou_threshold": STRICT_IOU_THRESHOLD,
        "charts": len(samples),
        "source_groups": len({s.split_group_id for s in samples}),
        "chart_level": {label: counts.metrics() for label, counts in chart.items()},
        "instance_level": {label: counts.metrics() for label, counts in instance.items()},
        "instance_level_iou_75": {
            label: counts.metrics() for label, counts in strict_instance.items()
        },
        "confirmed_negative_charts": negative_count,
        "negative_charts_with_fp": negative_charts_with_fp,
        "negative_false_positives": negative_fp,
        "hard_negative_by_class": {
            label: counts
            | {
                "false_alarm_rate": (
                    counts["regions_with_fp"] / counts["regions"] if counts["regions"] else None
                )
            }
            for label, counts in hard_negative_counts.items()
        },
        "invalid_outputs": invalid_outputs,
        "samples": details,
    }
