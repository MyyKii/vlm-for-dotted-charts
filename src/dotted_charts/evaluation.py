"""Model-independent scoring of reviewed chart samples in original pixel coordinates."""

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, get_args

import numpy as np
from scipy.optimize import linear_sum_assignment

from dotted_charts.data.dataset import HFRevision, Split
from dotted_charts.data.patterns import PATTERN_KINDS, PatternKind
from dotted_charts.data.samples import ReviewedSplit, Sample, index_samples
from dotted_charts.models.image_space import XYXY
from dotted_charts.models.predictions import (
    ChartPrediction,
    PredictionStatus,
    RunMetadata,
    read_predictions,
    read_run_metadata,
    validate_sample_predictions,
)

PRIMARY_IOU = 0.50
IOU_THRESHOLDS = (PRIMARY_IOU, 0.75)
_INSTANCE_OUTCOMES = ("tp", "fp", "fn")
_CHART_OUTCOMES = (*_INSTANCE_OUTCOMES, "tn")
ChartOutcome = Literal["tp", "fp", "fn", "tn"]


@dataclass(frozen=True)
class Metrics:
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class Score(Metrics):
    counts: dict[str, int]


@dataclass(frozen=True)
class ScoreSummary:
    per_class: dict[PatternKind, Score]
    macro: Metrics
    micro: Score
    classes_with_ground_truth: tuple[PatternKind, ...]
    macro_class_counts: dict[str, int]


@dataclass(frozen=True)
class Match:
    prediction_index: int
    annotation_index: int
    iou: float


@dataclass(frozen=True)
class InstanceMatches:
    matches: tuple[Match, ...]
    unmatched_predictions: tuple[int, ...]
    unmatched_annotations: tuple[int, ...]


@dataclass(frozen=True)
class HardNegativeHit:
    annotation_index: int
    prediction_indices: tuple[int, ...]


@dataclass(frozen=True)
class ChartEvaluation:
    chart_id: str
    prediction_status: PredictionStatus
    chart_level: dict[PatternKind, ChartOutcome]
    instance_level: dict[float, dict[PatternKind, InstanceMatches]]
    hard_negative_hits: dict[PatternKind, tuple[HardNegativeHit, ...]]


@dataclass(frozen=True)
class Rate:
    numerator: int
    denominator: int
    rate: float | None


@dataclass(frozen=True)
class EvaluationResult:
    split: Split
    chart_level: ScoreSummary
    instance_level: dict[float, ScoreSummary]
    prediction_status: dict[PredictionStatus, Rate]
    hard_negatives: dict[PatternKind, Rate]
    class_false_positive_rate: dict[PatternKind, Rate]
    negative_charts: Rate
    negative_chart_false_positives_per_class: dict[PatternKind, int]
    charts: tuple[ChartEvaluation, ...]


def _ratio(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _rate(numerator: int, denominator: int) -> Rate:
    return Rate(numerator, denominator, _ratio(numerator, denominator))


def _score(counts: dict[str, int]) -> Score:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return Score(
        _ratio(tp, tp + fp),
        _ratio(tp, tp + fn),
        _ratio(2 * tp, 2 * tp + fp + fn),
        counts,
    )


def _summary(counts: dict[PatternKind, Counter[str]], outcomes: tuple[str, ...]) -> ScoreSummary:
    per_class = {
        kind: _score({outcome: counts[kind][outcome] for outcome in outcomes})
        for kind in PATTERN_KINDS
    }
    micro = _score(
        {
            outcome: sum(score.counts[outcome] for score in per_class.values())
            for outcome in outcomes
        }
    )
    macro = {}
    macro_class_counts = {}
    for metric in ("precision", "recall", "f1"):
        values = [
            value for score in per_class.values() if (value := getattr(score, metric)) is not None
        ]
        macro[metric] = _ratio(sum(values), len(values))
        macro_class_counts[metric] = len(values)
    covered = tuple(kind for kind in PATTERN_KINDS if counts[kind]["tp"] + counts[kind]["fn"])
    return ScoreSummary(per_class, Metrics(**macro), micro, covered, macro_class_counts)


def _chart_outcome(actual: bool, predicted: bool) -> ChartOutcome:
    if actual:
        return "tp" if predicted else "fn"
    return "fp" if predicted else "tn"


def _chart_summary(charts: Iterable[dict[PatternKind, ChartOutcome]]) -> ScoreSummary:
    counts = {kind: Counter() for kind in PATTERN_KINDS}
    for chart in charts:
        for kind, outcome in chart.items():
            counts[kind][outcome] += 1
    return _summary(counts, _CHART_OUTCOMES)


def _iou_matrix(predictions: Sequence[XYXY], annotations: Sequence[XYXY]) -> np.ndarray:
    if not predictions or not annotations:
        return np.empty((len(predictions), len(annotations)))
    pred = np.asarray(predictions, dtype=float)
    truth = np.asarray(annotations, dtype=float)
    top_left = np.maximum(pred[:, None, :2], truth[None, :, :2])
    bottom_right = np.minimum(pred[:, None, 2:], truth[None, :, 2:])
    intersection = np.prod(np.maximum(bottom_right - top_left, 0), axis=2)
    pred_area = np.prod(pred[:, 2:] - pred[:, :2], axis=1)
    truth_area = np.prod(truth[:, 2:] - truth[:, :2], axis=1)
    return intersection / (pred_area[:, None] + truth_area[None, :] - intersection)


def _match(
    iou: np.ndarray,
    prediction_indices: tuple[int, ...],
    annotation_indices: tuple[int, ...],
    threshold: float,
) -> InstanceMatches:
    valid = iou >= threshold
    # A single extra hit outweighs the entire possible difference in summed IoU.
    bonus = min(iou.shape) + 1
    rows, columns = linear_sum_assignment(np.where(valid, bonus + iou, 0), maximize=True)
    matches = tuple(
        Match(prediction_indices[row], annotation_indices[column], float(iou[row, column]))
        for row, column in zip(rows, columns, strict=True)
        if valid[row, column]
    )
    matched_predictions = {match.prediction_index for match in matches}
    matched_annotations = {match.annotation_index for match in matches}
    return InstanceMatches(
        matches,
        tuple(index for index in prediction_indices if index not in matched_predictions),
        tuple(index for index in annotation_indices if index not in matched_annotations),
    )


def _evaluate_chart(sample: Sample, record: ChartPrediction) -> ChartEvaluation:
    chart_level = {}
    instance_level = {threshold: {} for threshold in IOU_THRESHOLDS}
    hard_negative_hits = {}
    # An invalid ChartPrediction already has an empty prediction list.
    for kind in PATTERN_KINDS:
        predictions = {
            index: prediction.bbox
            for index, prediction in enumerate(record.predictions)
            if prediction.pattern_type == kind
        }
        positives = {
            index: annotation.bbox
            for index, annotation in enumerate(sample.annotations)
            if annotation.kind == kind and annotation.type == "positive"
        }
        chart_level[kind] = _chart_outcome(bool(positives), bool(predictions))
        # Order equal-cost assignments by XYXY geometry while retaining record indices.
        prediction_indices = tuple(sorted(predictions, key=predictions.__getitem__))
        annotation_indices = tuple(sorted(positives, key=positives.__getitem__))
        iou = _iou_matrix(
            tuple(predictions[index] for index in prediction_indices),
            tuple(positives[index] for index in annotation_indices),
        )
        for threshold in IOU_THRESHOLDS:
            instance_level[threshold][kind] = _match(
                iou, prediction_indices, annotation_indices, threshold
            )
        regions = {
            index: annotation.bbox
            for index, annotation in enumerate(sample.annotations)
            if annotation.kind == kind and annotation.type == "hard_negative"
        }
        unmatched = instance_level[PRIMARY_IOU][kind].unmatched_predictions
        overlaps = _iou_matrix(
            tuple(predictions[index] for index in unmatched), tuple(regions.values())
        )
        hits = []
        for column, annotation_index in enumerate(regions):
            rows = np.flatnonzero(overlaps[:, column] >= PRIMARY_IOU)
            if rows.size:
                hits.append(
                    HardNegativeHit(annotation_index, tuple(unmatched[row] for row in rows))
                )
        hard_negative_hits[kind] = tuple(hits)
    return ChartEvaluation(
        sample.chart_id, record.status, chart_level, instance_level, hard_negative_hits
    )


def _instance_summary(charts: Sequence[ChartEvaluation], threshold: float) -> ScoreSummary:
    counts = {kind: Counter() for kind in PATTERN_KINDS}
    for chart in charts:
        for kind, detail in chart.instance_level[threshold].items():
            counts[kind]["tp"] += len(detail.matches)
            counts[kind]["fp"] += len(detail.unmatched_predictions)
            counts[kind]["fn"] += len(detail.unmatched_annotations)
    return _summary(counts, _INSTANCE_OUTCOMES)


def _check_split(samples: Sequence[Sample], split: Split) -> None:
    if split not in get_args(Split):
        raise ValueError(f"Unknown evaluation split: {split!r}")
    if any(sample.split != split for sample in samples):
        raise ValueError(f"Expected only samples from split {split!r}")


def _evaluate(
    samples: Sequence[Sample], predictions: Sequence[ChartPrediction], split: Split
) -> EvaluationResult:
    by_id = {record.chart_id: record for record in predictions}
    charts = tuple(_evaluate_chart(sample, by_id[sample.chart_id]) for sample in samples)
    chart_level = _chart_summary(chart.chart_level for chart in charts)
    status_counts = Counter(chart.prediction_status for chart in charts)
    region_counts = Counter(
        annotation.kind
        for sample in samples
        for annotation in sample.annotations
        if annotation.type == "hard_negative"
    )
    negative_charts = [
        chart
        for chart in charts
        if all(outcome in ("tn", "fp") for outcome in chart.chart_level.values())
    ]
    return EvaluationResult(
        split=split,
        chart_level=chart_level,
        instance_level={
            threshold: _instance_summary(charts, threshold) for threshold in IOU_THRESHOLDS
        },
        prediction_status={
            status: _rate(status_counts[status], len(charts))
            for status in get_args(PredictionStatus)
        },
        hard_negatives={
            kind: _rate(
                sum(len(chart.hard_negative_hits[kind]) for chart in charts), region_counts[kind]
            )
            for kind in PATTERN_KINDS
        },
        class_false_positive_rate={
            kind: _rate(score.counts["fp"], score.counts["fp"] + score.counts["tn"])
            for kind, score in chart_level.per_class.items()
        },
        negative_charts=_rate(
            sum("fp" in chart.chart_level.values() for chart in negative_charts),
            len(negative_charts),
        ),
        negative_chart_false_positives_per_class={
            kind: sum(
                len(chart.instance_level[PRIMARY_IOU][kind].unmatched_predictions)
                for chart in negative_charts
            )
            for kind in PATTERN_KINDS
        },
        charts=charts,
    )


def evaluate(
    samples: Sequence[Sample], predictions: Sequence[ChartPrediction], *, split: Split
) -> EvaluationResult:
    """Score approved samples in original pixel coordinates."""
    _check_split(samples, split)
    validate_sample_predictions(predictions, samples)
    return _evaluate(samples, predictions, split)


def evaluate_baselines(samples: Sequence[Sample], *, split: Split) -> dict[str, ScoreSummary]:
    """Evaluate the two constant chart-level classifiers on the approved samples."""
    _check_split(samples, split)
    present = [
        {annotation.kind for annotation in sample.positive_annotations}
        for sample in index_samples(samples).values()
    ]
    return {
        name: _chart_summary(
            {kind: _chart_outcome(kind in classes, predicted) for kind in PATTERN_KINDS}
            for classes in present
        )
        for name, predicted in (("always_positive", True), ("always_negative", False))
    }


def evaluate_run(data: ReviewedSplit, run_dir: Path, *, protocol_ref: str) -> EvaluationResult:
    """Evaluate stored predictions against the exact data and protocol of the run."""
    run = read_run_metadata(run_dir / "run.json")
    if run.split != data.split:
        raise ValueError(f"Run split {run.split!r} does not match {data.split!r}")
    if run.data_refs.get(run.split) != data.reference:
        raise ValueError("Run HF and Git review references do not match the reviewed split")
    if isinstance(data.dataset.source, HFRevision) and (
        data.reference is None or data.reference.hf != data.dataset.source
    ):
        raise ValueError("Hugging Face evaluation requires matching HF and Git review references")
    if run.protocol_ref != protocol_ref:
        raise ValueError("Run protocol reference does not match the expected protocol")
    samples = data.samples
    expected_ids = run.effective_config.get("samples", {}).get(run.split)
    if expected_ids is not None and sorted(expected_ids) != sorted(
        sample.chart_id for sample in samples
    ):
        raise ValueError("Run sample IDs do not match the reviewed split")
    predictions = read_predictions(run_dir / "predictions.jsonl", expected_samples=samples)
    result = _evaluate(samples, predictions, run.split)
    write_evaluation(run_dir, run, result)
    return result


def write_evaluation(run_dir: Path, run: RunMetadata, result: EvaluationResult) -> None:
    """Publish an already computed result using the shared evaluation artifact format."""
    metrics = {
        "run_id": run.run_id,
        "protocol_ref": run.protocol_ref,
        **{
            field.name: getattr(result, field.name)
            for field in fields(result)
            if field.name != "charts"
        },
    }
    with TemporaryDirectory(dir=run_dir) as scratch:
        metrics_path = Path(scratch) / "metrics.json"
        matches_path = Path(scratch) / "matches.jsonl"
        with matches_path.open("w", encoding="utf-8") as stream:
            for chart in result.charts:
                stream.write(json.dumps(asdict(chart), ensure_ascii=False, allow_nan=False) + "\n")
        with matches_path.open("rb") as stream:
            metrics["matches_sha256"] = file_digest(stream, "sha256").hexdigest()
        metrics_path.write_text(
            json.dumps(metrics, default=asdict, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        matches_path.replace(run_dir / matches_path.name)
        metrics_path.replace(run_dir / metrics_path.name)
