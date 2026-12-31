"""Model-independent predictions, output validity, and JSONL persistence."""

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, get_args

from dotted_charts.data.dataset import HFRevision, Split, _check_hash
from dotted_charts.data.patterns import PATTERN_KINDS, PatternKind
from dotted_charts.data.samples import DataReference, Sample, index_samples
from dotted_charts.models.image_space import XYXY

PredictionStatus = Literal["valid", "partial", "invalid"]


def _is_finite_number(value: object) -> bool:
    return type(value) is int or (type(value) is float and isfinite(value))


@dataclass(frozen=True)
class Prediction:
    pattern_type: PatternKind
    bbox: XYXY
    confidence: float | None = None
    explanation: str | None = None

    def __post_init__(self) -> None:
        if self.pattern_type not in PATTERN_KINDS:
            raise ValueError(f"Unknown pattern class: {self.pattern_type!r}")
        if not isinstance(self.bbox, tuple) or len(self.bbox) != 4:
            raise ValueError("Expected four XYXY coordinates")
        if not all(map(_is_finite_number, self.bbox)):
            raise ValueError("XYXY coordinates must be finite numbers")
        x1, y1, x2, y2 = self.bbox
        if x1 >= x2 or y1 >= y2:
            raise ValueError("XYXY box must have positive area and ordered corners")
        if self.confidence is not None and not _is_finite_number(self.confidence):
            raise ValueError("Expected finite confidence")
        if self.explanation is not None and not isinstance(self.explanation, str):
            raise ValueError("Expected explanation text")


@dataclass(frozen=True)
class ChartPrediction:
    chart_id: str
    predictions: tuple[Prediction, ...] = ()
    raw_output: str | None = None
    errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.chart_id, str) or not self.chart_id:
            raise ValueError("Expected a chart ID")
        if self.raw_output is not None and not isinstance(self.raw_output, str):
            raise ValueError("Expected raw output text")
        if not isinstance(self.errors, tuple) or any(
            not isinstance(error, str) or not error.strip() for error in self.errors
        ):
            raise ValueError("Expected nonempty text for each error")
        if not isinstance(self.predictions, tuple) or any(
            not isinstance(prediction, Prediction) or min(prediction.bbox[:2]) < 0
            for prediction in self.predictions
        ):
            raise ValueError(
                f"Expected predictions bounded to the original image for {self.chart_id!r}"
            )

    @property
    def status(self) -> PredictionStatus:
        if self.errors:
            return "partial" if self.predictions else "invalid"
        return "valid"


@dataclass(frozen=True)
class RunMetadata:
    """Provenance stored once beside the predictions."""

    run_id: str
    model_id: str
    model_revision: str
    code_commit: str
    effective_config: dict[str, object]
    split: Split
    protocol_ref: str
    data_refs: dict[Split, DataReference]

    def __post_init__(self) -> None:
        for field in ("run_id", "model_id", "model_revision", "protocol_ref"):
            reference = getattr(self, field)
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"Expected a nonblank {field}")
        _check_hash(self.code_commit, 40, "code commit")
        if not isinstance(self.effective_config, dict):
            raise ValueError("Expected an effective run configuration")
        if self.split not in get_args(Split):
            raise ValueError(f"Unknown split: {self.split!r}")
        if not isinstance(self.data_refs, dict) or any(
            split not in get_args(Split) or not isinstance(reference, DataReference)
            for split, reference in self.data_refs.items()
        ):
            raise ValueError("Expected HF and Git data references keyed by split")
        if self.data_refs and self.split not in self.data_refs:
            raise ValueError(f"Missing data reference for run split {self.split!r}")


def _parse_prediction(record: object) -> Prediction:
    if not isinstance(record, Mapping):
        raise ValueError("Expected a prediction record")
    box = record.get("bbox")
    if not isinstance(box, (list, tuple)):
        raise ValueError("Expected four XYXY coordinates")
    return Prediction(**{**record, "bbox": tuple(box)})


def validate_predictions(
    chart_id: str,
    candidates: Iterable[object],
    *,
    width: int,
    height: int,
    raw_output: str | None = None,
    errors: Iterable[str] = (),
) -> ChartPrediction:
    """Validate normalized records in original pixels and report rejected instances."""
    predictions = []
    rejected = list(errors)
    for index, record in enumerate(candidates, start=1):
        try:
            prediction = _parse_prediction(record)
            x1, y1, x2, y2 = prediction.bbox
            clipped = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            left, top, right, bottom = clipped
            if left >= right or top >= bottom:
                raise ValueError("Box is outside the original image")
            predictions.append(
                replace(prediction, bbox=clipped) if clipped != prediction.bbox else prediction
            )
        except (TypeError, ValueError) as error:
            rejected.append(f"Instance {index}: {error}. Input: {record!r}")
    return ChartPrediction(chart_id, tuple(predictions), raw_output, tuple(rejected))


def validate_completeness(
    entries: Iterable[ChartPrediction], expected_chart_ids: Iterable[str]
) -> None:
    counts = Counter(entry.chart_id for entry in entries)
    expected = set(expected_chart_ids)
    problems = {
        "missing": expected - counts.keys(),
        "duplicate": {chart_id for chart_id, count in counts.items() if count > 1},
        "unknown": counts.keys() - expected,
    }
    if mismatches := [f"{kind}: {', '.join(sorted(ids))}" for kind, ids in problems.items() if ids]:
        raise ValueError("Prediction chart IDs do not match the dataset. " + "; ".join(mismatches))


def validate_sample_predictions(
    entries: Sequence[ChartPrediction], expected_samples: Iterable[Sample]
) -> None:
    """Check record coverage and original image bounds without opening images."""
    samples = index_samples(expected_samples)
    validate_completeness(entries, samples)
    for entry in entries:
        sample = samples[entry.chart_id]
        for prediction in entry.predictions:
            _, _, right, bottom = prediction.bbox
            if right > sample.width or bottom > sample.height:
                raise ValueError(
                    f"Chart {entry.chart_id!r}: box {prediction.bbox} is outside the original "
                    f"{sample.width} × {sample.height} image"
                )


def _unique_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_run_metadata(path: Path) -> RunMetadata:
    """Read the run provenance alongside the stored model predictions."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys)
        if not isinstance(record, dict):
            raise ValueError("Expected a run metadata object")
        refs = record.get("data_refs")
        if not isinstance(refs, dict):
            raise ValueError("Expected a mapping of data references")
        for split, entry in refs.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("hf"), dict):
                raise ValueError(f"Expected an HF and Git data reference for {split!r}")
            refs[split] = DataReference(**{**entry, "hf": HFRevision(**entry["hf"])})
        return RunMetadata(**record)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error


def write_run_metadata(path: Path, run: RunMetadata) -> None:
    """Publish run metadata in the format consumed by the shared evaluator."""
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        staged.write_text(
            json.dumps(asdict(run), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staged.replace(path)


def write_predictions(
    path: Path, entries: Iterable[ChartPrediction], *, expected_samples: Iterable[Sample]
) -> None:
    entries = tuple(entries)
    validate_sample_predictions(entries, expected_samples)
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        with staged.open("w", encoding="utf-8") as stream:
            for entry in entries:
                row = {**asdict(entry), "status": entry.status}
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        staged.replace(path)


def read_predictions(
    path: Path, *, expected_samples: Iterable[Sample]
) -> tuple[ChartPrediction, ...]:
    entries = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            chart_id = None
            try:
                row = json.loads(line, object_pairs_hook=_unique_json_keys)
                if not isinstance(row, dict):
                    raise ValueError("Expected a chart prediction record")
                chart_id = row.get("chart_id")
                status = row.pop("status")
                predictions, errors = row.pop("predictions"), row.pop("errors")
                if not isinstance(predictions, list) or not isinstance(errors, list):
                    raise ValueError("Expected lists of predictions and errors")
                entry = ChartPrediction(
                    **row,
                    predictions=tuple(_parse_prediction(item) for item in predictions),
                    errors=tuple(errors),
                )
                if status != entry.status:
                    raise ValueError(f"Inconsistent status {status!r}, expected {entry.status!r}")
            except (KeyError, TypeError, ValueError) as error:
                context = f" (chart {chart_id!r})" if isinstance(chart_id, str) else ""
                raise ValueError(f"{path.name} line {number}{context}: {error}") from error
            entries.append(entry)
    validate_sample_predictions(entries, expected_samples)
    return tuple(entries)
