import json
from dataclasses import asdict
from pathlib import Path

import pytest

from dotted_charts.data.dataset import HFRevision
from dotted_charts.data.samples import DataReference, Sample
from dotted_charts.models.predictions import (
    ChartPrediction,
    Prediction,
    RunMetadata,
    read_predictions,
    read_run_metadata,
    validate_completeness,
    validate_predictions,
    write_predictions,
)


def _samples(*ids: str) -> tuple[Sample, ...]:
    return tuple(
        Sample(chart_id, Path(f"{chart_id}.png"), 12, 8, "test", "source", ()) for chart_id in ids
    )


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"pattern_type": "unknown"}, "pattern class"),
        ({"bbox": (0, 0, 2)}, "four"),
        ({"bbox": (0, 0, "2", 3)}, "finite"),
        ({"bbox": (False, 0, 2, 3)}, "finite"),
        ({"bbox": (0, 0, float("nan"), 3)}, "finite"),
        ({"bbox": (0, 0, 2, float("inf"))}, "finite"),
        ({"bbox": (2, 0, 1, 3)}, "positive area"),
        ({"bbox": (0, 3, 2, 1)}, "positive area"),
        ({"bbox": (0, 0, 2, 0)}, "positive area"),
        ({"bbox": (-4, -3, -1, 4)}, "outside"),
        ({"bbox": (12, 0, 13, 3)}, "outside"),
        ({"confidence": float("-inf")}, "confidence"),
    ],
)
def test_invalid_instance_is_reported_without_discarding_its_valid_neighbor(fields, reason):
    valid = {"pattern_type": "outlier", "bbox": (0.25, 0, 2, 3)}
    rejected = {**valid, **fields}
    chart = validate_predictions("chart", [valid, rejected], width=12, height=8)
    assert chart.status == "partial"
    assert chart.predictions == (Prediction("outlier", (0.25, 0, 2, 3)),)
    assert len(chart.errors) == 1
    assert reason in chart.errors[0]
    assert repr(rejected) in chart.errors[0]


def test_clips_valid_geometry_without_rounding_or_changing_status():
    chart = validate_predictions(
        "chart",
        [
            {"pattern_type": "cluster", "bbox": [-1, 0.125, 3.75, 12]},
            {"pattern_type": "batching", "bbox": [7.75, -1, 15, 7.625], "confidence": 0.71},
        ],
        width=12,
        height=8,
    )
    assert chart.status == "valid"
    assert chart.errors == ()
    assert chart.predictions == (
        Prediction("cluster", (0, 0.125, 3.75, 8)),
        Prediction("batching", (7.75, 0, 12, 7.625), confidence=0.71),
    )


def test_empty_response_is_distinct_from_failed_inference_and_rejected_instances():
    empty = validate_predictions("empty", [], width=12, height=8)
    failed = validate_predictions(
        "failed", [], width=12, height=8, raw_output="Unparseable text", errors=["Parsing failed"]
    )
    rejected = validate_predictions("rejected", [None], width=12, height=8)
    assert empty.status == "valid"
    assert failed.status == rejected.status == "invalid"
    assert empty.predictions == failed.predictions == rejected.predictions == ()
    assert failed.raw_output == "Unparseable text"
    assert "Parsing failed" in failed.errors
    assert rejected.errors


def test_jsonl_round_trip_preserves_predictions_optional_fields_and_errors(tmp_path):
    path = tmp_path / "predictions.jsonl"
    chart = validate_predictions(
        "chart",
        [
            {"pattern_type": "batching", "bbox": (0.12345678901234568, 0, 2, 3)},
            {
                "pattern_type": "temporal_gap",
                "bbox": (3, 4, 5, 6),
                "confidence": 0.67,
                "explanation": "Leere Fläche.",
            },
            {"pattern_type": "outlier", "bbox": (0, 0, 2, float("nan"))},
        ],
        width=12,
        height=8,
        raw_output="Original response\nwith a nonfinite value",
    )
    entries = (chart, ChartPrediction("negative"), ChartPrediction("failed", errors=("timeout",)))
    samples = _samples("chart", "negative", "failed")
    write_predictions(path, entries, expected_samples=samples)

    def reject_constant(value):
        pytest.fail(f"Nonstandard JSON number: {value}")

    rows = [
        json.loads(line, parse_constant=reject_constant) for line in path.read_text().splitlines()
    ]
    assert [row["status"] for row in rows] == ["partial", "valid", "invalid"]
    assert read_predictions(path, expected_samples=samples) == entries


@pytest.mark.parametrize(
    ("ids", "reason"),
    [
        (["a"], "missing: b"),
        (["a", "b", "b"], "duplicate: b"),
        (["a", "b", "c"], "unknown: c"),
    ],
)
def test_checks_chart_ids_on_both_sides_of_persistence(tmp_path, ids, reason):
    entries = tuple(ChartPrediction(chart_id) for chart_id in ids)
    expected = ["a", "b"]
    path = tmp_path / "predictions.jsonl"
    with pytest.raises(ValueError, match=reason):
        validate_completeness(entries, expected)
    with pytest.raises(ValueError, match=reason):
        write_predictions(path, entries, expected_samples=_samples(*expected))
    assert not path.exists()
    path.write_text(
        "".join(
            json.dumps({"chart_id": chart_id, "status": "valid", "predictions": [], "errors": []})
            + "\n"
            for chart_id in ids
        )
    )
    with pytest.raises(ValueError, match=reason):
        read_predictions(path, expected_samples=_samples(*expected))


@pytest.mark.parametrize("box", [(0, 0, 12.25, 8), (0, 0, 12, 8.25)])
def test_persistence_rejects_boxes_outside_original_dimensions(tmp_path, box):
    path = tmp_path / "predictions.jsonl"
    samples = _samples("chart")
    entries = (ChartPrediction("chart", (Prediction("outlier", box),)),)
    with pytest.raises(ValueError, match=r"chart.*12.*8"):
        write_predictions(path, entries, expected_samples=samples)
    assert not path.exists()

    path.write_text(
        json.dumps(
            {
                "chart_id": "chart",
                "status": "valid",
                "predictions": [{"pattern_type": "outlier", "bbox": box}],
                "errors": [],
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match=r"chart.*12.*8"):
        read_predictions(path, expected_samples=samples)


def test_persistence_preserves_box_at_original_image_edges(tmp_path):
    path = tmp_path / "predictions.jsonl"
    samples = _samples("chart")
    entries = (ChartPrediction("chart", (Prediction("outlier", (0, 0, 12, 8)),)),)
    write_predictions(path, entries, expected_samples=samples)
    assert read_predictions(path, expected_samples=samples) == entries


def test_reader_rejects_inconsistent_status_or_nonfinite_stored_coordinates(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        '{"chart_id":"a","predictions":[],"status":"partial","errors":["invalid box"]}\n'
    )
    with pytest.raises(ValueError, match=r"line 1.*status"):
        read_predictions(path, expected_samples=_samples("a"))
    path.write_text(
        '{"chart_id":"a","status":"valid","errors":[],'
        '"predictions":[{"pattern_type":"outlier","bbox":[0,0,1e309,1]}]}\n'
    )
    with pytest.raises(ValueError, match=r"line 1.*chart 'a'.*finite"):
        read_predictions(path, expected_samples=_samples("a"))


@pytest.mark.parametrize(
    ("payload", "key"),
    [
        ('"status":"invalid","status":"valid","predictions":[]', "status"),
        (
            '"status":"valid","predictions":[{"pattern_type":"outlier",'
            '"bbox":[0,0,999,1],"bbox":[0,0,1,1]}]',
            "bbox",
        ),
    ],
)
def test_reader_rejects_duplicate_json_keys_with_line_number(tmp_path, payload, key):
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"chart_id":"a","errors":[],' + payload + "}\n")
    with pytest.raises(ValueError, match=rf"line 1.*duplicate.*{key}"):
        read_predictions(path, expected_samples=_samples("a"))


_RUN_FIELDS = {
    "run_id": "run",
    "model_id": "model",
    "model_revision": "model-revision",
    "code_commit": "c" * 40,
    "effective_config": {"seed": 7},
    "data_refs": {},
    "split": "train",
    "protocol_ref": "protocol",
}


def test_read_run_metadata_preserves_both_data_revisions(tmp_path):
    reference = DataReference(HFRevision("team/charts", "a" * 40), "b" * 40, historical=True)
    metadata = RunMetadata(
        **{
            **_RUN_FIELDS,
            "data_refs": {"train": reference, "validation": DataReference(reference.hf, "d" * 40)},
        }
    )
    path = tmp_path / "run.json"
    path.write_text(json.dumps(asdict(metadata)))
    assert read_run_metadata(path) == metadata
    with pytest.raises(ValueError, match="HF commit"):
        HFRevision("team/charts", "main")
    with pytest.raises(ValueError, match="Git review commit"):
        DataReference(reference.hf, "HEAD")


@pytest.mark.parametrize("field", ["run_id", "model_id", "model_revision", "protocol_ref"])
@pytest.mark.parametrize("value", ["", " \t"])
def test_run_metadata_requires_nonblank_references(field, value):
    with pytest.raises(ValueError, match=field):
        RunMetadata(**{**_RUN_FIELDS, field: value})


@pytest.mark.parametrize("split", ["", "dev"])
def test_run_metadata_rejects_unknown_splits(split):
    with pytest.raises(ValueError, match="split"):
        RunMetadata(**{**_RUN_FIELDS, "split": split})
