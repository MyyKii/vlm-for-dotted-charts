import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest

from dotted_charts import evaluation
from dotted_charts.data.dataset import (
    Chart,
    ChartGroup,
    Dataset,
    GenerationProvenance,
    HFRevision,
)
from dotted_charts.data.samples import DataReference, Sample, derive_samples
from dotted_charts.models.predictions import (
    ChartPrediction,
    Prediction,
    RunMetadata,
    write_predictions,
)
from dotted_charts.review.store import PatternAnnotation, Review

BOX = (3, 0, 13, 10)


def _sample(chart_id, *annotations, split="validation"):
    return Sample(chart_id, Path("missing.png"), 100, 100, split, "source", annotations)


def _positive(box=BOX, kind="cluster", visibility="visible"):
    return PatternAnnotation(kind, "positive", box, visibility)


def _prediction(box=BOX, kind="cluster"):
    return Prediction(kind, box)


def _evaluate(*pairs):
    samples, predictions = zip(*pairs, strict=True) if pairs else ((), ())
    return evaluation.evaluate(samples, predictions, split="validation")


def _single(predictions, annotations):
    return _evaluate((_sample("a", *annotations), ChartPrediction("a", tuple(predictions))))


@pytest.mark.parametrize(
    ("box", "iou", "thresholds"),
    [
        ((3, 0, 13, 10), 1.0, (0.50, 0.75)),
        ((3, 0, 13, 5), 0.50, (0.50,)),
        ((3, 0, 13, 7.5), 0.75, (0.50, 0.75)),
        ((4, 0, 14, 10), 9 / 11, (0.50, 0.75)),
        ((8, 0, 18, 10), 1 / 3, ()),
        ((13, 0, 23, 10), 0, ()),
        ((20, 0, 30, 10), 0, ()),
    ],
)
def test_iou_thresholds_and_chart_presence(box, iou, thresholds):
    result = _single([_prediction(box)], [_positive(visibility="partial")])
    assert result.chart_level.per_class["cluster"].counts == {"tp": 1, "fp": 0, "fn": 0, "tn": 0}
    for threshold in (0.50, 0.75):
        detail = result.charts[0].instance_level[threshold]["cluster"]
        counts = result.instance_level[threshold].per_class["cluster"].counts
        if threshold in thresholds:
            assert [
                (match.prediction_index, match.annotation_index) for match in detail.matches
            ] == [(0, 0)]
            assert detail.matches[0].iou == pytest.approx(iou)
            assert counts == {"tp": 1, "fp": 0, "fn": 0}
        else:
            assert detail.matches == ()
            assert detail.unmatched_predictions == (0,)
            assert detail.unmatched_annotations == (0,)
            assert counts == {"tp": 0, "fp": 1, "fn": 1}


@pytest.mark.parametrize("reverse_predictions", [False, True])
@pytest.mark.parametrize("reverse_annotations", [False, True])
def test_matching_maximizes_valid_hits_before_sum(reverse_predictions, reverse_annotations):
    # The diagonal has IoUs 1 and 1/4. The off-diagonal has 7/13 twice.
    # Greedy and raw-sum assignment would retain only one hit at 0.50.
    predictions = [_prediction(), _prediction((0, 0, 10, 10))]
    annotations = [_positive(), _positive((6, 0, 16, 10))]
    if reverse_predictions:
        predictions.reverse()
    if reverse_annotations:
        annotations.reverse()
    result = _single(predictions, annotations)
    primary = result.charts[0].instance_level[0.50]["cluster"]
    assert len(primary.matches) == 2
    assert [match.iou for match in primary.matches] == pytest.approx([7 / 13, 7 / 13])
    assert primary.unmatched_predictions == primary.unmatched_annotations == ()
    strict = result.charts[0].instance_level[0.75]["cluster"]
    assert len(strict.matches) == 1
    assert strict.matches[0].iou == 1


def test_matching_prefers_higher_total_iou_at_equal_cardinality():
    shifted = (4, 0, 14, 10)
    result = _single([_prediction(shifted), _prediction()], [_positive(), _positive(shifted)])
    detail = result.charts[0].instance_level[0.75]["cluster"]
    assert {
        (match.prediction_index, match.annotation_index, match.iou) for match in detail.matches
    } == {
        (0, 1, 1.0),
        (1, 0, 1.0),
    }


def test_tied_predictions_preserve_scores_and_hard_negatives_across_orders():
    left = (0, 0, 10, 10)
    right = (6, 0, 16, 10)
    predictions = (Prediction("cluster", left, 0.1), Prediction("cluster", right, 0.9))
    annotations = (_positive(), PatternAnnotation("cluster", "hard_negative", left))
    original = _single(predictions, annotations)
    reordered = _single(predictions[::-1], annotations[::-1])
    assert original.chart_level == reordered.chart_level
    assert original.instance_level == reordered.instance_level
    assert original.hard_negatives == reordered.hard_negatives
    assert original.hard_negatives["cluster"] == evaluation.Rate(0, 1, 0)
    for result, index in ((original, 0), (reordered, 1)):
        match = result.charts[0].instance_level[0.50]["cluster"].matches[0]
        assert (match.prediction_index, match.annotation_index, match.iou) == (index, index, 7 / 13)


def test_tied_ground_truth_preserves_matched_geometry_across_orders():
    left = (0, 0, 10, 10)
    right = (6, 0, 16, 10)
    annotations = (_positive(left), _positive(right))
    for ordered in (annotations, annotations[::-1]):
        result = _single([_prediction()], ordered)
        match = result.charts[0].instance_level[0.50]["cluster"].matches[0]
        assert ordered[match.annotation_index].bbox == left


def test_duplicates_are_false_positives_and_classes_do_not_cross_match():
    result = _single([_prediction(), _prediction(), _prediction(kind="outlier")], [_positive()])
    cluster = result.charts[0].instance_level[0.50]["cluster"]
    assert len(cluster.matches) == len(cluster.unmatched_predictions) == 1
    assert {cluster.matches[0].prediction_index, *cluster.unmatched_predictions} == {0, 1}
    assert result.charts[0].instance_level[0.50]["outlier"].unmatched_predictions == (2,)
    assert result.instance_level[0.50].per_class["outlier"].counts == {"tp": 0, "fp": 1, "fn": 0}
    wrong_class = _single([_prediction(kind="outlier")], [_positive()])
    assert wrong_class.instance_level[0.50].micro.counts == {"tp": 0, "fp": 1, "fn": 1}


def test_macro_and_micro_use_different_denominators():
    kind = "workload_change"
    result = _single(
        [
            _prediction(kind=kind),
            _prediction((26, 0, 36, 10), "outlier"),
            _prediction(kind="batching"),
        ],
        [_positive(kind=kind), _positive((40, 0, 50, 10), kind), _positive(kind="outlier")],
    )
    instance = result.instance_level[0.50]
    assert instance.micro.counts == {"tp": 1, "fp": 2, "fn": 2}
    assert (instance.micro.precision, instance.micro.recall, instance.micro.f1) == (1 / 3,) * 3
    assert instance.macro == evaluation.Metrics(1 / 3, 1 / 4, 2 / 9)
    assert instance.classes_with_ground_truth == ("outlier", kind)
    assert instance.macro_class_counts == {"precision": 3, "recall": 2, "f1": 3}
    assert result.chart_level.micro.counts == {"tp": 2, "fp": 1, "fn": 0, "tn": 2}
    assert result.chart_level.macro == evaluation.Metrics(2 / 3, 1, 2 / 3)


@pytest.mark.parametrize(
    ("predictions", "annotations", "metrics", "macro_count"),
    [
        ([], [_positive()], (None, 0, 0), (0, 1, 1)),
        ([_prediction()], [], (0, None, 0), (1, 0, 1)),
        ([], [], (None, None, None), (0, 0, 0)),
        ([_prediction()], [_positive()], (1, 1, 1), (1, 1, 1)),
    ],
)
def test_metric_specific_undefined_values(predictions, annotations, metrics, macro_count):
    result = _single(predictions, annotations)
    for level in (result.chart_level, *result.instance_level.values()):
        score = level.per_class["cluster"]
        assert (score.precision, score.recall, score.f1) == metrics
        assert level.macro == evaluation.Metrics(*metrics)
        assert level.macro_class_counts == dict(zip(("precision", "recall", "f1"), macro_count))


def test_statuses_and_negatives_keep_every_chart_in_the_denominator():
    kind = "workload_change"
    hard_negative = PatternAnnotation(kind, "hard_negative", BOX)
    result = _evaluate(
        (_sample("empty"), ChartPrediction("empty")),
        (
            _sample("failed-positive", _positive(kind=kind)),
            ChartPrediction("failed-positive", errors=("bad",)),
        ),
        (_sample("failed-negative"), ChartPrediction("failed-negative", errors=("bad",))),
        (
            _sample("partial", _positive(kind=kind)),
            ChartPrediction("partial", (_prediction(kind=kind),), errors=("bad",)),
        ),
        (
            _sample("mixed", _positive(kind="outlier")),
            ChartPrediction("mixed", (_prediction(kind=kind),)),
        ),
        (
            _sample("hard-only", hard_negative),
            ChartPrediction("hard-only", (_prediction(kind=kind), _prediction(kind=kind))),
        ),
    )
    assert result.prediction_status == {
        "valid": evaluation.Rate(3, 6, 0.5),
        "partial": evaluation.Rate(1, 6, 1 / 6),
        "invalid": evaluation.Rate(2, 6, 1 / 3),
    }
    assert result.chart_level.per_class[kind].counts == {"tp": 1, "fp": 2, "fn": 1, "tn": 2}
    assert result.class_false_positive_rate[kind] == evaluation.Rate(2, 4, 0.5)
    assert result.negative_charts == evaluation.Rate(1, 3, 1 / 3)
    assert result.negative_chart_false_positives_per_class[kind] == 2
    assert result.hard_negatives[kind] == evaluation.Rate(1, 1, 1)
    assert result.charts[2].chart_level[kind] == "tn"
    for threshold in (0.50, 0.75):
        assert result.instance_level[threshold].per_class[kind].counts == {
            "tp": 1,
            "fp": 3,
            "fn": 1,
        }
        assert result.charts[3].instance_level[threshold][kind].matches[0].iou == 1


def test_hard_negatives_use_only_unmatched_predictions_of_the_same_class():
    far = (30, 0, 40, 10)
    predictions = [
        _prediction(),  # TP even though it overlaps a hard negative of the same class
        _prediction(far),
        _prediction(far),
        _prediction(far, "batching"),
    ]
    base = _single(predictions, [_positive()])
    result = _single(
        predictions,
        [
            PatternAnnotation("cluster", "hard_negative", BOX),
            _positive(),
            PatternAnnotation("cluster", "hard_negative", (30, 0, 40, 5)),
            PatternAnnotation("outlier", "hard_negative", far),
        ],
    )
    assert result.chart_level == base.chart_level
    assert result.instance_level == base.instance_level
    assert result.charts[0].hard_negative_hits["cluster"] == (
        evaluation.HardNegativeHit(2, (1, 2)),
    )
    assert result.hard_negatives["cluster"] == evaluation.Rate(1, 2, 0.5)
    assert result.hard_negatives["outlier"] == evaluation.Rate(0, 1, 0)
    assert result.hard_negatives["batching"] == evaluation.Rate(0, 0, None)
    assert result.negative_charts == evaluation.Rate(0, 0, None)
    assert result.class_false_positive_rate["cluster"] == evaluation.Rate(0, 0, None)


def test_empty_split_has_zero_counts_and_undefined_rates():
    result = _evaluate()
    assert result.charts == ()
    assert result.chart_level.micro.counts == {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    assert result.instance_level[0.50].macro.f1 is None
    assert result.prediction_status["valid"] == evaluation.Rate(0, 0, None)
    assert result.negative_charts == evaluation.Rate(0, 0, None)


def test_baselines_use_chart_presence_for_each_class():
    kind = "workload_change"
    samples = (_sample("a", _positive(kind=kind), _positive(kind=kind)), _sample("b"))
    baselines = evaluation.evaluate_baselines(samples, split="validation")
    positive = baselines["always_positive"]
    negative = baselines["always_negative"]
    assert positive.per_class[kind].counts == {"tp": 1, "fp": 1, "fn": 0, "tn": 0}
    assert negative.per_class[kind].counts == {"tp": 0, "fp": 0, "fn": 1, "tn": 1}
    assert positive.micro.counts == {"tp": 1, "fp": 9, "fn": 0, "tn": 0}
    assert negative.micro.counts == {"tp": 0, "fp": 0, "fn": 1, "tn": 9}
    assert positive.macro.f1 == 2 / 15
    assert negative.macro.f1 == 0
    assert negative.macro_class_counts == {"precision": 0, "recall": 1, "f1": 1}


@pytest.mark.parametrize(
    ("records", "reason"),
    [
        ((), "missing"),
        ((ChartPrediction("a"), ChartPrediction("other")), "unknown"),
        ((ChartPrediction("a"), ChartPrediction("a")), "duplicate"),
        ((ChartPrediction("a", (_prediction((95, 0, 110, 10)),)),), "outside"),
    ],
)
def test_direct_evaluation_rejects_inconsistent_prediction_records(records, reason):
    with pytest.raises(ValueError, match=reason):
        evaluation.evaluate((_sample("a"),), records, split="validation")


def test_direct_evaluation_rejects_mixed_splits_and_duplicate_sample_ids():
    with pytest.raises(ValueError, match="split"):
        evaluation.evaluate(
            (_sample("a", split="test"),), (ChartPrediction("a"),), split="validation"
        )
    with pytest.raises(ValueError, match="Duplicate expected sample"):
        evaluation.evaluate(
            (_sample("a"), _sample("a")), (ChartPrediction("a"),), split="validation"
        )


def test_baselines_reject_duplicate_sample_ids():
    with pytest.raises(ValueError, match="Duplicate expected sample"):
        evaluation.evaluate_baselines((_sample("a"), _sample("a", _positive())), split="validation")


@pytest.fixture
def saved_run(tmp_path):
    revision = "a" * 40
    basis = "b" * 40
    annotations = {"pos": (_positive(),), "neg": (), "excluded": (), "test": ()}
    groups = []
    reviews = {}
    splits = {"validation-source": "validation", "test-source": "test"}
    for chart_id, targets in annotations.items():
        source = "test-source" if chart_id == "test" else "validation-source"
        source_hash = ("c" if chart_id == "test" else "d") * 64
        provenance = GenerationProvenance(
            source_ref=source,
            source_sha256=source_hash,
            source_columns=None,
            source_timezone=None,
            load_config_ref=None,
            git_commit="e" * 40,
            software={},
            seed=1,
            case_ordinals=(0,),
            recipe=(),
            window=None,
            render={},
        )
        chart = Chart(
            chart_id, "control", f"images/{chart_id}.png", 100, 100, "f" * 64, (), "9" * 64
        )
        groups.append(ChartGroup(None, source, provenance, (chart,)))
        reviews[chart_id] = Review(
            chart_id,
            chart.sha256,
            "excluded" if chart_id == "excluded" else "approved",
            targets,
            "Reviewer",
            "2026-01-01T10:00:00+00:00",
        )
    source = HFRevision("team/charts", revision)
    reference = DataReference(source, basis)
    dataset = Dataset(tuple(groups), splits, source)
    run = RunMetadata(
        "run-1",
        "model",
        "model-revision",
        "c" * 40,
        {"seed": 1},
        "validation",
        "protocol",
        {"validation": reference, "test": reference},
    )
    data = replace(derive_samples(dataset, reviews, split=run.split), reference=reference)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps(asdict(run)), encoding="utf-8")
    predictions = (
        ChartPrediction("neg", errors=("could not parse",)),
        ChartPrediction("pos", (_prediction(), _prediction())),
    )
    samples = data.samples
    write_predictions(run_dir / "predictions.jsonl", predictions, expected_samples=samples)
    return data, run, run_dir, samples, predictions


def test_saved_run_uses_the_same_evaluation_and_writes_repeatable_artifacts(saved_run):
    data, run, run_dir, samples, predictions = saved_run
    assert all(sample.image_path is None for sample in samples)
    inputs = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    direct = evaluation.evaluate(samples, predictions, split=run.split)
    assert evaluation.evaluate_run(data, run_dir, protocol_ref="protocol") == direct
    aggregate = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert aggregate["run_id"] == run.run_id
    assert aggregate["split"] == run.split
    assert aggregate["instance_level"]["0.5"]["macro"]["f1"] == 2 / 3
    assert aggregate["prediction_status"]["invalid"]["numerator"] == 1
    assert aggregate["hard_negatives"]["cluster"]["rate"] is None
    assert (
        aggregate.get("matches_sha256")
        == sha256((run_dir / "matches.jsonl").read_bytes()).hexdigest()
    )
    details = [
        json.loads(line)
        for line in (run_dir / "matches.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["chart_id"] for row in details] == ["pos", "neg"]
    cluster = details[0]["instance_level"]["0.5"]["cluster"]
    assert cluster["matches"][0]["annotation_index"] == 0
    assert cluster["matches"][0]["iou"] == 1
    assert {cluster["matches"][0]["prediction_index"], *cluster["unmatched_predictions"]} == {0, 1}
    assert details[1]["prediction_status"] == "invalid"
    first = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    assert all(first[name] == value for name, value in inputs.items())
    assert b"NaN" not in first["metrics.json"] and b"Infinity" not in first["metrics.json"]
    assert b"NaN" not in first["matches.jsonl"] and b"Infinity" not in first["matches.jsonl"]
    evaluation.evaluate_run(data, run_dir, protocol_ref="protocol")
    assert {path.name: path.read_bytes() for path in run_dir.iterdir()} == first


def test_saved_run_copies_the_protocol_reference(saved_run):
    data, run, run_dir, _, _ = saved_run
    evaluation.evaluate_run(data, run_dir, protocol_ref="protocol")
    aggregate = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert aggregate.get("protocol_ref") == run.protocol_ref


def test_saved_run_exposes_mismatched_artifacts_if_second_replace_fails(saved_run, monkeypatch):
    data, _, run_dir, samples, predictions = saved_run
    metrics_path, matches_path = run_dir / "metrics.json", run_dir / "matches.jsonl"
    evaluation.evaluate_run(data, run_dir, protocol_ref="protocol")
    original_metrics = metrics_path.read_bytes()
    original_matches = matches_path.read_bytes()
    write_predictions(
        run_dir / "predictions.jsonl",
        (predictions[0], ChartPrediction("pos")),
        expected_samples=samples,
    )

    original_replace = Path.replace

    def fail_metrics_replace(source, target):
        if target == metrics_path:
            raise OSError("second replace failed")
        return original_replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_metrics_replace)
        with pytest.raises(OSError, match="second replace failed"):
            evaluation.evaluate_run(data, run_dir, protocol_ref="protocol")
    interrupted_matches = matches_path.read_bytes()
    assert metrics_path.read_bytes() == original_metrics
    assert interrupted_matches != original_matches
    committed_digest = json.loads(original_metrics).get("matches_sha256")
    assert committed_digest == sha256(original_matches).hexdigest()
    assert committed_digest != sha256(interrupted_matches).hexdigest()

    evaluation.evaluate_run(data, run_dir, protocol_ref="protocol")
    assert (
        json.loads(metrics_path.read_bytes())["matches_sha256"]
        == sha256(interrupted_matches).hexdigest()
    )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        (("data_refs", "validation", "hf", "commit"), "f" * 40, "HF and Git"),
        (("data_refs", "validation", "hf", "repo_id"), "another/charts", "HF and Git"),
        (("data_refs", "validation", "review_commit"), "f" * 40, "HF and Git"),
        (("data_refs",), {}, "HF and Git"),
        (("split",), "test", "Run split"),
        (("protocol_ref",), "another-protocol", "protocol reference"),
    ],
)
def test_saved_run_rejects_mismatched_metadata(saved_run, field, value, reason):
    data, run, run_dir, _, _ = saved_run
    payload = asdict(run)
    record = payload
    for key in field[:-1]:
        record = record[key]
    record[field[-1]] = value
    (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        evaluation.evaluate_run(data, run_dir, protocol_ref=run.protocol_ref)
    assert not (run_dir / "metrics.json").exists()
    assert not (run_dir / "matches.jsonl").exists()


def test_saved_run_verifies_sample_coverage_and_dimensions(saved_run):
    data, run, run_dir, _, _ = saved_run
    path = run_dir / "predictions.jsonl"
    original = path.read_text().splitlines()
    path.write_text(original[0] + "\n")
    with pytest.raises(ValueError, match="missing: pos"):
        evaluation.evaluate_run(data, run_dir, protocol_ref=run.protocol_ref)
    wrong = json.loads(original[1])
    wrong["predictions"][0]["bbox"][2] = 101
    path.write_text(original[0] + "\n" + json.dumps(wrong) + "\n")
    with pytest.raises(ValueError, match="outside the original"):
        evaluation.evaluate_run(data, run_dir, protocol_ref=run.protocol_ref)


def test_saved_run_supports_local_runs(saved_run, tmp_path):
    data, run, run_dir, _, _ = saved_run
    local = replace(data, dataset=replace(data.dataset, source=tmp_path), reference=None)
    (run_dir / "run.json").write_text(
        json.dumps(asdict(replace(run, data_refs={}))), encoding="utf-8"
    )
    assert len(evaluation.evaluate_run(local, run_dir, protocol_ref=run.protocol_ref).charts) == 2
