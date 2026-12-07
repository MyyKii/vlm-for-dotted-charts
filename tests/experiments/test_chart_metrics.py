import pytest

from evaluation.metrics import evaluate, match_boxes
from training.dataset import load_dataset


def test_iou_threshold_includes_exact_half():
    truth = [(0, 0, 10, 10)]
    assert match_boxes(truth, [(0, 0, 5, 10)]) == [(0, 0, 0.5)]
    assert match_boxes(truth, [(0, 0, 4.99, 10)]) == []
    assert match_boxes(truth, []) == []


def test_matching_maximizes_cardinality_first_and_iou_second():
    truth = [(0, 0, 10, 10), (5, 0, 15, 10)]
    predicted = [(2, 0, 12, 10), (0, 0, 6, 10)]
    assert [(i, j) for i, j, _ in match_boxes(truth, predicted)] == [(0, 1), (1, 0)]
    truth = [(0, 0, 10, 10), (3, 0, 13, 10)]
    assert match_boxes(truth, truth[::-1]) == [(0, 1, 1), (1, 0, 1)]


def test_same_predictions_are_scored_at_half_and_three_quarters(
    chart, dataset_file, visible_instances, tmp_path
):
    instances = [instance | {"bbox_xyxy": [10, 10, 50, 50]} for instance in visible_instances]
    samples = load_dataset(dataset_file([chart(1, instances=instances)]), root=tmp_path).select(
        "train"
    )
    predictions = [
        {"label": "temporal_gap", "bbox_xyxy": [10, 10, 34, 50]},
        {"label": "batching", "bbox_xyxy": [10, 10, 40, 50]},
    ]
    report = evaluate(
        samples, [{"sample_id": "chart_1", "status": "ok", "predictions": predictions}]
    )
    assert report["iou_threshold"] == 0.5 and report["strict_iou_threshold"] == 0.75
    assert report["instance_level"]["temporal_gap"]["f1"] == 1
    assert report["instance_level_iou_75"]["temporal_gap"]["f1"] == 0
    assert report["instance_level_iou_75"]["batching"]["f1"] == 1
    assert not report["samples"][0]["has_errors"]


def test_full_metrics_for_duplicates_negatives_and_errors(
    chart, dataset_file, visible_instances, tmp_path
):
    path = dataset_file(
        [
            chart(1, instances=visible_instances),
            chart(2),
            chart(3, instances=visible_instances[:1]),
            chart(4),
        ]
    )
    samples = load_dataset(path, root=tmp_path).select("train")
    gap, batch = [{"label": i["label"], "bbox_xyxy": i["bbox_xyxy"]} for i in visible_instances]
    result = evaluate(
        samples,
        [
            {"sample_id": "chart_1", "status": "ok", "predictions": [gap, gap, batch]},
            {"sample_id": "chart_2", "status": "ok", "predictions": [batch]},
            {
                "sample_id": "chart_3",
                "status": "invalid",
                "predictions": [gap],
                "error": "malformed JSON",
            },
            {"sample_id": "chart_4", "status": "ok", "predictions": []},
        ],
    )
    assert result["chart_level"]["temporal_gap"]["f1"] == pytest.approx(2 / 3)
    assert result["instance_level"]["temporal_gap"]["f1"] == 0.5
    assert result["confirmed_negative_charts"] == 2
    assert result["negative_charts_with_fp"] == 1
    assert result["negative_false_positives"] == {"temporal_gap": 0, "batching": 1}
    assert result["invalid_outputs"] == [{"sample_id": "chart_3", "error": "malformed JSON"}]


def test_malformed_valid_response_and_run_id_coverage(
    chart, dataset_file, visible_instances, tmp_path
):
    samples = load_dataset(
        dataset_file([chart(1, instances=visible_instances)]), root=tmp_path
    ).select("train")
    invalid = {
        "sample_id": "chart_1",
        "status": "ok",
        "predictions": [{"label": "batching", "bbox_xyxy": [0, 0, 1, 100000]}],
    }
    result = evaluate(samples, [invalid])
    assert len(result["invalid_outputs"]) == 1
    assert result["instance_level"]["batching"]["fn"] == 1
    with pytest.raises(ValueError, match="Missing predictions"):
        evaluate(samples, [])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(samples, [invalid, invalid])


def test_hard_negative_false_alarms_use_unmatched_predictions_of_the_same_class(
    chart, dataset_file, visible_instances, tmp_path
):
    gap, batch = visible_instances
    lookalike = batch | {"instance_id": "lookalike", "visibility": "hard_negative"}
    half = lookalike | {"instance_id": "half", "bbox_xyxy": [72, 12, 76, 48]}
    samples = load_dataset(
        dataset_file(
            [
                chart(1, instances=[gap, lookalike, half]),
                chart(2, instances=[batch, lookalike]),
                chart(3, instances=[lookalike]),
            ],
            {"demo": "validation"},
        ),
        root=tmp_path,
    ).select("validation")
    gap_detection, batch_detection = [
        {"label": item["label"], "bbox_xyxy": item["bbox_xyxy"]} for item in (gap, batch)
    ]
    report = evaluate(
        samples,
        [
            {"sample_id": "chart_2", "status": "ok", "predictions": [batch_detection]},
            {
                "sample_id": "chart_1",
                "status": "ok",
                "predictions": [
                    gap_detection,
                    batch_detection,
                    batch_detection,
                    batch_detection | {"bbox_xyxy": [40, 12, 48, 48]},
                    batch_detection | {"label": "temporal_gap"},
                ],
            },
            {"sample_id": "chart_3", "status": "invalid", "error": "bad reply"},
        ],
    )
    assert report["hard_negative_by_class"]["batching"] == {
        "regions": 4,
        "regions_with_fp": 2,
        "false_positives": 2,
        "false_alarm_rate": 0.5,
    }
    assert report["hard_negative_by_class"]["temporal_gap"]["false_alarm_rate"] is None
    mixed, matched, invalid = report["samples"]
    assert mixed["hard_negative_false_positives"] == [
        {"prediction_index": 1, "instance_ids": ["lookalike", "half"]},
        {"prediction_index": 2, "instance_ids": ["lookalike", "half"]},
    ]
    assert (
        matched["hard_negative_false_positives"] == invalid["hard_negative_false_positives"] == []
    )
    assert report["instance_level"]["batching"]["tp"] == 1
    assert report["instance_level"]["batching"]["fp"] == 3
