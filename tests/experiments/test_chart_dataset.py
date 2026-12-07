import hashlib
import json

import pytest
from PIL import Image

from rendering.overlays import draw_boxes
from rendering.review import carry_forward_reviews, draft_dataset, review_overview, save_review
from training.dataset import TARGET_POLICY_VERSION, load_dataset, split_targets
from training.runs import RunConfig, evaluate_run


def test_expand_cohort_carries_only_bound_reviews(chart, dataset_file, visible_instances, tmp_path):
    rows = [
        chart(1, instances=[visible_instances[0] | {"evidence": "legacy"}]),
        chart(2, instances=[visible_instances[1] | {"visibility": "ambiguous"}]),
        chart(3, instances=[visible_instances[1] | {"visibility": "not_visible"}]),
        chart(4),
        chart(5, group="validation-source"),
        chart(6, group="test-source", status="pending"),
        chart(7),
    ]
    previous_groups = {
        "demo": "train",
        "validation-source": "train",
        "test-source": "test",
        "old-source": "train",
    }
    previous = dataset_file(
        [
            *rows[:3],
            rows[3] | {"image_sha256": "0" * 64},
            *rows[4:6],
            rows[6] | {"split_group_id": "old-source"},
        ],
        previous_groups,
    )
    previous_bytes = previous.read_bytes()
    draft = json.loads(previous_bytes) | {
        "dataset_version": "test-v2",
        "target_train_charts": 5000,
        "split_groups": previous_groups | {"validation-source": "validation"},
        "samples": [
            (row | {"review_status": "pending", "instances": [], "proposals": []})
            for row in [*rows, chart(8)]
        ],
    }
    output = tmp_path / "test-v2" / "dataset.json"
    progress = carry_forward_reviews(output, draft, previous, root=tmp_path)
    assert previous.read_bytes() == previous_bytes
    assert [row["review_status"] for row in progress["samples"]] == ["verified"] * 3 + [
        "pending"
    ] * 5
    assert progress["samples"][0]["instances"] == [visible_instances[0]]
    assert progress["samples"][2]["instances"][0]["visibility"] == "rejected"
    assert progress["samples"][2]["instances"][0]["bbox_xyxy"] is None
    assert not any("proposals" in row for row in progress["samples"])
    assert all(row["review_status"] == "pending" for row in draft["samples"])
    assert split_targets(5000) == {"train": 5000, "validation": 625, "test": 625}
    assert [line.split() for line in review_overview(progress).splitlines()[1:]] == [
        ["train", "5000", "6", "3", "2"],
        ["validation", "625", "1", "0", "0"],
        ["test", "625", "1", "0", "0"],
    ]
    extended = load_dataset(output, root=tmp_path)
    assert len(extended.select("train")) == 2
    assert len(extended.select("train", allow_unresolved=True)) == 3
    assert extended.target_train_charts == 5000

    save_review(output, draft, "chart_8", [], whole_chart_reviewed=True, root=tmp_path)
    after_edit = output.read_bytes()
    carry_forward_reviews(output, draft, previous, root=tmp_path)
    assert output.read_bytes() == after_edit

    changed_policy = draft | {"dataset_version": "test-v3", "annotation_policy_version": "v2"}
    progress = carry_forward_reviews(
        tmp_path / "test-v3" / "dataset.json", changed_policy, previous, root=tmp_path
    )
    assert all(row["review_status"] == "pending" for row in progress["samples"])

    unmoved = tmp_path / "same-version" / "dataset.json"
    with pytest.raises(ValueError, match="requires a new dataset_version"):
        carry_forward_reviews(
            unmoved, draft | {"dataset_version": "test-v1"}, previous, root=tmp_path
        )
    assert not unmoved.exists()


def test_eligibility_and_overlay(chart, dataset_file, visible_instances, tmp_path):
    gap, batch = visible_instances
    partial = gap | {"visibility": "partial"}
    unboxed = batch | {"visibility": "partial", "bbox_xyxy": None}
    ambiguous = batch | {"visibility": "ambiguous"}
    invisible = batch | {"visibility": "not_visible", "bbox_xyxy": None}
    path = dataset_file(
        [
            chart(1, instances=visible_instances),
            chart(2),
            chart(3, status="pending"),
            chart(4, instances=[partial, invisible]),
            chart(5, instances=[gap, ambiguous]),
            chart(6, instances=[partial, unboxed]),
            chart(7, instances=[invisible]),
        ]
    )
    dataset = load_dataset(path, root=tmp_path)
    positive, negative, localized, rejected = dataset.select("train")
    assert len(positive.targets) == 2
    assert negative.targets == rejected.targets == ()
    assert rejected.instances[0].visibility == "rejected"
    assert localized.targets == localized.instances[:1]
    assert localized.targets[0].visibility == "partial"
    assert localized.unresolved_instances == ()
    mixed, missing_box = dataset.select("train", ["chart_5", "chart_6"], allow_unresolved=True)
    assert mixed.targets == mixed.instances[:1]
    assert mixed.unresolved_instances == mixed.instances[1:]
    assert missing_box.targets == localized.targets
    assert missing_box.unresolved_instances[0].bbox_xyxy is None
    assert [sample.sample_id for sample in dataset.select("train", allow_unresolved=True)] == [
        "chart_1",
        "chart_2",
        "chart_4",
        "chart_5",
        "chart_6",
        "chart_7",
    ]
    assert dataset.select("train", [negative.sample_id, positive.sample_id]) == (negative, positive)
    with pytest.raises(ValueError, match="ineligible"):
        dataset.select("train", ["chart_3"], allow_unresolved=True)
    with pytest.raises(ValueError, match="ineligible"):
        dataset.select("train", ["chart_5"])
    with positive.load_image() as image:
        original = image.tobytes()
        overlay = draw_boxes(image, [(positive.targets[0].bbox_xyxy, "gap", "red")])
        assert overlay.size == positive.size and overlay.getpixel((22, 8)) == (255, 0, 0)
        assert image.tobytes() == original


@pytest.mark.parametrize(
    "bbox", [[0, 0, 130, 20], [1, 0, 1, 20], [-1, 2, 4, 5], [0, 0, True, 4], None]
)
def test_bad_box(chart, dataset_file, visible_instances, tmp_path, bbox):
    sample = chart(1, instances=[visible_instances[0] | {"bbox_xyxy": bbox}])
    with pytest.raises(ValueError, match="bbox_xyxy|requires a box"):
        load_dataset(dataset_file([sample]), root=tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("image_path", "../chart.png"),
        ("rendering_path", "missing.json"),
        ("chart_id", "bad_chart"),
        ("sample_id", "../bad"),
        ("width_px", 100),
        ("split_group_id", "unknown"),
        ("image_sha256", None),
    ],
)
def test_bad_references(chart, dataset_file, tmp_path, field, value):
    with pytest.raises(ValueError):
        load_dataset(dataset_file([chart(1) | {field: value}]), root=tmp_path)


def test_hash_and_id_validation(chart, dataset_file, tmp_path):
    sample = chart(1)
    with pytest.raises(ValueError, match="Duplicate.*ID|Duplicate sample"):
        load_dataset(dataset_file([sample, sample]), root=tmp_path)
    with (tmp_path / sample["image_path"]).open("ab") as stream:
        stream.write(b"different bytes")
    with pytest.raises(ValueError, match="PNG hash"):
        load_dataset(dataset_file([sample]), root=tmp_path)


def test_v1_requires_redrafting_and_review(chart, dataset_file, tmp_path):
    path = dataset_file([chart(1)])
    manifest = json.loads(path.read_text())
    manifest["schema_version"] = 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=r"schema v1.*draft_dataset\(\).*review"):
        load_dataset(path, root=tmp_path)


def _update_rendering_hash(sample, root):
    path = root / sample["rendering_path"]
    metadata = json.loads(path.read_text())
    digest = hashlib.sha256((root / sample["image_path"]).read_bytes()).hexdigest()
    path.write_text(json.dumps(metadata | {"image_sha256": digest}))
    return digest


def test_replacing_chart_requires_new_review_and_predictions(chart, dataset_file, tmp_path):
    sample = chart(1)
    path = dataset_file([sample])
    old = load_dataset(path, root=tmp_path)
    artifact = tmp_path / "predictions.json"
    record = {
        "schema_version": 1,
        "dataset_version": old.dataset_version,
        "annotation_policy_version": old.annotation_policy_version,
        "target_policy_version": TARGET_POLICY_VERSION,
        "dataset_sha256": old.manifest_sha256,
        "split": "train",
        "sample_ids": [sample["sample_id"]],
        "config": {
            "model": "qwen",
            "model_options": {},
            "checkpoint": None,
            "device": "cpu",
            "seed": 1,
        },
        "effective_model": {},
        "samples": [{"sample_id": sample["sample_id"], "status": "ok", "predictions": []}],
    }
    artifact.write_text(json.dumps(record))
    image_path = tmp_path / sample["image_path"]
    with Image.new("RGB", (sample["width_px"], sample["height_px"]), "black") as replacement:
        replacement.save(image_path)
    _update_rendering_hash(sample, tmp_path)
    with pytest.raises(ValueError, match="dataset image_sha256"):
        load_dataset(path, root=tmp_path)

    draft = draft_dataset(
        [image_path.parent],
        {"demo": "train"},
        root=tmp_path,
        dataset_version=old.dataset_version,
        annotation_policy_version=old.annotation_policy_version,
    )
    draft["samples"][0]["review_status"] = "verified"
    path.write_text(json.dumps(draft))
    config = RunConfig(str(path), root=str(tmp_path))
    output = tmp_path / "scored"
    with pytest.raises(ValueError, match="dataset_sha256"):
        evaluate_run(config, artifact, output)
    draft["dataset_version"] = "test-v2"
    path.write_text(json.dumps(draft))
    with pytest.raises(ValueError, match="dataset_version"):
        evaluate_run(config, artifact, output)
    current = load_dataset(path, root=tmp_path)
    record.update(dataset_version=current.dataset_version, dataset_sha256=current.manifest_sha256)
    artifact.write_text(json.dumps(record))
    assert evaluate_run(config, artifact, output)["confirmed_negative_charts"] == 1


@pytest.mark.parametrize("groups", [{"demo": "train"}, {"demo": "train", "other": "test"}])
def test_truncated_png_rejected_even_with_matching_hashes(chart, dataset_file, tmp_path, groups):
    sample = chart(1)
    path = tmp_path / sample["image_path"]
    content = path.read_bytes()
    path.write_bytes(content[: len(content) // 2])
    sample["image_sha256"] = _update_rendering_hash(sample, tmp_path)
    with pytest.raises(OSError, match="truncated"):
        load_dataset(dataset_file([sample], groups), root=tmp_path)


def test_single_split_skips_rgb_conversion(chart, dataset_file, tmp_path, monkeypatch):
    path = dataset_file([chart(1, pixels=2), chart(2, pixels=2)])

    def unexpected_conversion(*args, **kwargs):
        pytest.fail("Single-split validation does not need decoded RGB bytes")

    monkeypatch.setattr(Image.Image, "convert", unexpected_conversion)
    assert len(load_dataset(path, root=tmp_path).samples) == 2


def test_duplicate_pixels_across_splits_even_if_reencoded(chart, dataset_file, tmp_path):
    first = chart(1, pixels=2)
    second = chart(2, pixels=2, group="other")
    assert (tmp_path / first["image_path"]).read_bytes() != (
        tmp_path / second["image_path"]
    ).read_bytes()
    with pytest.raises(ValueError, match="Duplicate chart image across splits"):
        load_dataset(
            dataset_file([first, second], {"demo": "train", "other": "test"}), root=tmp_path
        )


def test_shared_source_cannot_cross_groups_assigned_to_different_splits(
    chart, dataset_file, tmp_path
):
    samples = [chart(1), chart(2, group="other")]
    for row in samples:
        path = tmp_path / row["rendering_path"]
        metadata = json.loads(path.read_text())
        metadata["source_variant"] = {"source_sha256": "a" * 64}
        path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Shared source crosses splits"):
        load_dataset(dataset_file(samples, {"demo": "train", "other": "selection"}), root=tmp_path)


def test_draft_references_existing_files_and_remains_pending(chart, tmp_path):
    directory = (tmp_path / chart(1)["image_path"]).parent
    draft = draft_dataset(
        [directory],
        {"demo": "train"},
        root=tmp_path,
        dataset_version="demo-v1",
        annotation_policy_version="v1",
    )
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(draft))
    (sample,) = load_dataset(path, root=tmp_path).samples
    assert sample.image_path == directory / "chart.png"
    assert (
        sample.image_sha256
        == json.loads((directory / "rendering.json").read_text())["image_sha256"]
    )
    assert sample.review_status == "pending" and not sample.is_resolved


def test_source_group_can_use_the_renderer_label(chart, dataset_file, tmp_path):
    group = "Order approvals / EU"
    samples = [chart(1, group=group)]
    loaded = load_dataset(dataset_file(samples, {group: "train"}), root=tmp_path)
    assert loaded.select("train")[0].split_group_id == group
