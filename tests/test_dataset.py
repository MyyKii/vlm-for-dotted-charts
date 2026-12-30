import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from huggingface_hub import HfApi, RepoFile
from PIL import Image, PngImagePlugin

from dotted_charts.data.dataset import (
    Chart,
    ChartGroup,
    GenerationProvenance,
    Review,
    consolidate_reviews,
    download_dataset,
    finalize_dataset,
    load_dataset,
    load_review_pool,
    publish_candidate,
    publish_reviews,
    save_group_reviews,
    write_dataset,
)
from dotted_charts.data.samples import derive_samples, load_sample_image
from dotted_charts.models.image_space import ImageTransform
from dotted_charts.models.predictions import (
    ChartPrediction,
    read_predictions,
    validate_completeness,
    validate_predictions,
    write_predictions,
)

_BASE = "a" * 40
_RELEASE = "b" * 40
_TIME = "2026-01-01T10:00:00+00:00"


def test_pair_save_is_atomic_and_rejects_stale_edits(tmp_path, monkeypatch):
    dataset = load_dataset(_candidate(tmp_path), revision=_BASE)
    directory = tmp_path / "reviews"
    group = dataset.groups[0]
    pair = tuple(
        Review(
            chart.id,
            chart.sha256,
            _BASE,
            decision,
            (),
            "First Reviewer",
            "2026-01-01T10:00:00+00:00",
        )
        for chart, decision in zip(group.charts, ("approved", "excluded"), strict=True)
    )
    saved = save_group_reviews(dataset, directory, group, pair, previous={})
    path = directory / "reviews.jsonl"
    original = path.read_bytes()
    assert [row["chart_id"] for row in map(json.loads, original.splitlines())] == sorted(saved)
    assert load_review_pool(dataset, directory) == saved
    revised = (
        replace(pair[0], decision="excluded", reviewer="Second Reviewer"),
        pair[1],
    )
    with pytest.raises(ValueError):
        save_group_reviews(dataset, directory, group, revised, previous={})
    with monkeypatch.context() as change:
        change.setattr(Path, "replace", Mock(side_effect=OSError("test write failure")))
        with pytest.raises(OSError):
            save_group_reviews(dataset, directory, group, revised, previous=saved)
    assert path.read_bytes() == original
    updated = save_group_reviews(dataset, directory, group, revised, previous=saved)
    assert updated[pair[0].chart_id].reviewer == "Second Reviewer"
    assert updated[pair[1].chart_id] == saved[pair[1].chart_id]


def test_local_review_basis_is_content_bound_and_survives_review_files(tmp_path):
    root = _candidate(tmp_path)
    candidate = load_dataset(root)
    assert candidate.revision.startswith("local:")
    review_rows = _reviews(root)
    for rows in review_rows.values():
        for row in rows:
            row["reviewed_revision"] = candidate.revision
    _write_reviews(root / "reviews", review_rows)
    assert load_dataset(root, require_reviewed=True).review_base_revision == candidate.revision
    with pytest.raises(ValueError):
        load_dataset(root, revision=_RELEASE)
    (root / "splits.json").write_text('{"orders":"validation","billing":"test"}')
    with pytest.raises(ValueError):
        load_dataset(root, require_reviewed=True)


def test_finalize_local_dataset_requires_complete_bound_reviews(tmp_path):
    root = _candidate(tmp_path)
    candidate = load_dataset(root)
    work, release = tmp_path / "submissions", tmp_path / "release"
    rows_by_reviewer = _reviews(root)
    for rows in rows_by_reviewer.values():
        for row in rows:
            row["reviewed_revision"] = candidate.revision
    with pytest.raises(ValueError, match="missing reviews"):
        finalize_dataset(root, work, release)
    assert not release.exists()
    _write_reviews(work, rows_by_reviewer)
    (work / "reviews.lock").touch()
    finalize_dataset(root, work, release)
    reviewed = load_dataset(release, require_reviewed=True)
    assert reviewed.revision == reviewed.review_base_revision == candidate.revision
    assert len(reviewed.reviews) == 3
    assert not reviewed.reviews["p1-original"].annotations
    assert [a.type for a in reviewed.reviews["p1-modified"].annotations] == [
        "positive",
        "hard_negative",
    ]
    assert reviewed.reviews["c1"].decision == "excluded"
    assert not list((root / "reviews").iterdir())
    with pytest.raises(FileExistsError):
        finalize_dataset(root, work, release)


def test_finalize_uses_independent_approvals_and_retains_source_splits(tmp_path):
    root = _candidate(tmp_path)
    candidate = load_dataset(root, revision=_BASE)
    rows = _reviews(root)
    original = next(row for row in rows["r1"] if row["chart_id"] == "p1-original")
    original["decision"] = "excluded"
    work = tmp_path / "submissions"
    _write_reviews(work, rows)

    release = finalize_dataset(root, work, tmp_path / "release", base_revision=_BASE)
    assert tuple(chart.id for chart in release.approved_charts) == ("p1-modified",)
    assert release.groups == candidate.groups
    assert release.splits == candidate.splits


def _pause_review_before_replace(root, work, reviews, at_replace, release):
    original_replace = Path.replace

    def paused_replace(path, target):
        at_replace.set()
        if not release.wait(10):
            raise TimeoutError("Timed out waiting for the competing save")
        return original_replace(path, target)

    with patch.object(Path, "replace", paused_replace):
        dataset = load_dataset(root, revision=_BASE)
        save_group_reviews(dataset, work, dataset.groups[0], reviews, previous={})


def test_concurrent_local_saves_cannot_overwrite_first_writer(tmp_path):
    root = _candidate(tmp_path)
    dataset = load_dataset(root, revision=_BASE)
    work = tmp_path / "submissions"
    group = dataset.groups[0]
    first = tuple(
        Review(chart.id, chart.sha256, _BASE, "approved", (), "First Reviewer", _TIME)
        for chart in group.charts
    )
    second = tuple(replace(review, reviewer="Other Reviewer") for review in first)
    context = get_context("spawn")
    at_replace, release = context.Event(), context.Event()
    writer = context.Process(
        target=_pause_review_before_replace, args=(root, work, first, at_replace, release)
    )
    writer.start()
    try:
        assert at_replace.wait(10)
        with pytest.raises(ValueError, match="being saved"):
            save_group_reviews(dataset, work, group, second, previous={})
    finally:
        release.set()
        writer.join(10)
        if writer.is_alive():
            writer.terminate()
            writer.join()

    assert writer.exitcode == 0
    with pytest.raises(ValueError, match="changed"):
        save_group_reviews(dataset, work, group, second, previous={})
    assert load_review_pool(dataset, work) == {review.chart_id: review for review in first}


@pytest.mark.parametrize("problem", ["revision", "hash", "release", "dataset-root", "partial"])
def test_local_review_rejects_writes_outside_its_candidate_contract(tmp_path, problem):
    root = _candidate(tmp_path)
    dataset = load_dataset(root, revision=_BASE)
    work = tmp_path / "submissions"
    group = dataset.groups[0]
    reviews = tuple(
        Review(chart.id, chart.sha256, _BASE, "approved", (), "A Reviewer", _TIME)
        for chart in group.charts
    )
    match problem:
        case "revision":
            reviews = reviews[:1] + (replace(reviews[1], reviewed_revision=_RELEASE),)
        case "hash":
            reviews = reviews[:1] + (replace(reviews[1], image_sha256="1" * 64),)
        case "release":
            _write_reviews(root / "reviews", _reviews(root))
            dataset = load_dataset(root, revision=_RELEASE, require_reviewed=True)
        case "dataset-root":
            work = root / "reviews"
        case "partial":
            reviews = reviews[:1]
    with pytest.raises(ValueError):
        save_group_reviews(dataset, work, group, reviews, previous={})
    assert not work.exists() or not list(work.iterdir())


def test_identical_duplicate_reviews_are_rejected(tmp_path):
    root = _candidate(tmp_path)
    work = tmp_path / "submissions"
    records = _reviews(root)
    records["r2"].append(records["r1"][0])
    _write_reviews(work, records)

    with pytest.raises(ValueError, match=r"duplicate.*p1-original"):
        consolidate_reviews(load_dataset(root, revision=_BASE), work, expected_revision=_BASE)


def _png(color, *, description=None):
    output = BytesIO()
    metadata = None
    if description:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Description", description)
    Image.new("RGB", (12, 8), color).save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()


def _group(name, source_group, image_bytes, *, pair=False):
    provenance = GenerationProvenance(
        source_ref=f"source-{source_group}",
        source_sha256=sha256(source_group.encode()).hexdigest(),
        source_columns={"case_id": "case_id", "activity": "activity", "timestamp": "timestamp"},
        source_timezone=None,
        load_config_ref=None,
        git_commit="c" * 40,
        software={"python": "3.13"},
        seed=7,
        case_ordinals=(0,),
        recipe=(),
        window=None,
        render={
            "marker_diameter_pt": 3.0,
            "alpha": 0.8,
            "palette": None,
            "natural_gaps": False,
            "natural_gap_min": None,
        },
    )
    roles = ("original", "modified") if pair else ("control",)
    names = (f"{name}-original", f"{name}-modified") if pair else (name,)
    charts = tuple(
        Chart(chart_id, role, f"images/{chart_id}.png", 12, 8, sha256(png).hexdigest(), ())
        for chart_id, role, png in zip(names, roles, image_bytes, strict=True)
    )
    return ChartGroup(name if pair else None, source_group, provenance, charts), image_bytes


def _candidate(tmp_path):
    root = tmp_path / "dataset"
    write_dataset(
        root,
        [
            _group("p1", "orders", (_png("red"), _png("green")), pair=True),
            _group("c1", "billing", (_png("blue"),)),
        ],
        splits={"orders": "train", "billing": "test"},
    )
    return root


def _reviews(root):
    by_id = {}
    for group in load_dataset(root).groups:
        for chart in group.charts:
            by_id[chart.id] = dict(
                chart_id=chart.id,
                image_sha256=chart.sha256,
                reviewed_revision=_BASE,
                decision="approved",
                reviewer="A Reviewer",
                reviewed_at=_TIME,
                annotations=[],
            )
    by_id["p1-modified"]["annotations"] = [
        {"kind": "temporal_gap", "type": "positive", "visibility": "partial", "bbox": [0, 0, 5, 8]},
        {"kind": "batching", "type": "hard_negative", "bbox": [6, 1, 12, 8]},
    ]
    by_id["c1"]["decision"] = "excluded"
    return {"r1": [by_id["p1-original"], by_id["p1-modified"]], "r2": [by_id["c1"]]}


def _write_reviews(directory, by_reviewer):
    directory.mkdir(exist_ok=True)
    (directory / "reviews.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for rows in by_reviewer.values() for row in rows)
    )


def test_rgb_leakage_across_splits_detects_different_png_encodings(tmp_path):
    first, second = _png("blue"), _png("blue", description="Different PNG bytes")
    assert first != second
    root = tmp_path / "dataset"
    with pytest.raises(ValueError, match="identical RGB images across splits"):
        write_dataset(
            root,
            [_group("a", "orders", (first,)), _group("b", "billing", (second,))],
            splits={"orders": "train", "billing": "test"},
        )
    assert not root.exists()


@pytest.mark.parametrize("corruption", ["path", "dimensions", "hash", "duplicate", "split"])
def test_local_loader_rejects_inconsistent_dataset_records(tmp_path, corruption):
    root = _candidate(tmp_path)
    if corruption == "split":
        path = root / "splits.json"
        document = json.loads(path.read_text())
        del document["billing"]
        path.write_text(json.dumps(document))
    else:
        path = root / "charts.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        chart = rows[0]["charts"][0]
        if corruption == "duplicate":
            rows.append(rows[1])
        else:
            field, value = {
                "path": ("path", "../private.png"),
                "dimensions": ("width", 80),
                "hash": ("sha256", "0" * 64),
            }[corruption]
            chart[field] = value
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        load_dataset(root)


def test_release_revision_is_distinct_from_the_review_base(tmp_path):
    root = _candidate(tmp_path)
    candidate = load_dataset(root, revision=_BASE)
    assert candidate.reviews == {}
    with pytest.raises(ValueError, match="reviews"):
        load_dataset(root, require_reviewed=True)
    rows = _reviews(root)
    _write_reviews(root / "reviews", rows)

    release = load_dataset(
        root, revision=_RELEASE, review_base_revision=_BASE, require_reviewed=True
    )

    assert (release.revision, release.review_base_revision) == (_RELEASE, _BASE)
    assert release.reviews["p1-original"].decision == "approved"
    assert release.reviews["p1-original"].annotations == ()
    positive, hard_negative = release.reviews["p1-modified"].annotations
    assert (positive.type, positive.visibility) == ("positive", "partial")
    assert hard_negative.type == "hard_negative"
    assert release.reviews["c1"].decision == "excluded"


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "stale",
        "changed_image",
        "invalid_box",
        "corrected_status",
    ],
)
def test_consolidation_rejects_incomplete_or_inconsistent_reviews(tmp_path, problem):
    root = _candidate(tmp_path)
    rows = _reviews(root)
    article = rows["r1"][1]
    if problem == "missing":
        rows["r1"].pop()
    elif problem == "duplicate":
        rows["r1"].append(article)
    elif problem == "stale":
        article["reviewed_revision"] = _RELEASE
    elif problem == "changed_image":
        article["image_sha256"] = "1" * 64
    elif problem == "invalid_box":
        article["annotations"][0]["bbox"] = [0, 0, 13, 8]
    else:
        article["decision"] = "corrected"
    directory = tmp_path / "review-submissions"
    _write_reviews(directory, rows)

    with pytest.raises(ValueError):
        consolidate_reviews(load_dataset(root, revision=_BASE), directory, expected_revision=_BASE)


def _hf_api(*, private=True, head=_BASE, existing=()):
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(sha=head, private=private)
    api.list_repo_files.return_value = list(existing)
    api.create_commit.return_value = SimpleNamespace(oid=_RELEASE)
    return api


def _mock_snapshot(monkeypatch, root):
    def download(repo_id, **kwargs):
        return str(root)

    snapshot = Mock(side_effect=download)
    monkeypatch.setattr("huggingface_hub._snapshot_download.snapshot_download", snapshot)
    return snapshot


def test_candidate_publication_only_uploads_validated_dataset_paths(tmp_path):
    root = _candidate(tmp_path)
    (root / "raw.csv").write_text("private")
    api = _hf_api(existing=(".gitattributes", "README.md"))

    assert publish_candidate(root, "team/charts", expected_parent=_BASE, api=api) == _RELEASE

    args = api.create_commit.call_args.kwargs
    assert args["repo_type"] == "dataset"
    assert args["parent_commit"] == _BASE
    assert {op.path_in_repo for op in args["operations"]} == {
        "charts.jsonl",
        "splits.json",
        "images/p1-original.png",
        "images/p1-modified.png",
        "images/c1.png",
    }


def test_candidate_sdk_receives_the_validated_bytes_if_local_files_change(tmp_path):
    root = _candidate(tmp_path)
    paths = ("charts.jsonl", "images/p1-original.png")
    validated = {name: (root / name).read_bytes() for name in paths}
    api = _hf_api()

    def consume(*, operations, **kwargs):
        for name in paths:
            (root / name).write_bytes(b"changed after validation")
        received = {}
        for operation in operations:
            if operation.path_in_repo in paths:
                payload = operation.path_or_fileobj
                received[operation.path_in_repo] = (
                    payload if isinstance(payload, bytes) else Path(payload).read_bytes()
                )
        assert received == validated
        return SimpleNamespace(oid=_RELEASE)

    api.create_commit.side_effect = consume
    assert publish_candidate(root, "team/charts", expected_parent=_BASE, api=api) == _RELEASE


def test_candidate_rejects_unexpected_generation_metadata_before_upload(tmp_path):
    root = _candidate(tmp_path)
    manifest = root / "charts.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows[0]["provenance"]["render"]["private_field"] = "private data"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    api = _hf_api()

    with pytest.raises(ValueError, match="render"):
        publish_candidate(root, "team/charts", expected_parent=_BASE, api=api)

    api.create_commit.assert_not_called()


@pytest.mark.parametrize("problem", ["public", "stale", "existing"])
def test_candidate_publication_cannot_overwrite_or_publish_to_public_repo(tmp_path, problem):
    root = _candidate(tmp_path)
    api = _hf_api(
        private=problem != "public",
        head=_RELEASE if problem == "stale" else _BASE,
        existing=("charts.jsonl",) if problem == "existing" else (),
    )

    with pytest.raises(ValueError):
        publish_candidate(root, "team/charts", expected_parent=_BASE, api=api)

    api.create_commit.assert_not_called()


def test_review_publication_uploads_only_reviews_against_the_basis(tmp_path, monkeypatch):
    root = _candidate(tmp_path)
    local_reviews = tmp_path / "submissions"
    _write_reviews(local_reviews, _reviews(root))
    snapshot = _mock_snapshot(monkeypatch, root)
    api = _hf_api()
    api.snapshot_download = snapshot

    assert publish_reviews("team/charts", local_reviews, expected_parent=_BASE, api=api) == _RELEASE

    assert snapshot.call_args.kwargs["revision"] == _BASE
    args = api.create_commit.call_args.kwargs
    assert args["parent_commit"] == _BASE
    assert {op.path_in_repo for op in args["operations"]} == {
        "reviews/reviews.jsonl",
    }
    assert all(
        json.loads(line)["reviewed_revision"] == _BASE
        for op in args["operations"]
        for line in op.path_or_fileobj.splitlines()
    )
    assert not list((root / "reviews").iterdir())


def test_later_release_checks_chart_blobs_and_keeps_the_review_basis(tmp_path, monkeypatch):
    root = _candidate(tmp_path)
    work = tmp_path / "submissions"
    _write_reviews(work, _reviews(root))
    api = _hf_api(head=_RELEASE, existing=("charts.jsonl", "reviews/reviews.jsonl"))
    api.snapshot_download = _mock_snapshot(monkeypatch, root)
    files = [
        RepoFile(path=path, size=1, oid=path)
        for path in ("charts.jsonl", "splits.json", "images/p1-original.png")
    ]
    api.list_repo_tree.return_value = files
    publish_reviews("team/charts", work, expected_parent=_RELEASE, base_revision=_BASE, api=api)
    assert api.snapshot_download.call_args.kwargs["revision"] == _BASE
    args = api.create_commit.call_args.kwargs
    assert args["parent_commit"] == _RELEASE
    assert [op.path_in_repo for op in args["operations"]] == ["reviews/reviews.jsonl"]

    api.create_commit.reset_mock()
    api.list_repo_tree.side_effect = [
        [*files[:-1], RepoFile(path=files[-1].path, size=1, oid="changed")],
        files,
    ]
    with pytest.raises(ValueError, match="chart or split files changed"):
        publish_reviews("team/charts", work, expected_parent=_RELEASE, base_revision=_BASE, api=api)
    api.create_commit.assert_not_called()


def test_local_review_references_do_not_cross_the_hub_boundary(tmp_path, monkeypatch):
    root = _candidate(tmp_path)
    local_ref = load_dataset(root).revision
    work = tmp_path / "submissions"
    records = _reviews(root)
    for rows in records.values():
        for row in rows:
            row["reviewed_revision"] = local_ref
    _write_reviews(work, records)
    api = _hf_api()
    api.snapshot_download = _mock_snapshot(monkeypatch, root)
    with pytest.raises(ValueError):
        download_dataset("team/charts", tmp_path / "download", revision=local_ref, api=api)
    with pytest.raises(ValueError):
        publish_reviews("team/charts", work, expected_parent=local_ref, api=api)
    api.repo_info.assert_not_called()
    api.snapshot_download.assert_not_called()

    with pytest.raises(ValueError, match="stale revision"):
        publish_reviews("team/charts", work, expected_parent=_BASE, api=api)
    api.create_commit.assert_not_called()


def test_review_basis_download_inherits_the_publication_client_configuration(tmp_path, monkeypatch):
    root = _candidate(tmp_path)
    submissions = tmp_path / "submissions"
    _write_reviews(submissions, _reviews(root))
    snapshot = _mock_snapshot(monkeypatch, root)
    api = HfApi(endpoint="https://hf.example.test", token=False, headers={"X-Test": "private"})
    stub = _hf_api()
    monkeypatch.setattr(api, "repo_info", stub.repo_info)
    monkeypatch.setattr(api, "list_repo_files", stub.list_repo_files)
    monkeypatch.setattr(api, "create_commit", stub.create_commit)

    assert publish_reviews("team/charts", submissions, expected_parent=_BASE, api=api) == _RELEASE

    download = snapshot.call_args.kwargs
    assert download["endpoint"] == api.endpoint
    assert download["token"] is False
    assert download["headers"] == api.headers


def test_review_publication_protects_files_already_on_the_hub(tmp_path):
    api = _hf_api(existing=("reviews/r1.jsonl",))

    with pytest.raises(ValueError, match="existing reviews"):
        publish_reviews("team/charts", tmp_path, expected_parent=_BASE, api=api)

    api.create_commit.assert_not_called()


def test_server_side_head_conflict_is_reported_without_retry(tmp_path):
    root = _candidate(tmp_path)
    api = _hf_api()
    api.create_commit.side_effect = RuntimeError("head changed")

    with pytest.raises(RuntimeError, match="head changed"):
        publish_candidate(root, "team/charts", expected_parent=_BASE, api=api)

    api.create_commit.assert_called_once()


def test_downloaded_release_can_be_reopened_offline_with_the_original_basis(tmp_path, monkeypatch):
    root = _candidate(tmp_path)
    _write_reviews(root / "reviews", _reviews(root))
    snapshot = _mock_snapshot(monkeypatch, root)
    target = tmp_path / "download"

    dataset = download_dataset("team/charts", target, revision=_RELEASE, require_reviewed=True)

    assert dataset.root == target
    assert (dataset.revision, dataset.review_base_revision) == (_RELEASE, _BASE)
    offline = load_dataset(
        target, revision=_RELEASE, review_base_revision=_BASE, require_reviewed=True
    )
    assert offline == dataset
    samples = derive_samples(offline, split="train")
    assert [sample.chart_id for sample in samples] == ["p1-original", "p1-modified"]
    assert samples[0].positive_annotations == ()
    (target_annotation,) = samples[1].positive_annotations
    assert (target_annotation.kind, target_annotation.visibility, target_annotation.bbox) == (
        "temporal_gap",
        "partial",
        (0, 0, 5, 8),
    )
    assert snapshot.call_args.kwargs["revision"] == _RELEASE
    assert snapshot.call_args.kwargs.get("local_dir") is None
    snapshot.assert_called_once()


@pytest.mark.parametrize("excluded_partner", [None, "p1-original", "p1-modified"])
def test_samples_use_reviewed_targets_and_keep_independent_charts(tmp_path, excluded_partner):
    root = _candidate(tmp_path)
    rows = _reviews(root)
    original, modified = rows["r1"]
    control = rows["r2"][0]
    original["annotations"] = [
        {"kind": "outlier", "type": "positive", "visibility": "visible", "bbox": [1, 2, 3, 4]}
    ]
    control.update(decision="approved", annotations=[modified["annotations"][1]])
    for row in rows["r1"]:
        if row["chart_id"] == excluded_partner:
            row.update(decision="excluded", annotations=[])
    work = tmp_path / "reviews"
    _write_reviews(work, rows)
    release = finalize_dataset(root, work, tmp_path / "release", base_revision=_BASE)

    samples = derive_samples(release)
    assert [sample.chart_id for sample in samples] == [
        chart_id
        for chart_id in ("p1-original", "p1-modified", "c1")
        if chart_id != excluded_partner
    ]
    for sample in samples:
        assert sample.image_path == release.root / "images" / f"{sample.chart_id}.png"
        assert (sample.width, sample.height) == (12, 8)
        assert sample.annotations == release.reviews[sample.chart_id].annotations
        if sample.chart_id == "c1":
            assert (sample.split, sample.source_group) == ("test", "billing")
            assert len(sample.annotations) == 1
            assert sample.positive_annotations == ()
        else:
            assert (sample.split, sample.source_group) == ("train", "orders")
            expected = "visible" if sample.chart_id == "p1-original" else "partial"
            assert [annotation.visibility for annotation in sample.positive_annotations] == [
                expected
            ]
    assert derive_samples(release, split="test") == samples[-1:]
    assert derive_samples(release, split="validation") == ()


@pytest.mark.parametrize("image_state", ["intact", "missing", "damaged"])
def test_approved_empty_sample_decodes_only_on_access(tmp_path, image_state):
    root = _candidate(tmp_path)
    work = tmp_path / "reviews"
    _write_reviews(work, _reviews(root))
    release = finalize_dataset(root, work, tmp_path / "release", base_revision=_BASE)
    path = release.root / "images/p1-original.png"
    if image_state == "missing":
        path.unlink()
    elif image_state == "damaged":
        path.write_bytes(path.read_bytes()[:42])

    sample = derive_samples(release, split="train")[0]
    assert sample.chart_id == "p1-original"
    assert sample.annotations == sample.positive_annotations == ()
    if image_state == "intact":
        with load_sample_image(sample) as image:
            assert image.mode == "RGB"
            assert image.size == (12, 8)
            assert image.getpixel((0, 0)) == (255, 0, 0)
    else:
        with pytest.raises(OSError, match=r"p1-original.*png"):
            load_sample_image(sample)


def test_reviewed_release_to_reloaded_predictions(tmp_path):
    root = _candidate(tmp_path)
    work = tmp_path / "reviews"
    _write_reviews(work, _reviews(root))
    release = finalize_dataset(root, work, tmp_path / "release", base_revision=_BASE)
    samples = derive_samples(release, split="train")
    negative, positive = samples

    with load_sample_image(positive) as image:
        transform = ImageTransform(image.size, (6, 4), (8, 8), (1, 3))
    (target,) = positive.positive_annotations
    x1, y1, x2, y2 = transform.to_input(target.bbox)
    model_box = (x1 - 0.125, y1 + 0.125, x2, y2)
    result = validate_predictions(
        positive.chart_id,
        [{"pattern_type": target.kind, "bbox": transform.to_original(model_box)}],
        width=positive.width,
        height=positive.height,
    )
    failure = ChartPrediction(negative.chart_id, errors=("Synthetic inference failure",))
    path = tmp_path / "predictions.jsonl"
    chart_ids = [sample.chart_id for sample in samples]
    write_predictions(path, [failure, result], expected_samples=samples)
    stored = read_predictions(path, expected_samples=samples)

    validate_completeness(stored, chart_ids)
    assert [entry.status for entry in stored] == ["invalid", "valid"]
    assert stored[1].predictions[0].bbox == (0, 0.25, 5, 8)
    assert stored[1].predictions[0].pattern_type == target.kind
