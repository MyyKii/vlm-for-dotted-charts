import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from huggingface_hub import HfApi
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
    save_reviewer_review,
    write_dataset,
)

_BASE = "a" * 40
_RELEASE = "b" * 40


def test_local_review_can_be_saved_reopened_and_corrected(tmp_path):
    root = _candidate(tmp_path)
    dataset = load_dataset(root, revision=_BASE)
    work = tmp_path / "submissions"
    _write_reviews(work, {"r2": _reviews(root)["r2"]})
    other_file = (work / "r2.jsonl").read_bytes()
    original_image = (root / "images/p1-original.png").read_bytes()
    chart = dataset.groups[0].charts[0]
    approved = Review(chart.id, chart.sha256, _BASE, "approved", "No visible pattern", ())

    saved = save_reviewer_review(dataset, work, "r1", approved, previous={})
    assert saved[chart.id] == ("r1", approved)
    assert load_review_pool(dataset, work) == saved
    with pytest.raises(ValueError, match=r"already reviewed.*r1.jsonl"):
        save_reviewer_review(dataset, work, "r3", approved, previous={})
    assert not (work / "r3.jsonl").exists()
    correction = Review(chart.id, chart.sha256, _BASE, "excluded", "Chart is unreadable", ())
    save_reviewer_review(dataset, work, "r1", correction, previous=saved)

    assert load_review_pool(dataset, work)[chart.id] == ("r1", correction)
    assert (work / "r2.jsonl").read_bytes() == other_file
    assert (root / "images/p1-original.png").read_bytes() == original_image
    assert not list((root / "reviews").iterdir())
    with pytest.raises(ValueError, match="changed"):
        save_reviewer_review(dataset, work, "r1", approved, previous=saved)
    remaining = dataset.groups[0].charts[1]
    save_reviewer_review(
        dataset,
        work,
        "r1",
        Review(remaining.id, remaining.sha256, _BASE, "approved", "Checked", ()),
        previous={chart.id: ("r1", correction)},
    )
    reviewed = consolidate_reviews(dataset, work, expected_revision=_BASE)
    assert reviewed.reviews[chart.id] == ("r1", correction)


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
    (work / "r1.lock").touch()
    finalize_dataset(root, work, release)
    reviewed = load_dataset(release, require_reviewed=True)
    assert reviewed.revision == reviewed.review_base_revision == candidate.revision
    assert len(reviewed.reviews) == 3
    assert not reviewed.reviews["p1-original"][1].annotations
    assert [a.type for a in reviewed.reviews["p1-modified"][1].annotations] == [
        "positive",
        "hard_negative",
    ]
    assert reviewed.reviews["c1"][1].decision == "excluded"
    assert not list((root / "reviews").iterdir())
    with pytest.raises(FileExistsError):
        finalize_dataset(root, work, release)


def _pause_review_before_replace(root, work, review, at_replace, release):
    original_replace = Path.replace

    def paused_replace(path, target):
        at_replace.set()
        if not release.wait(10):
            raise TimeoutError("Timed out waiting for the competing save")
        return original_replace(path, target)

    with patch.object(Path, "replace", paused_replace):
        save_reviewer_review(load_dataset(root, revision=_BASE), work, "r1", review, previous={})


def test_concurrent_local_saves_cannot_overwrite_first_writer(tmp_path):
    root = _candidate(tmp_path)
    dataset = load_dataset(root, revision=_BASE)
    work = tmp_path / "submissions"
    chart = dataset.groups[0].charts[0]
    first = Review(chart.id, chart.sha256, _BASE, "approved", "First review", ())
    second = replace(first, reason="Competing review")
    context = get_context("spawn")
    at_replace, release = context.Event(), context.Event()
    writer = context.Process(
        target=_pause_review_before_replace, args=(root, work, first, at_replace, release)
    )
    writer.start()
    try:
        assert at_replace.wait(10)
        with pytest.raises(ValueError, match="being saved"):
            save_reviewer_review(dataset, work, "r1", second, previous={})
    finally:
        release.set()
        writer.join(10)
        if writer.is_alive():
            writer.terminate()
            writer.join()

    assert writer.exitcode == 0
    with pytest.raises(ValueError, match="changed"):
        save_reviewer_review(dataset, work, "r1", second, previous={})
    assert load_review_pool(dataset, work) == {chart.id: ("r1", first)}


@pytest.mark.parametrize("problem", ["revision", "hash", "release", "dataset-root"])
def test_local_review_rejects_writes_outside_its_candidate_contract(tmp_path, problem):
    root = _candidate(tmp_path)
    dataset = load_dataset(root, revision=_BASE)
    work = tmp_path / "submissions"
    chart = dataset.groups[0].charts[0]
    review = Review(chart.id, chart.sha256, _BASE, "approved", "Reviewed", ())
    reviewer = "r1"
    if problem == "revision":
        review = replace(review, reviewed_revision=_RELEASE)
    elif problem == "hash":
        review = replace(review, image_sha256="1" * 64)
    elif problem == "release":
        _write_reviews(root / "reviews", _reviews(root))
        dataset = load_dataset(root, revision=_RELEASE, require_reviewed=True)
    else:
        work = root / "reviews"

    with pytest.raises(ValueError):
        save_reviewer_review(dataset, work, reviewer, review, previous={})

    assert not work.exists() or not list(work.iterdir())


def test_identical_reviews_from_different_people_conflict(tmp_path):
    root = _candidate(tmp_path)
    work = tmp_path / "submissions"
    records = _reviews(root)
    records["r2"].append(records["r1"][0])
    _write_reviews(work, records)

    with pytest.raises(ValueError, match=r"conflict.*p1-original.*r1.jsonl.*r2.jsonl"):
        consolidate_reviews(load_dataset(root, revision=_BASE), work, expected_revision=_BASE)


@pytest.mark.parametrize("reviewer", ["../other", "team/person", r"team\person", "Markus", "con"])
def test_unsafe_reviewer_id_cannot_create_a_file(tmp_path, reviewer):
    dataset = load_dataset(_candidate(tmp_path))
    work = tmp_path / "submissions"
    chart = dataset.groups[0].charts[0]
    review = Review(chart.id, chart.sha256, dataset.revision, "approved", "Checked", ())

    with pytest.raises(ValueError, match="Reviewer ID"):
        save_reviewer_review(dataset, work, reviewer, review, previous={})
    assert not work.exists()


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
                reason="Checked the whole chart",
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
    for reviewer, rows in by_reviewer.items():
        (directory / f"{reviewer}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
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
    assert release.reviews["p1-original"][1].decision == "approved"
    assert release.reviews["p1-original"][1].annotations == ()
    positive, hard_negative = release.reviews["p1-modified"][1].annotations
    assert (positive.type, positive.visibility) == ("positive", "partial")
    assert hard_negative.type == "hard_negative"
    assert release.reviews["c1"][1].decision == "excluded"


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
    def download(repo_id, *, local_dir, **kwargs):
        copytree(root, local_dir, dirs_exist_ok=True)
        return str(local_dir)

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
        "reviews/r1.jsonl",
        "reviews/r2.jsonl",
    }
    assert all(
        json.loads(line)["reviewed_revision"] == _BASE
        for op in args["operations"]
        for line in op.path_or_fileobj.splitlines()
    )
    assert not list((root / "reviews").iterdir())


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
    assert snapshot.call_args.kwargs["revision"] == _RELEASE
    assert Path(snapshot.call_args.kwargs["local_dir"]) != root
    snapshot.assert_called_once()
