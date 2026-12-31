import asyncio
import json
import subprocess
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from huggingface_hub import constants
from PIL import Image, PngImagePlugin
from test_review_workflow import draft, driver

import dotted_charts.data.dataset as storage
from dotted_charts.data.dataset import (
    Chart,
    ChartGroup,
    GenerationProvenance,
    HFRevision,
    load_dataset,
    load_hf_dataset,
    read_chart_png,
    upload_dataset,
    write_dataset,
)
from dotted_charts.data.samples import (
    DataReference,
    check_sample_splits,
    derive_samples,
    load_data_references,
    load_experiment_split,
    load_sample_image,
    prepare_samples,
)
from dotted_charts.evaluation import evaluate, evaluate_run
from dotted_charts.models.image_space import ImageTransform
from dotted_charts.models.predictions import (
    ChartPrediction,
    RunMetadata,
    read_predictions,
    validate_predictions,
    write_predictions,
)
from dotted_charts.review.app import create_app
from dotted_charts.review.store import (
    REVIEW_PATH,
    PatternAnnotation,
    Review,
    load_review_pool,
    save_group_reviews,
)

_REPO = "team/charts"
_TIME = "2026-01-01T10:00:00+00:00"


def _png(color, *, description=None, size=(12, 8)):
    output = BytesIO()
    metadata = None
    if description:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Description", description)
    Image.new("RGB", size, color).save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()


def _chart(chart_id, role, png):
    with Image.open(BytesIO(png)) as image:
        width, height = image.size
        rgb = sha256(f"{width}x{height}:".encode() + image.tobytes()).hexdigest()
    return Chart(
        chart_id, role, f"images/{chart_id}.png", width, height, sha256(png).hexdigest(), (), rgb
    )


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
        _chart(chart_id, role, png)
        for chart_id, role, png in zip(names, roles, image_bytes, strict=True)
    )
    return ChartGroup(name if pair else None, source_group, provenance, charts), image_bytes


def _local(tmp_path):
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


def _review(chart, decision="approved", annotations=()):
    return Review(chart.id, chart.sha256, decision, annotations, "A Reviewer", _TIME)


def _write_reviews(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(row)) + "\n" for row in rows))


def _write_control(root, name, source, split, color, **png_options):
    write_dataset(
        root, [_group(name, source, (_png(color, **png_options),))], splits={source: split}
    )
    return root


def _change_chart(root, change):
    path = root / "charts.jsonl"
    groups = [json.loads(line) for line in path.read_text().splitlines()]
    change(groups[0]["charts"][0])
    path.write_text("".join(json.dumps(row) + "\n" for row in groups))


def test_manifest_records_dimension_aware_rgb_hash(tmp_path):
    root = _local(tmp_path)
    first = json.loads((root / "charts.jsonl").read_text().splitlines()[0])["charts"][0]
    assert first["rgb_sha256"] == sha256(b"12x8:" + bytes((255, 0, 0)) * 96).hexdigest()
    different_shape = _write_control(tmp_path / "wide", "wide", "wide", "test", "red", size=(24, 4))
    (group,) = load_dataset(different_shape).groups
    assert group.charts[0].rgb_sha256 != first["rgb_sha256"]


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


@pytest.mark.parametrize(
    "corruption", ["path", "dimensions", "hash", "duplicate", "split", "box", "missing_box"]
)
def test_local_loader_rejects_inconsistent_metadata(tmp_path, corruption):
    root = _local(tmp_path)
    if corruption == "split":
        (root / "splits.json").write_text('{"orders":"train"}')
    elif corruption == "duplicate":
        path = root / "charts.jsonl"
        path.write_bytes(path.read_bytes() * 2)
    else:
        field, value = {
            "path": ("path", "../private.png"),
            "dimensions": ("width", 80),
            "hash": ("sha256", "invalid"),
            "box": (
                "proposals",
                [{"kind": "cluster", "origin": "natural", "bbox": [0, 0, 13, 8], "issues": []}],
            ),
            "missing_box": (
                "proposals",
                [{"kind": "cluster", "origin": "natural", "bbox": None, "issues": ["out_of_view"]}],
            ),
        }[corruption]
        _change_chart(root, lambda chart: chart.update({field: value}))
    with pytest.raises(ValueError):
        load_dataset(root)


def test_local_image_symlinks_are_rejected(tmp_path):
    root = _local(tmp_path)
    dataset = load_dataset(root)
    chart = dataset.groups[0].charts[0]
    image = root / chart.path
    elsewhere = tmp_path / "outside.png"
    image.rename(elsewhere)
    image.symlink_to(elsewhere)
    with pytest.raises(ValueError, match="regular"):
        read_chart_png(dataset, chart)
    directory = root / "images"
    target = tmp_path / "outside-images"
    directory.rename(target)
    directory.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        load_dataset(root)


def test_pair_save_is_atomic_and_rejects_stale_edits(tmp_path, monkeypatch):
    root = _local(tmp_path)
    dataset = load_dataset(root)
    path = root / "reviews.jsonl"
    group = dataset.groups[0]
    records = (_review(group.charts[0]), _review(group.charts[1], "excluded"))
    saved = save_group_reviews(dataset, path, group, records, previous={})
    original = path.read_bytes()
    assert [row["chart_id"] for row in map(json.loads, original.splitlines())] == sorted(saved)
    assert load_review_pool(dataset, path) == saved
    revised = (replace(records[0], decision="excluded", reviewer="Second Reviewer"), records[1])
    with pytest.raises(ValueError, match="changed"):
        save_group_reviews(dataset, path, group, revised, previous={})
    with monkeypatch.context() as monkey:

        def fail_replace(source, target):
            raise OSError("replacement failed")

        monkey.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="replacement failed"):
            save_group_reviews(dataset, path, group, revised, previous=saved)
    assert path.read_bytes() == original
    updated = save_group_reviews(dataset, path, group, revised, previous=saved)
    assert updated[records[0].chart_id].reviewer == "Second Reviewer"
    assert updated[records[1].chart_id] == saved[records[1].chart_id]


def _pause_review_before_replace(root, path, reviews, at_replace, release):
    original_replace = Path.replace

    def paused_replace(source, target):
        at_replace.set()
        if not release.wait(10):
            raise TimeoutError("Timed out waiting for the competing save")
        return original_replace(source, target)

    with patch.object(Path, "replace", paused_replace):
        dataset = load_dataset(root)
        save_group_reviews(dataset, path, dataset.groups[0], reviews, previous={})


def test_concurrent_local_saves_cannot_overwrite_first_writer(tmp_path):
    root = _local(tmp_path)
    dataset = load_dataset(root)
    path = root / "reviews.jsonl"
    group = dataset.groups[0]
    first = tuple(_review(chart) for chart in group.charts)
    second = tuple(replace(review, reviewer="Other Reviewer") for review in first)
    context = get_context("spawn")
    at_replace, release = context.Event(), context.Event()
    writer = context.Process(
        target=_pause_review_before_replace, args=(root, path, first, at_replace, release)
    )
    writer.start()
    try:
        assert at_replace.wait(10)
        with pytest.raises(ValueError, match="being saved"):
            save_group_reviews(dataset, path, group, second, previous={})
    finally:
        release.set()
        writer.join(10)
        if writer.is_alive():
            writer.terminate()
            writer.join()

    assert writer.exitcode == 0
    with pytest.raises(ValueError, match="changed"):
        save_group_reviews(dataset, path, group, second, previous={})
    assert load_review_pool(dataset, path) == {review.chart_id: review for review in first}


@pytest.mark.parametrize(
    "problem", ["hash", "id", "partial", "bbox", "class", "classification", "decision"]
)
def test_review_integrity_is_checked_before_saving(tmp_path, problem):
    root = _local(tmp_path)
    dataset = load_dataset(root)
    path = root / "reviews.jsonl"
    group = dataset.groups[0]
    first, second = (_review(chart) for chart in group.charts)
    match problem:
        case "hash":
            second = replace(second, image_sha256="1" * 64)
        case "id":
            second = replace(second, chart_id="unknown")
        case "bbox":
            second = replace(
                second,
                annotations=(PatternAnnotation("cluster", "positive", (0, 0, 13, 8), "partial"),),
            )
        case "class":
            second = replace(
                second, annotations=(PatternAnnotation("other", "hard_negative", (0, 0, 4, 8)),)
            )
        case "classification":
            second = replace(
                second, annotations=(PatternAnnotation("cluster", "positive", (0, 0, 4, 8)),)
            )
        case "decision":
            second = replace(second, decision="open")
    with pytest.raises(ValueError):
        save_group_reviews(
            dataset, path, group, (first,) if problem == "partial" else (first, second), previous={}
        )
    assert not path.exists()


def test_identical_duplicate_reviews_are_rejected(tmp_path):
    root = _local(tmp_path)
    dataset = load_dataset(root)
    path = root / "reviews.jsonl"
    row = _review(dataset.groups[0].charts[0])
    _write_reviews(path, [row, row])
    with pytest.raises(ValueError, match="duplicate review"):
        load_review_pool(dataset, path)


@pytest.mark.parametrize("annotations", [[], "", {}, None])
def test_review_annotations_must_be_a_json_list(tmp_path, annotations):
    dataset = load_dataset(_local(tmp_path))
    path = dataset.source / "reviews.jsonl"
    review = _review(dataset.groups[0].charts[0])
    path.write_text(json.dumps({**asdict(review), "annotations": annotations}) + "\n")
    if isinstance(annotations, list):
        assert load_review_pool(dataset, path) == {review.chart_id: review}
    else:
        with pytest.raises(ValueError):
            load_review_pool(dataset, path)


class MockHub:
    """An initialized dataset repo with immutable SDK snapshots."""

    def __init__(self, cache):
        self.cache = cache
        self.private = True
        self.head = "0" * 40
        self.commits = {self.head: {".gitattributes": b"", "README.md": b"Dataset card\n"}}
        self.downloads = []
        self.transfers = []
        self.head_reads = 0
        self.writes = []
        self.fail_commit = False

    def repo_info(self, repo_id, *, repo_type):
        assert repo_id == _REPO and repo_type == "dataset"
        self.head_reads += 1
        return SimpleNamespace(private=self.private, sha=self.head)

    def list_repo_files(self, repo_id, *, repo_type, revision):
        assert repo_id == _REPO and repo_type == "dataset"
        return list(self.commits[revision])

    def hf_hub_download(self, repo_id, name, *, repo_type, revision, local_files_only):
        assert repo_id == _REPO and repo_type == "dataset"
        self.downloads.append((revision, name))
        snapshot = self.cache / "snapshots" / revision / name
        if not snapshot.exists():
            if local_files_only:
                raise FileNotFoundError(name)
            content = self.commits[revision][name]
            blob = self.cache / "blobs" / sha256(content).hexdigest()
            blob.parent.mkdir(parents=True, exist_ok=True)
            if not blob.exists():
                self.transfers.append((revision, name))
                blob.write_bytes(content)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.symlink_to(blob)
        return str(snapshot)

    def create_commit(self, *, repo_id, repo_type, parent_commit, commit_message, operations):
        assert repo_id == _REPO and repo_type == "dataset"
        updates = {op.path_in_repo: op.path_or_fileobj for op in operations}
        self.writes.append((parent_commit, updates))
        if self.fail_commit:
            raise OSError("parent conflict on the Hub")
        assert parent_commit == self.head and commit_message
        self.head = f"{len(self.commits):040x}"
        self.commits[self.head] = {**self.commits[parent_commit], **updates}
        return SimpleNamespace(oid=self.head)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    mock = MockHub(tmp_path / "hf-cache")
    monkeypatch.setattr(storage, "HfApi", lambda: mock)
    return mock


def test_initial_and_incremental_upload_are_atomic_and_idempotent(tmp_path, hub):
    root = _local(tmp_path)
    (root / "raw.csv").write_text("private")
    dataset = load_dataset(root)
    pair = dataset.groups[0]
    path = root / "reviews.jsonl"
    row = (_review(pair.charts[0]), _review(pair.charts[1], "excluded"))
    saved = save_group_reviews(dataset, path, pair, row, previous={})
    initial = upload_dataset(root, _REPO)
    first = hub.commits[initial]
    assert set(first) == {
        ".gitattributes",
        "README.md",
        "charts.jsonl",
        "splits.json",
        "images/p1-original.png",
        "images/p1-modified.png",
        "images/c1.png",
    }
    assert len(hub.writes) == 1
    assert first["README.md"] == b"Dataset card\n"
    assert all(first[chart.path] == (root / chart.path).read_bytes() for chart in pair.charts)
    assert upload_dataset(root, _REPO) == initial
    assert len(hub.writes) == 1

    batch = tmp_path / "append"
    added = _group("c2", "shipping", (_png("purple"),))
    repeated = [(group, tuple(first[c.path] for c in group.charts)) for group in dataset.groups]
    write_dataset(batch, [*repeated, added], splits={**dataset.splits, "shipping": "validation"})
    hub.downloads.clear()
    new = upload_dataset(batch, _REPO)
    parent, updates = hub.writes[-1]
    assert parent == initial
    assert set(updates) == {"images/c2.png", "charts.jsonl", "splits.json"}
    assert updates["charts.jsonl"].startswith(first["charts.jsonl"])
    assert json.loads(updates["splits.json"]) == {**dataset.splits, "shipping": "validation"}
    assert {name for _, name in hub.downloads} == {"charts.jsonl", "splits.json"}
    assert load_review_pool(load_hf_dataset(_REPO, revision=new), path) == saved


def test_hf_dashboard_keeps_its_session_pinned_and_downloads_only_the_open_group(tmp_path, hub):
    root = _local(tmp_path)
    initial = upload_dataset(root, _REPO)
    review_path = tmp_path / REVIEW_PATH
    hub.downloads.clear()
    dataset = load_hf_dataset(_REPO)
    send = driver(create_app(dataset, review_path, "Reviewer"))
    assert [name for _, name in hub.downloads] == ["charts.jsonl", "splits.json"]
    assert isinstance(dataset.source, HFRevision) and dataset.source.commit == initial

    async def review():
        opened = await send()
        assert [chart["id"] for chart in opened["charts"]] == ["p1-original", "p1-modified"]
        assert [name for _, name in hub.downloads if name.startswith("images/")] == [
            "images/p1-original.png",
            "images/p1-modified.png",
        ]
        added = _write_control(tmp_path / "added", "future", "orders", "train", "orange")
        upload_dataset(added, _REPO)
        next_group = await send(
            "save", drafts=[draft("p1-original", "approved"), draft("p1-modified", "excluded")]
        )
        assert next_group["groups"] == 2
        assert [chart["id"] for chart in next_group["charts"]] == ["c1"]
        assert [name for _, name in hub.transfers if name.startswith("images/")] == [
            "images/p1-original.png",
            "images/p1-modified.png",
            "images/c1.png",
        ]
        assert all(
            commit == initial for commit, name in hub.downloads if name.startswith("images/")
        )
        assert [
            row["decision"] for row in map(json.loads, review_path.read_text().splitlines())
        ] == [
            "excluded",
            "approved",
        ]

    asyncio.run(review())


@pytest.mark.parametrize(
    "problem", ["id", "path", "split", "rgb", "source", "metadata", "pair", "changed_png"]
)
def test_upload_rejects_combined_dataset_conflicts(tmp_path, hub, problem):
    local = _local(tmp_path)
    upload_dataset(local, _REPO)
    group = _group("new", "shipping", (_png("purple"),))
    split = "validation"
    match problem:
        case "id":
            group = _group("c1", "shipping", (_png("purple"),))
        case "path":
            group = _group("C1", "shipping", (_png("purple"),))
        case "split":
            group = _group("new", "orders", (_png("purple"),))
        case "rgb":
            group = _group("new", "shipping", (_png("red", description="Different encoding"),))
        case "source":
            chart_group, pngs = group
            source = load_dataset(local).groups[0].provenance
            group = replace(chart_group, provenance=source), pngs
        case "changed_png":
            group = _group("c1", "billing", (_png("purple"),))
            split = "test"
        case "metadata":
            prior = load_dataset(local).groups[1]
            group = replace(prior, provenance=replace(prior.provenance, seed=9)), (_png("blue"),)
            split = "test"
        case "pair":
            fresh, pngs = _group(
                "other-pair", "shipping", (_png("white"), _png("black")), pair=True
            )
            group = replace(fresh, pair_id="p1"), pngs
    batch = tmp_path / "append"
    write_dataset(batch, [group], splits={group[0].source_group: split})
    with pytest.raises(ValueError, match="Conflicting|across splits|same source"):
        upload_dataset(batch, _REPO)
    assert len(hub.writes) == 1


@pytest.mark.parametrize(
    "problem", ["PNG", "rgb", "dimensions", "missing", "provenance", "public", "partial"]
)
def test_upload_rejects_invalid_input_before_commit(tmp_path, hub, problem):
    root = _write_control(tmp_path / "local", "c1", "source", "train", "orange")
    match problem:
        case "PNG":
            bad = b"not a PNG"
            (root / "images/c1.png").write_bytes(bad)
            _change_chart(root, lambda chart: chart.update(sha256=sha256(bad).hexdigest()))
        case "rgb":
            _change_chart(root, lambda chart: chart.update(rgb_sha256="0" * 64))
        case "dimensions":
            _change_chart(root, lambda chart: chart.update(width=10))
        case "missing":
            (root / "images/c1.png").unlink()
        case "provenance":
            manifest = root / "charts.jsonl"
            document = json.loads(manifest.read_text())
            document["provenance"]["seed"] = -1
            manifest.write_text(json.dumps(document) + "\n")
        case "public":
            hub.private = False
        case "partial":
            hub.commits[hub.head]["splits.json"] = b"{}"
    with pytest.raises(ValueError):
        upload_dataset(root, _REPO)
    assert hub.writes == []


def test_upload_sends_validated_bytes_and_does_not_retry_parent_conflict(
    tmp_path, hub, monkeypatch
):
    root = _local(tmp_path)
    old = (root / "images/c1.png").read_bytes()
    create_commit = hub.create_commit

    def change_file_then_commit(**kwargs):
        (root / "images/c1.png").write_bytes(b"changed")
        return create_commit(**kwargs)

    monkeypatch.setattr(hub, "create_commit", change_file_then_commit)
    hub.fail_commit = True
    with pytest.raises(OSError, match="parent conflict"):
        upload_dataset(root, _REPO)
    assert len(hub.writes) == 1
    parent, updates = hub.writes[0]
    assert parent == hub.head
    assert updates["images/c1.png"] == old
    assert len(hub.commits) == 1


def test_native_sdk_cache_offline_reads_pinned_snapshot_symlinks(tmp_path, monkeypatch):
    root = _local(tmp_path)
    sha = "a" * 40
    cache = tmp_path / "native-cache"
    cache_repo = cache / "datasets--team--charts"
    snapshot = cache_repo / "snapshots" / sha
    blobs = cache_repo / "blobs"
    blobs.mkdir(parents=True)
    for name in ("charts.jsonl", "splits.json", "images/p1-original.png"):
        content = (root / name).read_bytes()
        blob = blobs / sha256(content).hexdigest()
        blob.write_bytes(content)
        pointer = snapshot / name
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.symlink_to(blob)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    ds = load_hf_dataset(_REPO, revision=sha, local_files_only=True)
    original, modified = ds.groups[0].charts
    assert read_chart_png(ds, original) == (root / original.path).read_bytes()
    with pytest.raises(FileNotFoundError):
        read_chart_png(ds, modified)
    with pytest.raises(ValueError, match="explicit"):
        load_hf_dataset(_REPO, local_files_only=True)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_open_charts_are_only_allowed_in_train(tmp_path, split):
    root = _local(tmp_path)
    ds = load_dataset(root)
    ds = replace(ds, splits={**ds.splits, "orders": split})
    if split == "test":
        ds = replace(ds, splits={**ds.splits, "billing": "train"})
    original, modified = ds.groups[0].charts
    reviews = {original.id: _review(original)}
    if split != "train":
        with pytest.raises(ValueError, match=f"Missing reviews for {split}"):
            derive_samples(ds, reviews, split=split)
    else:
        assert [s.chart_id for s in derive_samples(ds, reviews, split=split).samples] == [
            original.id
        ]
    reviews[modified.id] = _review(modified, "excluded")
    assert [s.chart_id for s in derive_samples(ds, reviews, split=split).samples] == [original.id]


@pytest.mark.parametrize("state", ["intact", "missing", "damaged"])
def test_selected_png_preparation_checks_integrity(tmp_path, state):
    root = _local(tmp_path)
    ds = load_dataset(root)
    original, _ = ds.groups[0].charts
    sample_set = derive_samples(ds, {original.id: _review(original)}, split="train")
    with pytest.raises(ValueError, match="Prepare the image"):
        load_sample_image(sample_set.samples[0])
    chosen = root / original.path
    (root / ds.groups[1].charts[0].path).unlink()
    if state == "missing":
        chosen.unlink()
    elif state == "damaged":
        chosen.write_bytes(b"changed")
    if state == "intact":
        (sample,) = prepare_samples(sample_set)["train"]
        with load_sample_image(sample) as image:
            assert image.mode == "RGB" and image.size == (12, 8)
            assert image.getpixel((0, 0)) == (255, 0, 0)
    else:
        with pytest.raises(ValueError, match="checksum|regular"):
            prepare_samples(sample_set)


@pytest.mark.parametrize("relationship", ["source group", "identical RGB", "identical PNG"])
def test_prepare_detects_leakage_across_referenced_populations(tmp_path, relationship):
    same_process = relationship == "source group"
    roots = (
        _write_control(tmp_path / "a", "a", "process", "train", "blue"),
        _write_control(
            tmp_path / "b",
            "b",
            "process" if same_process else "other",
            "validation",
            "green" if same_process else "blue",
            description=None if relationship == "identical PNG" else "different encoding",
        ),
    )
    if relationship == "identical PNG":
        _change_chart(roots[1], lambda chart: chart.update(rgb_sha256="0" * 64))
    parts = []
    for root, split in zip(roots, ("train", "validation"), strict=True):
        ds = load_dataset(root)
        (group,) = ds.groups
        (chart,) = group.charts
        parts.append(derive_samples(ds, {chart.id: _review(chart)}, split=split))
    with pytest.raises(ValueError, match=relationship):
        check_sample_splits(*parts)
    with pytest.raises(ValueError, match=relationship):
        prepare_samples(*parts)


@pytest.mark.parametrize("problem", ["wrong_rgb", "truncated_png"])
def test_local_sample_checks_decoded_rgb(tmp_path, problem):
    root = _write_control(tmp_path / "data", "chart", "process", "train", "blue")
    image = root / "images/chart.png"
    if problem == "wrong_rgb":
        _change_chart(root, lambda chart: chart.update(rgb_sha256="0" * 64))
    else:
        truncated = image.read_bytes()[:43]
        with Image.open(BytesIO(truncated)) as header:
            assert header.size == (12, 8)
        image.write_bytes(truncated)
        _change_chart(root, lambda chart: chart.update(sha256=sha256(truncated).hexdigest()))
    dataset = load_dataset(root)
    (chart,) = dataset.groups[0].charts
    part = derive_samples(dataset, {chart.id: _review(chart)}, split="train")
    with pytest.raises(ValueError, match="RGB checksum|decode PNG"):
        prepare_samples(part)


def _commit_reviews(checkout, rows):
    _write_reviews(checkout / REVIEW_PATH, rows)
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "add", REVIEW_PATH.as_posix()], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.test",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-qm",
            "Reviews",
        ],
        check=True,
    )
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    checkout = tmp_path / "git"
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    return checkout


def test_experiment_uses_committed_reviews_selective_cache_and_historical_eval(
    tmp_path, checkout, hub, caplog
):
    root = _local(tmp_path)
    first = upload_dataset(root, _REPO)
    local = load_dataset(root)
    original, modified = local.groups[0].charts
    negative_region = PatternAnnotation("batching", "hard_negative", (6, 1, 12, 8))
    target = PatternAnnotation("temporal_gap", "positive", (0, 0, 5, 8), "partial")
    rows = (
        _review(original, annotations=(negative_region,)),
        _review(modified, annotations=(target,)),
    )
    old_git = _commit_reviews(checkout, rows)

    added = _write_control(tmp_path / "added", "future", "orders", "train", "orange")
    second = upload_dataset(added, _REPO)
    future = load_dataset(added).groups[0].charts[0]
    current_git = _commit_reviews(checkout, (*rows, _review(future)))
    _write_reviews(checkout / REVIEW_PATH, [replace(rows[0], decision="excluded", annotations=())])
    path = tmp_path / "experiment.json"
    path.write_text(
        json.dumps(
            {
                "data": {
                    "train": {"hf_commit": second, "review_commit": current_git},
                    "validation": {"hf_commit": first, "review_commit": old_git},
                    "test": {"hf_commit": first, "review_commit": current_git, "historical": True},
                }
            }
        )
    )
    refs = load_data_references(path, repo_id=_REPO)
    assert refs["validation"] == DataReference(HFRevision(_REPO, first), old_git)
    assert refs["test"].historical
    historical = refs["test"]
    hub.downloads.clear()
    head_reads = hub.head_reads
    with pytest.raises(ValueError, match="unknown chart review: future"):
        load_experiment_split(
            replace(historical, historical=False), split="train", checkout=checkout
        )
    data = load_experiment_split(historical, split="train", checkout=checkout)
    assert "Ignored 1 reviews" in caplog.text
    assert hub.head_reads == head_reads
    assert {name for _, name in hub.downloads} == {"charts.jsonl", "splits.json"}
    assert [sample.chart_id for sample in data.samples] == [original.id, modified.id]
    assert data.samples[0].annotations == (negative_region,)
    assert data.samples[0].positive_annotations == ()
    assert data.samples[1].positive_annotations == (target,)
    (train,) = prepare_samples(data).values()
    assert [name for _, name in hub.downloads if name.startswith("images/")] == [
        original.path,
        modified.path,
    ]
    assert all(sample.image_path.is_symlink() for sample in train)
    transfers = list(hub.transfers)
    offline = load_experiment_split(
        historical, split="train", checkout=checkout, local_files_only=True
    )
    assert prepare_samples(offline)["train"] == train
    assert hub.transfers == transfers

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run = RunMetadata(
        "synthetic",
        "example",
        "model-sha",
        "d" * 40,
        {"seed": 3},
        "train",
        "protocol",
        {"train": historical},
    )
    (run_dir / "run.json").write_text(json.dumps(asdict(run)))
    with load_sample_image(train[1]) as image:
        transform = ImageTransform(image.size, (6, 4), (8, 8), (1, 3))
    model_box = transform.to_input(target.bbox)
    positive = validate_predictions(
        modified.id,
        [{"pattern_type": target.kind, "bbox": transform.to_original(model_box)}],
        width=modified.width,
        height=modified.height,
    )
    predictions = (ChartPrediction(original.id, errors=("Synthetic inference failure",)), positive)
    write_predictions(run_dir / "predictions.jsonl", predictions, expected_samples=train)
    assert read_predictions(run_dir / "predictions.jsonl", expected_samples=train) == predictions
    hub.downloads.clear()
    assert evaluate_run(data, run_dir, protocol_ref="protocol") == evaluate(
        train, predictions, split="train"
    )
    assert not hub.downloads


def test_historical_review_with_known_id_and_wrong_hash_is_an_error(tmp_path, checkout, hub):
    root = _local(tmp_path)
    version = upload_dataset(root, _REPO)
    chart = load_dataset(root).groups[0].charts[0]
    bad = replace(_review(chart), image_sha256="1" * 64)
    commit = _commit_reviews(checkout, [bad])
    with pytest.raises(ValueError, match="image checksum"):
        load_experiment_split(
            DataReference(HFRevision(_REPO, version), commit, historical=True),
            split="train",
            checkout=checkout,
        )
