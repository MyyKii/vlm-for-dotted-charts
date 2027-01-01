"""Chart manifests, local PNGs, and immutable Hugging Face dataset commits."""

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from huggingface_hub import CommitOperationAdd, HfApi
from matplotlib.colors import is_color_like
from PIL import Image

from dotted_charts.data.patterns import PATTERN_KINDS, WorkloadChange
from dotted_charts.data.workload import WorkloadCriteria
from dotted_charts.rendering.annotations import _MIN_CLUSTER_POINTS, AnnotationProposal, Box

Split = Literal["train", "validation", "test"]
_SPLITS = {"train", "validation", "test"}
_STANDARD_COLUMNS = {
    "case_id",
    "activity",
    "timestamp",
    "event_id",
    "case:concept:name",
    "concept:name",
    "time:timestamp",
    "identity:id",
}
_MANIFESTS = {"charts.jsonl", "splits.json"}
_DATASET_CARD = "# Dotted charts\n\nClean PNGs, chart proposals and fixed source-group splits.\n"
_REPO_CONFIG = Path(__file__).resolve().parents[3] / "configs/huggingface.json"


@dataclass(frozen=True)
class GenerationProvenance:
    source_ref: str
    source_sha256: str
    source_columns: dict[str, str] | None
    source_timezone: str | None
    load_config_ref: str | None
    git_commit: str
    software: dict[str, str]
    seed: int
    case_ordinals: tuple[int, ...]
    recipe: tuple[dict[str, object], ...]
    window: tuple[str, str] | None
    render: dict[str, object]
    git_dirty: bool | None = None
    case_start_window: tuple[str, str] | None = None
    case_event_window: tuple[str, str] | None = None


@dataclass(frozen=True)
class Chart:
    id: str
    role: Literal["original", "modified", "control"]
    path: str
    width: int
    height: int
    sha256: str
    proposals: tuple[AnnotationProposal, ...]
    rgb_sha256: str


@dataclass(frozen=True)
class ChartGroup:
    pair_id: str | None
    source_group: str
    provenance: GenerationProvenance
    charts: tuple[Chart, ...]


@dataclass(frozen=True)
class HFRevision:
    repo_id: str
    commit: str

    def __post_init__(self) -> None:
        _check_hash(self.commit, 40, "HF commit")
        if not isinstance(self.repo_id, str) or not self.repo_id.strip():
            raise ValueError("An HF dataset repository ID is required")


@dataclass(frozen=True)
class Dataset:
    groups: tuple[ChartGroup, ...]
    splits: dict[str, Split]
    source: Path | HFRevision
    local_files_only: bool = False


def dataset_repo_id(override: str | None = None) -> str:
    repo_id = (
        override
        if override is not None
        else _read_json(_read_file(_REPO_CONFIG), _REPO_CONFIG.name).get("repo_id")
    )
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError(
            "Set repo_id in configs/huggingface.json or pass an explicit repository ID"
        )
    return repo_id


def write_dataset(
    root: Path,
    generated: Iterable[tuple[ChartGroup, tuple[bytes, ...]]],
    *,
    splits: Mapping[str, Split],
) -> None:
    """Write generated charts to a new local directory."""
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as scratch:
        stage = Path(scratch) / "dataset"
        (stage / "images").mkdir(parents=True)
        groups = []
        with (stage / "charts.jsonl").open("w", encoding="utf-8") as records:
            for group, images in generated:
                for chart, png in zip(group.charts, images, strict=True):
                    _check_image_hash(chart, png)
                    with (stage / _image_path(chart)).open("xb") as stream:
                        stream.write(png)
                records.write(_json_line(asdict(group)))
                groups.append(group)
        (stage / "splits.json").write_text(_json_line(dict(splits)), encoding="utf-8")
        (stage / "README.md").write_text(_DATASET_CARD, encoding="utf-8")
        _validate_manifest(Dataset(tuple(groups), dict(splits), root))
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        stage.rename(root)


def load_dataset(root: Path) -> Dataset:
    """Read and validate local chart metadata without opening images."""
    if (root / "images").is_symlink():
        raise ValueError("image directory must not be a symlink")
    return _parse_manifest(
        root, _read_file(root / "charts.jsonl"), _read_file(root / "splits.json")
    )


def _private_head(api: HfApi, repo_id: str) -> HFRevision:
    info = api.repo_info(repo_id, repo_type="dataset")
    if info.private is not True:
        raise ValueError("A private Hugging Face dataset repository is required")
    return HFRevision(repo_id, info.sha)


def _cached_file(api: HfApi, source: HFRevision, name: str, *, local_files_only: bool) -> Path:
    return Path(
        api.hf_hub_download(
            source.repo_id,
            name,
            repo_type="dataset",
            revision=source.commit,
            local_files_only=local_files_only,
        )
    )


def load_hf_dataset(
    repo_id: str, *, revision: str | None = None, local_files_only: bool = False
) -> Dataset:
    """Pin one HF commit and load only the two manifests through the SDK cache."""
    if local_files_only and revision is None:
        raise ValueError("Offline access requires an explicit Hugging Face commit")
    api = HfApi()
    source = _private_head(api, repo_id) if revision is None else HFRevision(repo_id, revision)
    manifests = [
        _cached_file(api, source, name, local_files_only=local_files_only).read_bytes()
        for name in ("charts.jsonl", "splits.json")
    ]
    return _parse_manifest(source, *manifests, local_files_only=local_files_only)


def _parse_manifest(
    source: Path | HFRevision, charts: bytes, splits: bytes, *, local_files_only: bool = False
) -> Dataset:
    dataset = Dataset(
        tuple(_parse_group(row) for row in _read_jsonl(charts, "charts.jsonl")),
        _read_json(splits, "splits.json"),
        source,
        local_files_only,
    )
    _validate_manifest(dataset)
    return dataset


def read_chart_png(dataset: Dataset, chart: Chart) -> bytes:
    """Read the selected PNG and verify its original-byte checksum and dimensions."""
    _, data = _chart_file(dataset, chart)
    _check_png_dimensions(chart, data)
    return data


def _chart_file(dataset: Dataset, chart: Chart) -> tuple[Path, bytes]:
    name = _image_path(chart)
    if isinstance(dataset.source, Path):
        if (dataset.source / "images").is_symlink():
            raise ValueError("image directory must not be a symlink")
        path = dataset.source / name
        data = _read_file(path)
    else:
        path = _cached_file(
            HfApi(), dataset.source, name, local_files_only=dataset.local_files_only
        )
        data = path.read_bytes()
    _check_image_hash(chart, data)
    return path, data


def prepare_chart_image(dataset: Dataset, chart: Chart) -> Path:
    path, data = _chart_file(dataset, chart)
    if isinstance(dataset.source, Path):
        _check_rgb_hash(chart, data)
    return path


def _check_png_dimensions(chart: Chart, data: bytes) -> None:
    try:
        with Image.open(BytesIO(data), formats=("PNG",)) as image:
            if image.size != (chart.width, chart.height):
                raise ValueError(f"invalid PNG dimensions for chart {chart.id}")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"cannot open PNG chart {chart.id}") from error


def upload_dataset(root: Path, repo_id: str) -> str:
    """Append immutable chart groups to one private HF repository in one commit."""
    incoming = load_dataset(root)
    api = HfApi()
    parent = _private_head(api, repo_id)
    files = set(api.list_repo_files(repo_id, repo_type="dataset", revision=parent.commit))
    unexpected = {
        path
        for path in files
        if path not in _MANIFESTS | {"README.md", ".gitattributes"}
        and not path.startswith("images/")
    }
    if unexpected:
        raise ValueError("Unexpected files in the destination dataset")
    images = {path for path in files if path.startswith("images/")}
    if not (files & _MANIFESTS or images):
        existing_groups = ()
        splits = {}
        original_records = b""
    elif _MANIFESTS <= files:
        # Keep published records byte-for-byte, including their original JSON formatting.
        original_records = _cached_file(
            api, parent, "charts.jsonl", local_files_only=False
        ).read_bytes()
        split_bytes = _cached_file(api, parent, "splits.json", local_files_only=False).read_bytes()
        existing = _parse_manifest(parent, original_records, split_bytes)
        existing_groups, splits = existing.groups, dict(existing.splits)
        if images != {chart.path for group in existing_groups for chart in group.charts}:
            raise ValueError("The destination image paths differ from its chart manifest")
    else:
        raise ValueError("The destination contains an incomplete dataset")

    for group, split in incoming.splits.items():
        if splits.setdefault(group, split) != split:
            raise ValueError(f"Conflicting split assignment for source group {group!r}")
    by_id = {chart.id: group for group in existing_groups for chart in group.charts}
    pair_ids = {group.pair_id for group in existing_groups if group.pair_id is not None}
    occupied_paths = {path.casefold() for path in images}
    new_groups = []
    payloads = {}
    for group in incoming.groups:
        previous = by_id.get(group.charts[0].id)
        unchanged = previous is not None and _json_line(asdict(previous)) == _json_line(
            asdict(group)
        )
        if not unchanged and (
            group.pair_id in pair_ids
            or any(
                chart.id in by_id or chart.path.casefold() in occupied_paths
                for chart in group.charts
            )
        ):
            raise ValueError(f"Conflicting existing chart, path or pair: {group.charts[0].id}")
        for chart in group.charts:
            _, data = _chart_file(incoming, chart)
            _check_rgb_hash(chart, data)
            if not unchanged:
                payloads[chart.path] = data
        if not unchanged:
            new_groups.append(group)

    if not new_groups:
        return parent.commit
    check_split_leakage(
        (group, chart, splits[group.source_group])
        for group in (*existing_groups, *new_groups)
        for chart in group.charts
    )
    if original_records and not original_records.endswith(b"\n"):
        original_records += b"\n"
    payloads["charts.jsonl"] = original_records + "".join(
        _json_line(asdict(group)) for group in new_groups
    ).encode("utf-8")
    payloads["splits.json"] = _json_line(splits).encode("utf-8")
    if "README.md" not in files:
        payloads["README.md"] = _DATASET_CARD.encode("utf-8")
    return api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        parent_commit=parent.commit,
        commit_message="Append dotted charts",
        operations=[
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=data)
            for path, data in payloads.items()
        ],
    ).oid


def _validate_manifest(dataset: Dataset) -> None:
    if not dataset.groups:
        raise ValueError("dataset must contain charts")
    for group in dataset.groups:
        _check_id(group.source_group, "source group")
    if dataset.splits.keys() != {group.source_group for group in dataset.groups} or any(
        not isinstance(split, str) or split not in _SPLITS for split in dataset.splits.values()
    ):
        raise ValueError("splits must assign each source group to train, validation or test")
    chart_ids, paths, pairs = set(), set(), set()
    for group in dataset.groups:
        _validate_provenance(group.provenance)
        roles = [chart.role for chart in group.charts]
        if (
            group.pair_id is not None
            and len(roles) == 2
            and "modified" in roles
            and "original" in roles
        ):
            _check_id(group.pair_id, "pair ID")
            if group.pair_id in pairs:
                raise ValueError(f"duplicate pair ID: {group.pair_id}")
            pairs.add(group.pair_id)
            first, second = group.charts
            if (first.width, first.height) != (second.width, second.height):
                raise ValueError(f"different image dimensions in pair {group.pair_id}")
        elif group.pair_id is not None or roles != ["control"]:
            raise ValueError("expected one control or an original/modified pair")

        for chart in group.charts:
            path = _image_path(chart).casefold()
            if chart.id in chart_ids or path in paths:
                raise ValueError(f"duplicate chart ID or image path: {chart.id}")
            chart_ids.add(chart.id)
            paths.add(path)
            if any(type(size) is not int or size <= 0 for size in (chart.width, chart.height)):
                raise ValueError(f"invalid image dimensions for chart {chart.id}")
            _check_hash(chart.sha256, 64, "PNG checksum")
            _check_hash(chart.rgb_sha256, 64, "RGB checksum")
            for proposal in chart.proposals:
                if proposal.kind not in PATTERN_KINDS or proposal.origin not in (
                    "injected",
                    "natural",
                ):
                    raise ValueError(f"invalid proposal for chart {chart.id}")
                if any(
                    issue not in ("clipped", "out_of_view", "insufficient_context")
                    for issue in proposal.issues
                ):
                    raise ValueError(f"invalid proposal issue for chart {chart.id}")
                validate_box(proposal.bbox, chart)

    check_split_leakage(
        (group, chart, dataset.splits[group.source_group])
        for group in dataset.groups
        for chart in group.charts
    )


def check_split_leakage(entries: Iterable[tuple[ChartGroup, Chart, Split]]) -> None:
    group_splits = {}
    pair_splits = {}
    chart_splits = {}
    source_groups = {}
    image_splits = {}
    for group, chart, split in entries:
        if group_splits.setdefault(group.source_group, split) != split:
            raise ValueError(f"source group {group.source_group!r} occurs across splits")
        if group.pair_id is not None and pair_splits.setdefault(group.pair_id, split) != split:
            raise ValueError(f"chart pair {group.pair_id!r} occurs across splits")
        if chart_splits.setdefault(chart.id, split) != split:
            raise ValueError(f"chart {chart.id!r} occurs across splits")
        for source in (
            ("hash", group.provenance.source_sha256),
            ("ref", group.provenance.source_ref),
        ):
            if source_groups.setdefault(source, group.source_group) != group.source_group:
                raise ValueError("the same source is assigned to different source groups")
        for kind, digest in (("PNG", chart.sha256), ("RGB", chart.rgb_sha256)):
            previous_split, previous_id = image_splits.setdefault((kind, digest), (split, chart.id))
            if previous_split != split:
                raise ValueError(
                    f"identical {kind} images across splits: {previous_id} and {chart.id}"
                )


def rgb_hash(data: bytes, chart_id: str, width: int, height: int) -> str:
    try:
        with Image.open(BytesIO(data), formats=("PNG",)) as image:
            if image.size != (width, height):
                raise ValueError(f"invalid PNG dimensions for chart {chart_id}")
            digest = sha256(f"{width}x{height}:".encode())
            digest.update(image.convert("RGB").tobytes())
            return digest.hexdigest()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"cannot decode PNG chart {chart_id}") from error


def _check_rgb_hash(chart: Chart, data: bytes) -> None:
    if rgb_hash(data, chart.id, chart.width, chart.height) != chart.rgb_sha256:
        raise ValueError(f"RGB checksum mismatch for chart {chart.id}")


def _check_image_hash(chart: Chart, data: bytes) -> None:
    if sha256(data).hexdigest() != chart.sha256:
        raise ValueError(f"image checksum mismatch for chart {chart.id}")


def _validate_provenance(provenance: GenerationProvenance) -> None:
    _check_id(provenance.source_ref, "source reference")
    _check_hash(provenance.source_sha256, 64, "source checksum")
    _check_hash(provenance.git_commit, 40, "code commit")
    if provenance.git_dirty is not None and type(provenance.git_dirty) is not bool:
        raise ValueError("invalid Git working tree status in provenance")
    if provenance.load_config_ref is not None:
        _check_id(provenance.load_config_ref, "load configuration reference")
        if provenance.source_columns is not None:
            raise ValueError("referenced load configurations do not publish column names")
    else:
        columns = provenance.source_columns
        required = {"case_id", "activity", "timestamp"}
        if (
            not isinstance(columns, dict)
            or not required <= columns.keys() <= required | {"event_id"}
            or any(
                not isinstance(value, str) or value not in _STANDARD_COLUMNS
                for value in columns.values()
            )
        ):
            raise ValueError("custom source columns require an approved load_config_ref")
    if provenance.source_timezone is not None:
        try:
            ZoneInfo(provenance.source_timezone)
        except (TypeError, ValueError, ZoneInfoNotFoundError) as error:
            raise ValueError("invalid source timezone in provenance") from error
    software = provenance.software
    if (
        not isinstance(software, dict)
        or "python" not in software
        or software.keys()
        - {"python", "pandas", "pm4py", "lxml", "numpy", "matplotlib", "pillow", "scipy"}
        or any(
            not isinstance(value, str) or re.fullmatch(r"[0-9][A-Za-z0-9_.+!-]*", value) is None
            for value in software.values()
        )
    ):
        raise ValueError("invalid software versions in provenance")
    if type(provenance.seed) is not int or provenance.seed < 0:
        raise ValueError("generation seed must be a non-negative integer")
    ordinals = provenance.case_ordinals
    if (
        not ordinals
        or any(type(index) is not int or index < 0 for index in ordinals)
        or len(set(ordinals)) != len(ordinals)
    ):
        raise ValueError("case ordinals must be distinct non-negative integers")
    for field in ("window", "case_start_window", "case_event_window"):
        window = getattr(provenance, field)
        if window is not None:
            _validate_utc_window(window, field)

    render = provenance.render
    if not isinstance(render, dict) or render.keys() - {
        "natural_outlier_min_distance_ratio",
        "natural_outlier_min_plot_fraction",
        "workload",
    } != {
        "marker_diameter_pt",
        "alpha",
        "palette",
        "natural_gaps",
        "natural_gap_min",
    }:
        raise ValueError("invalid render settings in generation provenance")
    size, alpha, palette = (render[key] for key in ("marker_diameter_pt", "alpha", "palette"))
    if (
        type(size) not in (int, float)
        or not isfinite(size)
        or size <= 0
        or type(alpha) not in (int, float)
        or not 0 < alpha <= 1
        or palette is not None
        and (
            not isinstance(palette, list)
            or not all(isinstance(color, str) and is_color_like(color) for color in palette)
        )
    ):
        raise ValueError("invalid render style in generation provenance")
    threshold = render["natural_gap_min"]
    if type(render["natural_gaps"]) is not bool or (
        _duration(threshold) <= pd.Timedelta(0) if render["natural_gaps"] else threshold is not None
    ):
        raise ValueError("invalid natural gap settings in generation provenance")
    if "natural_outlier_min_distance_ratio" in render:
        ratio = render["natural_outlier_min_distance_ratio"]
        if type(ratio) not in (int, float) or not isfinite(ratio) or ratio <= 1:
            raise ValueError("invalid natural outlier threshold in generation provenance")
    if "natural_outlier_min_plot_fraction" in render:
        fraction = render["natural_outlier_min_plot_fraction"]
        if "natural_outlier_min_distance_ratio" not in render or not (
            type(fraction) in (int, float) and 0 < fraction <= 1
        ):
            raise ValueError("invalid natural outlier plot fraction in generation provenance")
    workload_steps = [
        step
        for step in provenance.recipe
        if isinstance(step, dict) and step.get("kind") == "workload_change"
    ]
    if "workload" in render:
        settings = render["workload"]
        if (
            not isinstance(settings, dict)
            or settings.keys() != set(asdict(WorkloadCriteria())) | {"natural"}
            or type(settings["natural"]) is not bool
            or not (settings["natural"] or workload_steps)
        ):
            raise ValueError("invalid workload settings in generation provenance")
        criteria = WorkloadCriteria(
            **{key: value for key, value in settings.items() if key != "natural"}
        )
    elif workload_steps:
        raise ValueError("missing workload settings in generation provenance")
    if workload_steps:
        if len(workload_steps) != len(provenance.recipe):
            raise ValueError("workload_change requires a separate recipe")
        for step in workload_steps:
            _validate_workload_step(step, len(ordinals), criteria.window_size)
    else:
        for step in provenance.recipe:
            _validate_step(step)


def _validate_workload_step(step: dict, case_count: int, size: int) -> None:
    if step.keys() != {
        "kind",
        "direction",
        "start_index",
        "end_index",
        "rate_factor",
        "timestamp_unit",
        "transition_rates",
        "moved_count",
    }:
        raise ValueError("invalid effective workload recipe fields")
    workload = WorkloadChange(
        **{
            field: step[field]
            for field in (
                "direction",
                "start_index",
                "end_index",
                "rate_factor",
            )
        }
    )
    start, end = workload.start_index, workload.end_index
    if (
        start is None
        or not size <= start <= case_count - size
        or end is not None
        and not start + size <= end <= case_count - size
        or workload.rate_factor is None
        or step["timestamp_unit"] not in ("s", "ms", "us", "ns")
        or type(step["moved_count"]) is not int
        or step["moved_count"] <= 0
    ):
        raise ValueError("invalid effective workload positions, factor, unit or moved count")
    rates = step["transition_rates"]
    if (
        not isinstance(rates, list)
        or len(rates) != (1 if end is None else 2)
        or any(
            pair is not None
            and (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(
                    type(rate) not in (int, float) or not isfinite(rate) or rate <= 0
                    for rate in pair
                )
            )
            for pair in rates
        )
    ):
        raise ValueError("invalid effective workload transition rates")


def _validate_step(step: dict) -> None:
    if not isinstance(step, dict):
        raise ValueError("invalid effective recipe entry")
    kind = step.get("kind")
    moved = step.get("moved_count")
    if type(moved) is not int or moved <= 0:
        raise ValueError("invalid effective moved count")
    common = {"kind", "moved_count"}
    optional = {"injection_window"}
    position = None
    if kind == "temporal_gap":
        fields = common | {"duration", "cutoff", "cutoff_unit"}
        position = "cutoff"
    elif kind == "batching":
        fields = common | {"size", "min_size", "jitter", "center", "center_unit"}
        optional.add("max_shift")
        position = "center"
    elif kind == "cluster":
        fields = common | {"moves", "target_unit"}
        optional = {"min_points", "min_cases"}
    elif kind == "outlier":
        fields = common | {
            "min_distance_ratio",
            "offset",
            "event_row",
            "target",
            "target_unit",
            "placement",
        }
        position = "target"
    else:
        raise ValueError("invalid effective recipe kind")
    if not fields <= step.keys() <= fields | optional:
        raise ValueError("invalid effective recipe fields")

    if kind == "temporal_gap" and _duration(step["duration"]) <= pd.Timedelta(0):
        raise ValueError(f"invalid effective {kind} duration")
    if "max_shift" in step and _duration(step["max_shift"]) <= pd.Timedelta(0):
        raise ValueError("invalid effective max_shift")
    if kind == "batching":
        minimum, size = step["min_size"], step["size"]
        if type(minimum) is not int or type(size) is not int or not 2 <= minimum <= moved <= size:
            raise ValueError("invalid effective batch sizes")
        if _duration(step["jitter"]) < pd.Timedelta(0):
            raise ValueError("invalid effective batch jitter")
    elif kind == "cluster":
        moves, unit = step["moves"], step["target_unit"]
        for field in ("min_points", "min_cases"):
            if field in step and (type(step[field]) is not int or not 1 <= step[field] <= moved):
                raise ValueError(f"invalid effective cluster {field}")
        if (
            not isinstance(moves, list)
            or moved != len(moves)
            or moved < _MIN_CLUSTER_POINTS
            or unit not in ("s", "ms", "us", "ns")
        ):
            raise ValueError("invalid effective cluster moves or target unit")
        rows = set()
        for move in moves:
            if not isinstance(move, dict) or move.keys() != {"event_row", "target"}:
                raise ValueError("invalid effective cluster move")
            row = move["event_row"]
            if type(row) is not int or row < 0 or row in rows:
                raise ValueError("invalid or duplicate cluster event row")
            rows.add(row)
            _utc_time(move["target"]).as_unit(unit, round_ok=False)
    elif kind == "outlier":
        ratio = step["min_distance_ratio"]
        if (
            moved != 1
            or type(step["event_row"]) is not int
            or step["event_row"] < 0
            or type(ratio) not in (int, float)
            or not isfinite(ratio)
            or ratio <= 1
            or _duration(step["offset"]) <= pd.Timedelta(0)
            or step["placement"] not in ("internal", "fallback")
        ):
            raise ValueError("invalid effective outlier parameters, placement or event row")

    window = (
        _validate_utc_window(step["injection_window"], "injection_window")
        if "injection_window" in step
        else None
    )
    if position is not None:
        stamp = _utc_time(step[position]).as_unit(step[f"{position}_unit"], round_ok=False)
        if window is not None and not window[0] <= stamp < window[1]:
            raise ValueError(f"effective {kind} {position} must be within injection_window")


def _validate_utc_window(window: object, field: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    if not isinstance(window, (list, tuple)) or len(window) != 2:
        raise ValueError(f"{field} must contain two increasing UTC timestamps")
    start, end = map(_utc_time, window)
    if start >= end:
        raise ValueError(f"{field} must contain two increasing UTC timestamps")
    return start, end


def _utc_time(value: object) -> pd.Timestamp:
    if isinstance(value, str):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None and stamp.utcoffset() == pd.Timedelta(0):
            return stamp
    raise ValueError("generation times must be UTC timestamp strings")


def _duration(value: object) -> pd.Timedelta:
    if isinstance(value, str):
        duration = pd.Timedelta(value)
        if not pd.isna(duration):
            return duration
    raise ValueError("invalid duration in generation provenance")


def validate_box(box: Box | None, chart: Chart) -> None:
    if (
        isinstance(box, (tuple, list))
        and len(box) == 4
        and all(type(value) is int for value in box)
    ):
        x1, y1, x2, y2 = box
        if 0 <= x1 < x2 <= chart.width and 0 <= y1 < y2 <= chart.height:
            return
    raise ValueError(f"invalid XYXY box for chart {chart.id}")


def _image_path(chart: Chart) -> str:
    _check_id(chart.id, "chart ID")
    if chart.path != f"images/{chart.id}.png":
        raise ValueError(f"invalid relative image path for chart {chart.id}")
    return chart.path


def _check_id(value: str, field: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value) is None:
        raise ValueError(f"invalid {field}")


def _check_hash(value: str, length: int, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != length
        or re.fullmatch(r"[0-9a-f]+", value) is None
    ):
        raise ValueError(f"invalid {field}")


def _read_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular dataset file: {path.name}")
    return path.read_bytes()


def _json_line(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in dataset JSON")
    return result


def _read_json(data: bytes, name: str) -> dict:
    value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {name}")
    return value


def _read_jsonl(data: bytes, name: str) -> Iterable[dict]:
    with BytesIO(data) as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_keys)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as error:
                raise ValueError(f"invalid {name} line {number}: {error}") from error
            yield row


def _parse_group(row: dict) -> ChartGroup:
    try:
        provenance = row["provenance"]
        provenance["case_ordinals"] = tuple(provenance["case_ordinals"])
        provenance["recipe"] = tuple(provenance["recipe"])
        for field in ("window", "case_start_window", "case_event_window"):
            if isinstance(provenance.get(field), list):
                provenance[field] = tuple(provenance[field])
        charts = []
        for chart in row["charts"]:
            proposals = tuple(
                AnnotationProposal(
                    **{
                        **proposal,
                        "bbox": tuple(proposal["bbox"]) if proposal["bbox"] is not None else None,
                        "issues": tuple(proposal["issues"]),
                    }
                )
                for proposal in chart["proposals"]
            )
            charts.append(Chart(**{**chart, "proposals": proposals}))
        return ChartGroup(
            **{**row, "provenance": GenerationProvenance(**provenance), "charts": tuple(charts)}
        )
    except (KeyError, TypeError) as error:
        raise ValueError("invalid chart group record") from error
