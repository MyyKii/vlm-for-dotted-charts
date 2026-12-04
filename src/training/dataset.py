"""Load reviewed annotations and their original chart images."""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

from PIL import Image

Box = tuple[float, float, float, float]
Size = tuple[int, int]
Split = Literal["train", "validation", "selection", "test"]
DATASET_SCHEMA_VERSION = 2
SPLITS = ("train", "validation", "selection", "test")
LABELS = ("temporal_gap", "batching")
VISIBILITIES = ("visible", "partial", "ambiguous", "not_visible")


def checked_box(value: object, size: Size, field: str = "bbox_xyxy") -> Box:
    """Validate an xyxy box against the continuous edges of an image."""
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 4
        or any(type(coordinate) not in (int, float) for coordinate in value)
    ):
        raise ValueError(f"{field} requires four numeric xyxy coordinates")
    x1, y1, x2, y2 = value
    if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
        raise ValueError(f"{field} must have positive area within image dimensions {size}")
    return float(x1), float(y1), float(x2), float(y2)


@dataclass(frozen=True)
class Instance:
    instance_id: str
    label: str
    visibility: str
    bbox_xyxy: Box | None
    evidence: str | None


@dataclass(frozen=True)
class Sample:
    sample_id: str
    chart_id: str
    split_group_id: str
    split: Split
    image_path: Path
    rendering_path: Path
    size: Size
    image_sha256: str
    review_status: str
    instances: tuple[Instance, ...]

    @property
    def eligible(self) -> bool:
        return self.review_status == "verified" and all(
            item.visibility in ("visible", "not_visible") for item in self.instances
        )

    @property
    def targets(self) -> tuple[Instance, ...]:
        return tuple(item for item in self.instances if item.visibility == "visible")

    def load_image(self) -> Image.Image:
        """Read an independent RGB image. Labels and rendering provenance stay separate."""
        with Image.open(self.image_path) as image:
            return image.convert("RGB")


@dataclass(frozen=True)
class ChartDataset:
    root: Path
    dataset_version: str
    annotation_policy_version: str
    manifest_sha256: str
    samples: tuple[Sample, ...]

    def select(self, split: Split, sample_ids: Sequence[str] | None = None) -> tuple[Sample, ...]:
        """Select eligible records in manifest order or the supplied subset order."""
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}")
        eligible = {s.sample_id: s for s in self.samples if s.split == split and s.eligible}
        if sample_ids is None:
            selected = tuple(eligible.values())
        else:
            if isinstance(sample_ids, str) or len(set(sample_ids)) != len(sample_ids):
                raise ValueError("sample_ids must be a sequence of unique IDs")
            missing = set(sample_ids) - eligible.keys()
            if missing:
                raise ValueError(f"Unknown or ineligible sample IDs for {split}: {sorted(missing)}")
            selected = tuple(eligible[sample_id] for sample_id in sample_ids)
        if not selected:
            raise ValueError(f"No eligible samples selected from {split}")
        return selected


def _id(value: object, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def _object(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _root_path(root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{field} requires a path relative to the dataset root")
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid {field} reference {value!r}")
    return path


def _instances(value: object, size: Size) -> tuple[Instance, ...]:
    if not isinstance(value, list):
        raise ValueError("instances must be a list")
    instances = []
    ids = set()
    for item in value:
        row = _object(item, "instance")
        instance_id = _id(row.get("instance_id"), "instance_id")
        label, visibility = row.get("label"), row.get("visibility")
        if instance_id in ids or label not in LABELS or visibility not in VISIBILITIES:
            raise ValueError(f"Duplicate ID or unsupported label or visibility for {instance_id}")
        ids.add(instance_id)
        box = row.get("bbox_xyxy")
        evidence = row.get("evidence")
        if evidence is not None and (not isinstance(evidence, str) or not evidence.strip()):
            raise ValueError(f"Evidence for {instance_id} must be nonempty text")
        if visibility == "visible" and (box is None or evidence is None):
            raise ValueError(f"Visible instance {instance_id} requires a box and evidence")
        instances.append(
            Instance(
                instance_id,
                label,
                visibility,
                checked_box(box, size) if box is not None else None,
                evidence,
            )
        )
    return tuple(instances)


def _rendering(path: Path) -> dict:
    record = _object(json.loads(path.read_text(encoding="utf-8")), "rendering.json")
    if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError(f"Unsupported rendering schema in {path}")
    return record


def _load_sample(
    record: dict, root: Path, groups: dict, *, hash_pixels: bool
) -> tuple[Sample, str | None, list[str]]:
    sample_id = _id(record.get("sample_id"), "sample_id")
    chart_id = _id(record.get("chart_id"), "chart_id")
    group = record.get("split_group_id")
    if not isinstance(group, str) or group not in groups:
        raise ValueError(f"No split assignment for {group!r}")
    status = record.get("review_status")
    if status not in ("pending", "verified"):
        raise ValueError(f"Invalid review_status for {sample_id}")
    size = (record.get("width_px"), record.get("height_px"))
    if any(type(n) is not int or n <= 0 for n in size):
        raise ValueError(f"Invalid image dimensions for {sample_id}")

    image_path = _root_path(root, record.get("image_path"), "image_path")
    rendering_path = _root_path(root, record.get("rendering_path"), "rendering_path")
    rendering = _rendering(rendering_path)
    if rendering.get("chart_id") != chart_id or rendering.get("split_group_id") != group:
        raise ValueError(f"Rendering chart_id or split_group_id differs for {sample_id}")
    geometry = _object(rendering.get("geometry"), "rendering geometry")
    if (geometry.get("width_px"), geometry.get("height_px")) != size:
        raise ValueError(f"Rendering dimensions differ for {sample_id}")

    data = image_path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if rendering.get("image_sha256") != sha256:
        raise ValueError(f"PNG hash differs from rendering.json for {sample_id}")
    if record.get("image_sha256") != sha256:
        raise ValueError(f"PNG hash differs from the dataset image_sha256 for {sample_id}")
    pixels = None
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or image.size != size:
            raise ValueError(f"Expected a PNG of size {size} for {sample_id}")
        if hash_pixels:
            pixels = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        else:
            image.load()

    source = _object(rendering.get("source_variant", {}), "source_variant")
    fingerprints = [source[key] for key in ("source_sha256", "processed_sha256") if source.get(key)]
    if any(not isinstance(value, str) for value in fingerprints):
        raise ValueError(f"Invalid source fingerprints for {sample_id}")
    sample = Sample(
        sample_id,
        chart_id,
        group,
        groups[group],
        image_path,
        rendering_path,
        size,
        sha256,
        status,
        _instances(record.get("instances"), size),
    )
    return sample, pixels, fingerprints


def load_dataset(path: Path | str, *, root: Path | str = ".") -> ChartDataset:
    """Validate dataset v2, bound PNGs, and process/image split isolation."""
    root = Path(root).resolve()
    data = Path(path).read_bytes()
    manifest = _object(json.loads(data), "dataset manifest")
    schema = manifest.get("schema_version")
    if type(schema) is int and schema == 1:
        raise ValueError(
            "Dataset schema v1: use draft_dataset() with the existing chart exports to create "
            "a v2 manifest, then review each annotation against its bound PNG before verifying it"
        )
    if type(schema) is not int or schema != DATASET_SCHEMA_VERSION:
        raise ValueError("Unsupported dataset schema_version")
    version = _id(manifest.get("dataset_version"), "dataset_version")
    policy = _id(manifest.get("annotation_policy_version"), "annotation_policy_version")
    groups = _object(manifest.get("split_groups"), "split_groups")
    for group, split in groups.items():
        if not group.strip() or split not in SPLITS:
            raise ValueError(f"Invalid split assignment for {group!r}")
    hash_pixels = len(set(groups.values())) > 1
    records = manifest.get("samples")
    if not isinstance(records, list) or not records:
        raise ValueError("samples must be a nonempty list")

    samples = []
    sample_ids, chart_ids = set(), set()
    images, source_splits = {}, {}
    for row in records:
        sample, pixels, fingerprints = _load_sample(
            _object(row, "sample"), root, groups, hash_pixels=hash_pixels
        )
        if sample.sample_id in sample_ids or sample.chart_id in chart_ids:
            raise ValueError(f"Duplicate sample_id or chart_id for {sample.sample_id}")
        image_key = (sample.size, pixels)
        if pixels is not None and images.setdefault(image_key, sample.split) != sample.split:
            raise ValueError(f"Duplicate chart image across splits for {sample.sample_id}")
        if any(source_splits.setdefault(key, sample.split) != sample.split for key in fingerprints):
            raise ValueError(f"Shared source crosses splits for {sample.sample_id}")
        sample_ids.add(sample.sample_id)
        chart_ids.add(sample.chart_id)
        samples.append(sample)
    return ChartDataset(root, version, policy, hashlib.sha256(data).hexdigest(), tuple(samples))


def draft_dataset(
    chart_dirs: Sequence[Path],
    split_groups: dict[str, Split],
    *,
    root: Path | str = ".",
    dataset_version: str,
    annotation_policy_version: str,
) -> dict:
    """Reference explicit renderer exports as pending review, with empty instance lists."""
    root = Path(root).resolve()
    samples = []
    for directory in chart_dirs:
        directory = directory.resolve()
        rendering = _rendering(directory / "rendering.json")
        geometry = rendering["geometry"]
        samples.append(
            {
                "sample_id": rendering["chart_id"],
                "chart_id": rendering["chart_id"],
                "split_group_id": rendering["split_group_id"],
                "image_path": (directory / "chart.png").relative_to(root).as_posix(),
                "rendering_path": (directory / "rendering.json").relative_to(root).as_posix(),
                "image_sha256": rendering["image_sha256"],
                "width_px": geometry["width_px"],
                "height_px": geometry["height_px"],
                "review_status": "pending",
                "instances": [],
            }
        )
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "annotation_policy_version": annotation_policy_version,
        "split_groups": split_groups,
        "samples": samples,
    }
