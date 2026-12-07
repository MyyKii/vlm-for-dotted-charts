"""Load reviewed annotations and their original chart images."""

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

from PIL import Image

Box = tuple[float, float, float, float]
Size = tuple[int, int]
Split = Literal["train", "validation", "selection", "test"]
DATASET_SCHEMA_VERSION = 2
TARGET_POLICY_VERSION = "confirmed-boxes-hard-negatives-v2"
SPLITS = ("train", "validation", "selection", "test")
LABELS = ("temporal_gap", "batching")
VISIBILITIES = ("visible", "partial", "rejected", "hard_negative")


def split_targets(train_charts: int) -> dict[Split, int]:
    """Plan 80/10/10 chart counts from the requested training count."""
    if type(train_charts) is not int or train_charts < 1:
        raise ValueError("target_train_charts must be a positive integer")
    held_out = (train_charts + 2) // 4
    return {"train": train_charts, "validation": (held_out + 1) // 2, "test": held_out // 2}


def split_overview(
    rows: Iterable[tuple[Split, bool, bool]], target_train_charts: int | None = None
) -> str:
    """Show target, present, reviewed, and fully resolved chart counts per split."""
    targets = {} if target_train_charts is None else split_targets(target_train_charts)
    counts = {split: [0, 0, 0] for split in SPLITS}
    for split, reviewed, usable in rows:
        count = counts[split]
        count[0] += 1
        count[1] += reviewed
        count[2] += usable
    return "\n".join(
        [
            f"{'Split':<12} {'Target':>8} {'Present':>8} {'Reviewed':>8} {'Usable':>8}",
            *(
                f"{split:<12} {targets.get(split, '-'):>8} {present:>8} {reviewed:>8} {usable:>8}"
                for split, (present, reviewed, usable) in counts.items()
                if present or split in targets
            ),
        ]
    )


def instance_is_unresolved(visibility: str | None, box: Sequence[float] | None) -> bool:
    """Identify legacy annotations that need another review."""
    return visibility == "ambiguous" or (visibility == "partial" and box is None)


def canonical_visibility(visibility: str | None) -> str | None:
    """Read the legacy rejection name as the current decision."""
    return "rejected" if visibility == "not_visible" else visibility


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
    def is_resolved(self) -> bool:
        return self.review_status == "verified" and not self.unresolved_instances

    @property
    def targets(self) -> tuple[Instance, ...]:
        return tuple(
            item
            for item in self.instances
            if item.visibility in ("visible", "partial") and item.bbox_xyxy is not None
        )

    @property
    def hard_negatives(self) -> tuple[Instance, ...]:
        """Return the reviewed, class-specific negative regions."""
        return tuple(item for item in self.instances if item.visibility == "hard_negative")

    @property
    def unresolved_instances(self) -> tuple[Instance, ...]:
        return tuple(
            item
            for item in self.instances
            if instance_is_unresolved(item.visibility, item.bbox_xyxy)
        )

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
    target_train_charts: int | None = None

    def select(
        self,
        split: Split,
        sample_ids: Sequence[str] | None = None,
        *,
        allow_unresolved: bool = False,
    ) -> tuple[Sample, ...]:
        """Select verified records in manifest or subset order, with resolved targets by default."""
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}")
        eligible = {
            s.sample_id: s
            for s in self.samples
            if s.split == split
            and (s.review_status == "verified" if allow_unresolved else s.is_resolved)
        }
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


def validate_id(value: object, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def _object(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _read_split_groups(value: object) -> dict[str, Split]:
    groups = _object(value, "split_groups")
    for group, split in groups.items():
        if not group.strip() or split not in SPLITS:
            raise ValueError(f"Invalid split assignment for {group!r}")
    return groups


def read_cohort_plan(path: Path) -> tuple[dict[str, Split], int]:
    """Read the chart target and group assignments shared by generation and review."""
    plan = _object(json.loads(path.read_bytes()), "cohort plan")
    groups = _read_split_groups(plan.get("split_groups"))
    target = plan.get("target_train_charts")
    if not split_targets(target).keys() <= set(groups.values()):
        raise ValueError(
            "A cohort plan needs separate source groups for train, validation, and test"
        )
    return groups, target


def _resolve_dataset_file(root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{field} requires a path relative to the dataset root")
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid {field} reference {value!r}")
    return path


def _parse_instances(value: object, size: Size, *, allow_legacy: bool) -> tuple[Instance, ...]:
    if not isinstance(value, list):
        raise ValueError("instances must be a list")
    instances = []
    ids = set()
    for item in value:
        row = _object(item, "instance")
        instance_id = validate_id(row.get("instance_id"), "instance_id")
        label, visibility = row.get("label"), row.get("visibility")
        if allow_legacy:
            visibility = canonical_visibility(visibility)
        # Old uncertain annotations stay unresolved until reviewed again.
        legacy_uncertain = allow_legacy and instance_is_unresolved(visibility, row.get("bbox_xyxy"))
        if (
            instance_id in ids
            or label not in LABELS
            or (visibility not in VISIBILITIES and not legacy_uncertain)
        ):
            raise ValueError(f"Duplicate ID or unsupported label or visibility for {instance_id}")
        ids.add(instance_id)
        box = None if visibility == "rejected" else row.get("bbox_xyxy")
        if (
            visibility in ("visible", "partial", "hard_negative")
            and box is None
            and not legacy_uncertain
        ):
            raise ValueError(f"{visibility} instance {instance_id} requires a box")
        box = checked_box(box, size) if box is not None else None
        instances.append(Instance(instance_id, label, visibility, box))
    return tuple(instances)


def load_rendering(path: Path) -> dict:
    """Read a supported rendering sidecar."""
    record = _object(json.loads(path.read_text(encoding="utf-8")), "rendering.json")
    if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError(f"Unsupported rendering schema in {path}")
    return record


def validate_sample(
    record: object,
    root: Path,
    groups: dict,
    *,
    hash_pixels: bool = False,
    rendering: dict | None = None,
    allow_legacy: bool = True,
) -> tuple[Sample, str | None, list[str]]:
    """Validate one manifest row and its PNG and return split-isolation keys."""
    record = _object(record, "sample")
    sample_id = validate_id(record.get("sample_id"), "sample_id")
    chart_id = validate_id(record.get("chart_id"), "chart_id")
    group = record.get("split_group_id")
    if not isinstance(group, str) or group not in groups:
        raise ValueError(f"No split assignment for {group!r}")
    status = record.get("review_status")
    if status not in ("pending", "verified"):
        raise ValueError(f"Invalid review_status for {sample_id}")
    if "proposals" in record and (
        status != "pending"
        or record.get("instances") != []
        or not isinstance(record["proposals"], list)
    ):
        raise ValueError(
            f"Draft proposals for {sample_id} require pending review and empty instances"
        )
    size = (record.get("width_px"), record.get("height_px"))
    if any(type(n) is not int or n <= 0 for n in size):
        raise ValueError(f"Invalid image dimensions for {sample_id}")

    image_path = _resolve_dataset_file(root, record.get("image_path"), "image_path")
    rendering_path = _resolve_dataset_file(root, record.get("rendering_path"), "rendering_path")
    if rendering is None:
        rendering = load_rendering(rendering_path)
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
        _parse_instances(record.get("instances"), size, allow_legacy=allow_legacy),
    )
    return sample, pixels, fingerprints


def parse_manifest(data: bytes) -> dict:
    """Validate the dataset v2 header before checking individual sample files."""
    manifest = _object(json.loads(data), "dataset manifest")
    schema = manifest.get("schema_version")
    if type(schema) is int and schema == 1:
        raise ValueError(
            "Dataset schema v1: use draft_dataset() with the existing chart exports to create "
            "a v2 manifest, then review each annotation against its bound PNG before verifying it"
        )
    if type(schema) is not int or schema != DATASET_SCHEMA_VERSION:
        raise ValueError("Unsupported dataset schema_version")
    validate_id(manifest.get("dataset_version"), "dataset_version")
    validate_id(manifest.get("annotation_policy_version"), "annotation_policy_version")
    _read_split_groups(manifest.get("split_groups"))
    target = manifest.get("target_train_charts")
    if target is not None:
        split_targets(target)
    if not isinstance(manifest.get("samples"), list) or not manifest["samples"]:
        raise ValueError("samples must be a nonempty list")
    return manifest


def load_dataset(path: Path | str, *, root: Path | str = ".") -> ChartDataset:
    """Validate dataset v2, bound PNGs, and process/image split isolation."""
    root = Path(root).resolve()
    data = Path(path).read_bytes()
    manifest = parse_manifest(data)
    groups = manifest["split_groups"]
    hash_pixels = len(set(groups.values())) > 1

    samples = []
    sample_ids, chart_ids = set(), set()
    images, source_splits = {}, {}
    for row in manifest["samples"]:
        sample, pixels, fingerprints = validate_sample(row, root, groups, hash_pixels=hash_pixels)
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
    return ChartDataset(
        root,
        manifest["dataset_version"],
        manifest["annotation_policy_version"],
        hashlib.sha256(data).hexdigest(),
        tuple(samples),
        manifest.get("target_train_charts"),
    )
