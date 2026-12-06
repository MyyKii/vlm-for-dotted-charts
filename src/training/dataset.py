"""Load reviewed annotations and their original chart images."""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from PIL import Image

Box = tuple[float, float, float, float]
Size = tuple[int, int]
Split = Literal["train", "validation", "selection", "test"]
DATASET_SCHEMA_VERSION = 2
TARGET_POLICY_VERSION = "confirmed-boxes-v1"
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
        return self.review_status == "verified" and not self.unresolved_instances

    @property
    def targets(self) -> tuple[Instance, ...]:
        return tuple(
            item
            for item in self.instances
            if item.visibility in ("visible", "partial") and item.bbox_xyxy is not None
        )

    @property
    def unresolved_instances(self) -> tuple[Instance, ...]:
        return tuple(
            item
            for item in self.instances
            if item.visibility == "ambiguous"
            or (item.visibility == "partial" and item.bbox_xyxy is None)
        )

    @property
    def review_summary(self) -> str:
        """Describe the saved review and its use in this split."""
        if self.review_status != "verified":
            return "Review pending"
        resolved = self.eligible
        if self.split == "train":
            if resolved:
                return "Review saved · eligible for DINOv3 and QLoRA training"
            return (
                "Review saved · eligible for DINOv3 training · unresolved for QLoRA and evaluation"
            )
        return "Review saved · " + (
            "eligible for evaluation" if resolved else "unresolved for evaluation"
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
            and s.review_status == "verified"
            and (allow_unresolved or s.eligible)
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
        if visibility == "visible" and box is None:
            raise ValueError(f"Visible instance {instance_id} requires a box")
        box = checked_box(box, size) if box is not None else None
        instances.append(Instance(instance_id, label, visibility, box))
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
    include_proposals: bool = False,
) -> dict:
    """Reference renderer exports as pending review, optionally with draft proposals."""
    root = Path(root).resolve()
    if include_proposals:
        from rendering.proposals import chart_proposals
        from rendering.views import load_chart_inputs

        load_inputs = lru_cache(maxsize=1)(partial(load_chart_inputs, source_root=root))
    samples = []
    for directory in chart_dirs:
        directory = directory.resolve()
        rendering = _rendering(directory / "rendering.json")
        geometry = rendering["geometry"]
        sample = {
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
        if include_proposals:
            _load_sample(sample, root, split_groups, hash_pixels=False)
            sample["proposals"] = chart_proposals(rendering, load_inputs)
        samples.append(sample)
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "annotation_policy_version": annotation_policy_version,
        "split_groups": split_groups,
        "samples": samples,
    }


def open_or_create_draft(
    path: Path,
    chart_dirs: Sequence[Path],
    split_groups: dict[str, Split],
    *,
    root: Path | str = ".",
    annotation_policy_version: str,
) -> dict:
    """Open the saved review draft, or publish a complete new draft exclusively."""
    if not path.exists():
        if not chart_dirs:
            raise ValueError(f"No draft at {path}. Set chart_dirs to create one.")
        draft = draft_dataset(
            chart_dirs,
            split_groups,
            root=root,
            dataset_version=path.parent.name,
            annotation_policy_version=annotation_policy_version,
            include_proposals=True,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".draft-", dir=path.parent) as directory:
            staged = Path(directory) / path.name
            staged.write_text(json.dumps(draft, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            try:
                path.hardlink_to(staged)
            except FileExistsError:
                # Another reviewer created the draft while this one was being prepared.
                pass
    return json.loads(path.read_bytes())


def _draft_index(draft: dict, sample_id: str) -> int:
    matches = [index for index, row in enumerate(draft["samples"]) if row["sample_id"] == sample_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one draft entry for {sample_id!r}")
    return matches[0]


def prepare_review(
    draft: dict, sample_id: str, *, root: Path | str = "."
) -> tuple[Sample, list[dict]]:
    """Validate the selected PNG and copy its proposed labels and boxes into editable rows."""
    row = draft["samples"][_draft_index(draft, sample_id)]
    sample, _, _ = _load_sample(row, Path(root).resolve(), draft["split_groups"], hash_pixels=False)
    review = []
    for proposal in row.get("proposals", []):
        label = proposal["label"]
        if label not in LABELS:
            raise ValueError(f"Unsupported proposal label {label!r}")
        candidate = proposal["bbox_xyxy"]
        review.append(
            {
                "instance_id": _id(proposal["proposal_id"], "proposal_id"),
                "label": label,
                "visibility": None,
                "bbox_xyxy": list(checked_box(candidate, sample.size))
                if candidate is not None
                else None,
            }
        )
    return sample, review


def _pending_manifest(manifest: dict) -> dict:
    return manifest | {
        "samples": [
            {key: value for key, value in row.items() if key != "proposals"}
            | {"instances": [], "review_status": "pending"}
            for row in manifest["samples"]
        ]
    }


def save_review(
    path: Path | str,
    draft: dict,
    sample_id: str,
    instances: list[dict],
    *,
    whole_chart_reviewed: bool,
    root: Path | str = ".",
) -> Sample:
    """Atomically publish one chart review while preserving the original draft and other reviews."""
    if whole_chart_reviewed is not True:
        raise ValueError("Confirm that you reviewed the whole chart before saving")
    index = _draft_index(draft, sample_id)
    path, root = Path(path), Path(root).resolve()
    pending = _pending_manifest(draft)
    reviewed = pending["samples"][index] | {"review_status": "verified", "instances": instances}
    sample, _, _ = _load_sample(reviewed, root, pending["split_groups"], hash_pixels=False)
    reviewed["instances"] = [asdict(item) for item in sample.instances]

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    with lock.open("x"):
        try:
            exists = path.exists()
            manifest = json.loads(path.read_bytes()) if exists else pending
            if exists and (
                any("proposals" in row for row in manifest["samples"])
                or _pending_manifest(manifest) != pending
            ):
                raise ValueError("The published dataset must refer to the same draft cohort")
            manifest["samples"][index] = reviewed
            with TemporaryDirectory(prefix=".review-", dir=path.parent) as directory:
                staged = Path(directory) / path.name
                staged.write_text(
                    json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                if not exists:
                    load_dataset(staged, root=root)
                staged.replace(path)
        finally:
            lock.unlink()
    return sample
