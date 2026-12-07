"""Keep a reusable widget editor open while reviewing a chart cohort."""

from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import MouseEvent
from matplotlib.image import AxesImage
from matplotlib.widgets import RectangleSelector

from rendering.review import prepare_review, review_summary, save_review
from training.dataset import (
    LABELS,
    VISIBILITIES,
    canonical_visibility,
    checked_box,
    instance_is_unresolved,
    load_rendering,
)


class _ImageRectangleSelector(RectangleSelector):
    """Keep the box in image coordinates while the axes clip its display."""

    def __init__(
        self, image: AxesImage, onselect: Callable[[MouseEvent, MouseEvent], None], **kwargs
    ) -> None:
        self._image = image
        super().__init__(image.axes, onselect, **kwargs)

    def _draw_shape(self, extents: tuple[float, float, float, float]) -> None:
        # Matplotlib normally clips the rectangle itself to the current view.
        # Clip its geometry to the PNG so handles outside the view keep their coordinates.
        x0, x1, y0, y1 = extents
        left, right, bottom, top = self._image.get_extent()
        xmin, xmax = np.clip(sorted((x0, x1)), left, right)
        ymin, ymax = np.clip(sorted((y0, y1)), top, bottom)
        self._selection_artist.set_bounds(xmin, ymin, xmax - xmin, ymax - ymin)
        self._selection_artist.set_angle(self.rotation)


def show_chart_review(
    draft: dict, progress: dict, dataset_path: Path, *, root: Path
) -> widgets.VBox:
    """Create a review session in a notebook with the Matplotlib widget backend."""
    rows = list(progress["samples"])
    unfinished = {
        i
        for i, row in enumerate(rows)
        if row["review_status"] == "pending"
        or any(
            instance_is_unresolved(item["visibility"], item.get("bbox_xyxy"))
            for item in row["instances"]
        )
    }
    pending = deque(sorted(unfinished))
    sample = index = None
    instances: dict[str, dict] = {}
    proposal_hints: dict[str, str] = {}
    add_pattern = ("Add region", None)
    instance = widgets.Dropdown(description="Instance")
    label = widgets.Dropdown(description="Class", options=[("Choose class", None), *LABELS])
    visibility = widgets.Dropdown(
        description="Visibility", options=[("Choose visibility", None), *VISIBILITIES]
    )
    heading, flags, status = widgets.Label(), widgets.Label(), widgets.Label()
    confirm_box = widgets.Button(description="Confirm box visible")
    negative = widgets.Button(
        description="Confirm negative and next", layout=widgets.Layout(width="auto")
    )
    save = widgets.Button(description="Save and next", button_style="primary")
    skip = widgets.Button(description="Skip")
    previous = widgets.Button(description="Previous reviewed")

    with plt.ioff():
        figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.set_axis_off()
    raster = ax.imshow([[0]], origin="upper")

    def update_controls() -> None:
        row = instances.get(instance.value)
        confirm_box.disabled = row is None or row["bbox_xyxy"] is None
        negative.disabled = sample is None or any(
            row["visibility"] not in ("rejected", "hard_negative") for row in instances.values()
        )

    def update_options() -> None:
        selected = instance.value
        instance.unobserve(select_instance, names="value")
        instance.options = [
            (
                f"Box {number} · {row['label'].replace('_', ' ').capitalize()} · "
                f"{(row['visibility'] or 'unreviewed').replace('_', ' ')}",
                key,
            )
            for number, (key, row) in enumerate(instances.items(), start=1)
        ] + [add_pattern]
        instance.value = selected if selected in instances else None
        instance.observe(select_instance, names="value")

    def select_instance(_change: dict | None = None) -> None:
        row = instances.get(instance.value)
        label.value = row["label"] if row else None
        visibility.value = row["visibility"] if row else "visible"
        visibility.disabled = row is None
        flags.value = proposal_hints.get(instance.value, "")
        selector.clear()
        if row and row["bbox_xyxy"] is not None:
            left, top, right, bottom = row["bbox_xyxy"]
            selector.extents = (left, right, top, bottom)
            selector.set_visible(True)
        selector.set_active(row is not None)
        update_controls()
        figure.canvas.draw_idle()

    def update_field(change: dict) -> None:
        if instance.value is None:
            selector.set_active(sample is not None and label.value is not None)
        else:
            field = "label" if change["owner"] is label else "visibility"
            row = instances[instance.value]
            if row[field] != change["new"]:
                row[field] = change["new"]
                update_options()
        update_controls()

    def update_box(_press: MouseEvent, _release: MouseEvent) -> None:
        if sample is None:
            return
        row = instances.get(instance.value)
        left, right, top, bottom = selector.extents
        try:
            box = checked_box(list(map(float, (left, top, right, bottom))), sample.size)
        except ValueError as error:
            select_instance()
            status.value = str(error)
            return
        if row is not None:
            row["bbox_xyxy"] = box
        elif label.value is not None:
            key = f"manual-{uuid4().hex}"
            instances[key] = {
                "instance_id": key,
                "label": label.value,
                "visibility": "visible",
                "bbox_xyxy": box,
            }
            update_options()
            instance.value = key
        update_controls()
        status.value = ""

    def open_chart(position: int | None, message: str = "") -> None:
        nonlocal sample, index, instances, proposal_hints
        sample, index, instances, proposal_hints = None, position, {}, {}
        heading.value = f"{len(rows) - len(unfinished)}/{len(rows)} reviewed"
        status.value = message
        if position is not None:
            try:
                row = rows[position]
                selected, proposals = prepare_review(draft, row["sample_id"], root=root)
                role = load_rendering(selected.rendering_path)["role"]
                with selected.load_image() as image:
                    raster.set_data(image)
                width, height = selected.size
                raster.set_extent((0, width, height, 0))
                ax.set(xlim=(0, width), ylim=(height, 0))
                sample = selected
                heading.value += f" · Chart {position + 1} · {role} · {sample.split}"
                if row["review_status"] == "verified":
                    if position in unfinished:
                        status.value = "Review the undecided instances again."
                    for item in row["instances"]:
                        decision = canonical_visibility(item["visibility"])
                        box = None if decision == "rejected" else item.get("bbox_xyxy")
                        if instance_is_unresolved(decision, box):
                            decision = None
                        instances[item["instance_id"]] = item | {
                            "visibility": decision,
                            "bbox_xyxy": box,
                        }
                else:
                    instances = {item["instance_id"]: item for item in proposals}
                for item in draft["samples"][position].get("proposals", []):
                    hints = list(item["flags"])
                    if item.get("source") == "natural_gap":
                        hints.append(
                            f"Natural gap candidate · {item['duration_seconds'] / 60:g} min"
                        )
                    proposal_hints[item["proposal_id"]] = ", ".join(hints)
            except (OSError, ValueError, KeyError) as error:
                status.value = str(error)
        else:
            status.value = message or (
                "End of pass. Resume pending." if unfinished else "All charts reviewed."
            )
        raster.set_visible(sample is not None)
        instance.disabled = label.disabled = save.disabled = sample is None
        end = len(rows) if position is None else position
        previous.disabled = all(i in unfinished for i in range(end))
        skip.description = "Resume pending" if position is None else "Skip"
        skip.disabled = not unfinished
        update_options()
        if instances:
            instance.value = next(iter(instances))
        select_instance()

    def advance(message: str = "") -> None:
        open_chart(pending.popleft() if pending else None, message)

    def skip_chart(_button: widgets.Button) -> None:
        if index is None:
            pending.extend(sorted(unfinished))
        advance()

    def previous_chart(_button: widgets.Button) -> None:
        if index in unfinished:
            pending.appendleft(index)
        end = len(rows) if index is None else index
        position = next(i for i in range(end - 1, -1, -1) if i not in unfinished)
        open_chart(position)

    def save_chart(button: widgets.Button) -> None:
        if sample is None or (button is negative and negative.disabled):
            return
        try:
            result = save_review(
                dataset_path,
                draft,
                sample.sample_id,
                list(instances.values()),
                root=root,
                whole_chart_reviewed=True,
            )
        except (ValueError, OSError) as error:
            status.value = str(error)
            return
        unfinished.discard(index)
        rows[index] = rows[index] | {
            "review_status": "verified",
            "instances": [asdict(item) for item in result.instances],
        }
        advance(review_summary(result))

    selector = _ImageRectangleSelector(
        raster,
        update_box,
        interactive=True,
        drag_from_anywhere=True,
        button=[1],
        props={"facecolor": "none", "edgecolor": "#963c00", "linewidth": 0.7, "alpha": 0.65},
        handle_props={"markersize": 3, "markerfacecolor": "none", "markeredgewidth": 0.6},
    )
    instance.observe(select_instance, names="value")
    label.observe(update_field, names="value")
    visibility.observe(update_field, names="value")
    confirm_box.on_click(lambda _button: setattr(visibility, "value", "visible"))
    save.on_click(save_chart)
    negative.on_click(save_chart)
    skip.on_click(skip_chart)
    previous.on_click(previous_chart)
    advance()
    wrap = widgets.Layout(flex_flow="row wrap")
    return widgets.VBox(
        [
            heading,
            widgets.HBox([instance, label, visibility, confirm_box], layout=wrap),
            flags,
            figure.canvas,
            widgets.HBox([save, negative, skip, previous], layout=wrap),
            status,
        ]
    )
