import json

import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector

from rendering.export import export_charts
from rendering.renderer import RenderStyle
from rendering.review import draft_dataset, read_review_progress
from rendering.views import load_chart_inputs


def test_review_session_saves_advances_skips_and_reopens(gap_path, tmp_path, monkeypatch):
    backend = pytest.importorskip("ipympl.backend_nbagg")
    from rendering import review_notebook

    chart_paths = export_charts(
        load_chart_inputs(gap_path), style=RenderStyle(640, 320), output_root=tmp_path / "charts"
    )
    draft = draft_dataset(
        [chart_paths["modified"], chart_paths["baseline"]],
        {"fixture-family": "train"},
        root=tmp_path,
        dataset_version="pilot",
        annotation_policy_version="v1",
        include_proposals=True,
    )
    figure = Figure()
    manager = backend.new_figure_manager_given_figure(1, figure)
    ax = figure.subplots()
    monkeypatch.setattr(review_notebook.plt, "subplots", lambda **_: (figure, ax))
    selectors = []

    def observe_selector(*args, **kwargs):
        selector = RectangleSelector(*args, **kwargs)
        selectors.append(selector)
        return selector

    monkeypatch.setattr(review_notebook, "RectangleSelector", observe_selector)
    path = tmp_path / "dataset.json"
    editor = review_notebook.show_chart_review(draft, draft, path, root=tmp_path)
    heading, fields, _, canvas, actions, status = editor.children
    _, label, visibility, confirm = fields.children
    save, negative, skip, previous = actions.children
    assert "0/2 reviewed · Chart 1 · modified · train" == heading.value
    assert negative.disabled
    save.click()
    assert "visibility" in status.value and not path.exists()
    assert heading.value.startswith("0/2")

    confirm.click()
    assert visibility.value == "visible"
    instance = fields.children[0]
    assert instance.options[0][0] == "Box 1 · Temporal gap · visible"
    instance.value = None
    label.value = "batching"
    canvas.draw()
    # Draw a new box while zoomed. Mouse coordinates map to original PNG pixels.
    ax.set(xlim=(50, 180), ylim=(180, 50))
    selector = selectors[0]
    for event, point in (
        ("button_press_event", (70, 80)),
        ("motion_notify_event", (120, 110)),
        ("button_release_event", (120, 110)),
    ):
        MouseEvent(event, canvas, *ax.transData.transform(point), button=1)._process()
    assert "Box 2 · Batching · visible" in dict(instance.options)
    assert selector.extents == pytest.approx((70, 120, 80, 110))
    save.click()
    assert editor.children[3] is canvas and len(selectors) == 1
    assert heading.value == "1/2 reviewed · Chart 2 · baseline · train"

    skip.click()
    assert heading.value == "1/2 reviewed" and skip.description == "Resume pending"
    assert json.loads(path.read_bytes())["samples"][1]["review_status"] == "pending"
    skip.click()
    assert not negative.disabled
    negative.click()
    assert heading.value == "2/2 reviewed"
    assert json.loads(path.read_bytes())["samples"][1]["instances"] == []

    previous.click()
    previous.click()
    assert "Chart 1" in heading.value and visibility.value == "visible"
    assert label.value == "temporal_gap"
    progress = read_review_progress(path, draft)
    assert progress["samples"][0]["instances"][1]["bbox_xyxy"] == pytest.approx([70, 80, 120, 110])
    assert draft["samples"][0]["review_status"] == "pending"
    manager.destroy()
