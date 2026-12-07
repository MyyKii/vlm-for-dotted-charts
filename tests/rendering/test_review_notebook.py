import json

import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure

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
    selector_class = review_notebook._ImageRectangleSelector

    def observe_selector(*args, **kwargs):
        selector = selector_class(*args, **kwargs)
        selectors.append(selector)
        return selector

    monkeypatch.setattr(review_notebook, "_ImageRectangleSelector", observe_selector)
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
    selector = selectors[0]

    def drag(start, end):
        canvas.draw()
        for event, point in (
            ("button_press_event", start),
            ("motion_notify_event", end),
            ("button_release_event", end),
        ):
            MouseEvent(event, canvas, *ax.transData.transform(point), button=1)._process()

    # Mouse coordinates map to original PNG pixels even when zoomed.
    ax.set(xlim=(50, 180), ylim=(180, 50))
    drag((70, 80), (120, 110))
    assert "Box 2 · Batching · visible" in dict(instance.options)
    assert selector.extents == pytest.approx((70, 120, 80, 110))

    # At high zoom, only the upper-left corner is visible. The opposite
    # corner and the viewport must survive the resize.
    ax.set(xlim=(60, 90), ylim=(100, 70))
    drag((70, 80), (65, 75))
    assert selector.extents == pytest.approx((65, 120, 75, 110))
    assert ax.get_xlim() == (60, 90)
    assert ax.get_ylim() == (100, 70)

    ax.set(xlim=(108, 132), ylim=(118, 95))
    drag((120, 110), (125, 115))
    assert selector.extents == pytest.approx((65, 125, 75, 115))
    visibility.value = "hard_negative"
    assert "Box 2 · Batching · hard negative" in dict(instance.options)
    assert negative.disabled  # The confirmed gap is still a positive target.
    save.click()
    assert editor.children[3] is canvas and len(selectors) == 1
    assert heading.value == "1/2 reviewed · Chart 2 · baseline · train"
    assert ax.get_xlim() == (0, 640)
    assert ax.get_ylim() == (320, 0)

    skip.click()
    assert heading.value == "1/2 reviewed" and skip.description == "Resume pending"
    assert json.loads(path.read_bytes())["samples"][1]["review_status"] == "pending"
    skip.click()
    assert not negative.disabled
    instance.value = None
    label.value = "batching"
    drag((70, 80), (120, 110))
    visibility.value = "hard_negative"
    assert not negative.disabled
    negative.click()
    assert heading.value == "2/2 reviewed"
    assert (
        json.loads(path.read_bytes())["samples"][1]["instances"][0]["visibility"] == "hard_negative"
    )

    previous.click()
    previous.click()
    assert "Chart 1" in heading.value and visibility.value == "visible"
    assert label.value == "temporal_gap"
    instance.value = instance.options[1][1]
    assert visibility.value == "hard_negative" and label.value == "batching"
    progress = read_review_progress(path, draft)
    assert progress["samples"][0]["instances"][1]["bbox_xyxy"] == pytest.approx([65, 75, 125, 115])
    assert draft["samples"][0]["review_status"] == "pending"
    manager.destroy()

    # Read a previous review that used legacy decisions. Only its uncertain
    # instance should reopen undecided and skipping it must leave the file intact.
    progress["samples"][0]["instances"][1]["visibility"] = "ambiguous"
    progress["samples"][1]["instances"][0]["visibility"] = "not_visible"
    legacy = json.dumps(progress).encode()
    path.write_bytes(legacy)
    figure = Figure()
    manager = backend.new_figure_manager_given_figure(2, figure)
    ax = figure.subplots()
    editor = review_notebook.show_chart_review(draft, progress, path, root=tmp_path)
    heading, fields, _, _, actions, status = editor.children
    instance, _, visibility, _ = fields.children
    save, negative, skip, previous = actions.children
    assert heading.value == "1/2 reviewed · Chart 1 · modified · train"
    assert status.value == "Review the undecided instances again."
    assert visibility.value == "visible"
    instance.value = instance.options[1][1]
    assert visibility.value is None and selectors[-1].extents == pytest.approx((65, 125, 75, 115))
    skip.click()
    assert path.read_bytes() == legacy
    previous.click()
    assert visibility.value == "rejected"
    assert not negative.disabled
    manager.destroy()
