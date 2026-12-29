import asyncio
from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import gradio as gr
import pytest
from gradio.state_holder import SessionState
from PIL import Image

from dotted_charts.data.dataset import (
    Chart,
    ChartGroup,
    Dataset,
    Review,
    load_review_pool,
    save_reviewer_review,
)
from dotted_charts.review.app import create_app, navigate, progress, start_session


def _dataset(tmp_path):
    def chart(name, role):
        return Chart(name, role, f"images/{name}.png", 300, 180, "a" * 64, ())

    return Dataset(
        tmp_path / "dataset",
        (
            ChartGroup(
                "pair", "group", None, (chart("changed", "modified"), chart("source", "original"))
            ),
            ChartGroup(None, "group", None, (chart("mine", "control"),)),
            ChartGroup(None, "group", None, (chart("other", "control"),)),
        ),
        {"group": "train"},
        {},
        "b" * 40,
    )


def test_any_reviewer_can_open_the_shared_pool(tmp_path):
    dataset = _dataset(tmp_path)
    session = start_session(dataset, tmp_path / "reviews", "mohsin")
    assert session.chart.id == "source"
    assert navigate(session, 2, 0).chart.id == "other"


def test_unsaved_form_or_box_prevents_chart_pair_and_reviewer_switch(tmp_path):
    dataset = _dataset(tmp_path)
    directory = tmp_path / "reviews"
    session = start_session(dataset, directory, "r1")
    for dirty in (
        replace(session, changed=True),
        replace(session, form_dirty=True),
        replace(session, corner=(10, 10)),
    ):
        with pytest.raises(ValueError, match="ungespeichert"):
            navigate(dirty, 0, 1)
        with pytest.raises(ValueError, match="ungespeichert"):
            navigate(dirty, 1, 0)
        with pytest.raises(ValueError, match="ungespeichert"):
            start_session(dataset, directory, "r2", current=dirty)


def test_released_dataset_uses_published_reviews_and_constructs_native_app(tmp_path):
    dataset = _dataset(tmp_path)
    review = Review("source", "a" * 64, "b" * 40, "approved", "Checked", ())
    release = replace(
        dataset,
        reviews={"source": ("r2", review)},
        revision="c" * 40,
        review_base_revision="b" * 40,
    )
    session = start_session(release, tmp_path / "reviews", "r1")
    assert session.read_only
    assert session.reviews == {"source": ("r2", review)}
    assert session.chart.id == "changed"
    assert create_app(release, tmp_path / "reviews") is not None


@pytest.fixture
def editable_review_app(tmp_path):
    dataset = _dataset(tmp_path)
    buffer = BytesIO()
    Image.new("RGB", (300, 180)).save(buffer, "PNG")
    png = buffer.getvalue()
    (dataset.root / "images").mkdir(parents=True)
    groups = tuple(
        replace(
            group, charts=tuple(replace(c, sha256=sha256(png).hexdigest()) for c in group.charts)
        )
        for group in dataset.groups
    )
    for group in groups:
        for chart in group.charts:
            (dataset.root / chart.path).write_bytes(png)
    dataset = replace(dataset, groups=groups)
    directory = tmp_path / "reviews"
    app = create_app(dataset, directory)
    return app, dataset, directory


def _event(app, label, event):
    component = next(
        block
        for block in app.blocks.values()
        if label
        in (
            getattr(block, "label", None),
            getattr(block, "value", None),
            getattr(block, "elem_id", None),
        )
    )
    callback = next(fn for fn in app.fns.values() if (component._id, event) in fn.targets)
    return component, callback


async def _submit(app, state, label, event, *values):
    component, callback = _event(app, label, event)
    result = await app.process_api(
        callback,
        # Like the browser, only send values registered as inputs on this event.
        [None, *values][: len(callback.inputs)],
        state=state,
        event_data=gr.EventData(state[component._id], None),
    )
    return {
        getattr(block, "label", None): value
        for block, value in zip(callback.outputs, result["data"], strict=True)
    }


def test_foreign_review_counts_as_progress_and_partner_is_read_only(editable_review_app):
    app, dataset, directory = editable_review_app
    original = dataset.groups[0].charts[1]
    review = Review(original.id, original.sha256, dataset.revision, "approved", "Checked", ())
    save_reviewer_review(dataset, directory, "tommy", review, previous={})
    control = dataset.groups[2].charts[0]
    control_review = replace(review, chart_id=control.id, image_sha256=control.sha256)
    save_reviewer_review(dataset, directory, "lovepreet", control_review, previous={})
    submission = directory / "tommy.jsonl"
    contents = submission.read_bytes()
    session = start_session(dataset, directory, "mohsin")
    assert session.chart.id == "changed" and session.editable
    assert dataset.groups[2] not in session.groups
    assert progress(dataset, session) == (2, 4, 0, 1)
    state = SessionState(app)

    async def drive():
        opened = await _submit(app, state, "Reviewer", "submit", "mohsin", True)
        assert opened["Original"]["visible"] and opened["Modifiziert"]["visible"]
        await _submit(app, state, "Aktiver Chart", "input", 0, True)
        with pytest.raises(ValueError, match="schreibgeschützt"):
            await _submit(
                app, state, "Freigeben und speichern", "click", True, "Changed", *([None] * 6)
            )
        await _submit(app, state, "Reviewer", "submit", "tommy", True)
        await _submit(app, state, "Aktiver Chart", "input", 0, True)
        await _submit(
            app, state, "Freigeben und speichern", "click", True, "Rechecked", *([None] * 6)
        )

    asyncio.run(drive())
    assert submission.read_bytes() != contents
    assert load_review_pool(dataset, directory)[original.id][1].reason == "Rechecked"
    assert not (directory / "mohsin.jsonl").exists()


@pytest.mark.parametrize(
    ("button", "decision"),
    [("Freigeben und speichern", "approved"), ("Ausschließen und speichern", "excluded")],
)
def test_saving_uses_live_reason_and_box_actions_leave_it_alone(
    editable_review_app, button, decision
):
    app, dataset, directory = editable_review_app
    state = SessionState(app)

    async def drive():
        await _submit(app, state, "Reviewer", "submit", "r1", True)
        repaint = await _submit(app, state, "Box wählen", "click", True)
        assert "value" not in repaint.get("Review-Begründung", {})
        edited = await _submit(app, state, "Review-Begründung", "input")
        assert not edited["Reviewer"]["interactive"]
        await _submit(app, state, button, "click", True, "Aktueller Text beim Klick", *([None] * 6))
        saved = load_review_pool(dataset, directory)["source"][1]
        assert (saved.decision, saved.reason) == (decision, "Aktueller Text beim Klick")

    asyncio.run(drive())


def test_box_input_is_delivered_while_reason_input_is_pending(editable_review_app):
    app, _, _ = editable_review_app
    state = SessionState(app)

    async def drive():
        await _submit(app, state, "Reviewer", "submit", "r1", True)
        await _submit(app, state, "Box hinzufügen", "click", True)
        await _submit(app, state, "review-image-click", "input", True, "[0, 10, 10, 300, 180]")
        await _submit(app, state, "review-image-click", "input", True, "[0, 29, 29, 300, 180]")
        started, finish = asyncio.Event(), asyncio.Event()

        async def edit_reason():
            started.set()
            await _submit(app, state, "Review-Begründung", "input")
            await finish.wait()

        reason_request = asyncio.create_task(edit_reason())
        await started.wait()
        _, pending = _event(app, "Review-Begründung", "input")
        _, box_input = _event(app, "x_min", "input")

        async def edit_box():
            await reason_request
            await _submit(app, state, "x_min", "input")

        # Model Gradio's frontend admission while the reason request is still in flight.
        box_request = None
        if box_input._id != pending._id or box_input.trigger_mode != "once":
            box_request = asyncio.create_task(edit_box())
        finish.set()
        await reason_request
        if box_request is not None:
            await box_request

        with pytest.raises(ValueError, match="Übernimm zuerst"):
            await _submit(app, state, "Box wählen", "click", True)

    asyncio.run(drive())


def test_save_rejects_live_unapplied_box_even_if_input_callback_has_not_run(editable_review_app):
    app, dataset, directory = editable_review_app
    state = SessionState(app)

    async def drive():
        await _submit(app, state, "Reviewer", "submit", "r1", True)
        await _submit(app, state, "Box hinzufügen", "click", True)
        await _submit(app, state, "review-image-click", "input", True, "[0, 10, 10, 300, 180]")
        await _submit(app, state, "review-image-click", "input", True, "[0, 29, 29, 300, 180]")
        original = ("batching", "visible", 10, 10, 30, 30)
        current = ("batching", "partial", 12, 10, 30, 30)
        await _submit(app, state, "Box übernehmen", "click", True, *original)
        with pytest.raises(ValueError, match="Übernimm zuerst"):
            await _submit(
                app, state, "Freigeben und speichern", "click", True, "Aktueller Text", *current
            )
        assert not load_review_pool(dataset, directory)

        await _submit(app, state, "Box übernehmen", "click", True, *current)
        await _submit(
            app, state, "Freigeben und speichern", "click", True, "Aktueller Text", *current
        )
        saved = load_review_pool(dataset, directory)["source"][1]
        assert saved.reason == "Aktueller Text"
        assert saved.annotations[0].bbox == (12, 10, 30, 30)
        assert saved.annotations[0].visibility == "partial"

    asyncio.run(drive())
