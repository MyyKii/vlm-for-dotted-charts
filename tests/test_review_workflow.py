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
from dotted_charts.rendering.annotations import AnnotationProposal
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
        replace(session, history=(session.draft,)),
        replace(session, box_error="Ungültige Koordinaten"),
        replace(session, mode="add", corner=(10, 10)),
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


async def _submit(app, state, label, event, *values, payload=None):
    component, callback = _event(app, label, event)
    result = await app.process_api(
        callback,
        # Like the browser, only send values registered as inputs on this event.
        [None, *values][: len(callback.inputs)],
        state=state,
        event_data=gr.EventData(state[component._id], payload),
    )
    return {
        (
            getattr(block, "label", None)
            or getattr(block, "elem_id", None)
            or getattr(block, "value", None)
        ): value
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
        assert opened["review-original-title"] == "Original · `source` · Freigegeben"
        assert opened["review-modified-title"] == "Modifiziert · `changed` · Offen"
        assert opened["Original"]["path"] and opened["Modifiziert"]["path"]
        assert opened["review-right-panel"]["visible"]
        control_view = await _submit(app, state, "Weiter", "click", True)
        assert control_view["review-original-title"] == "Control · `mine` · Offen"
        assert control_view["review-modified-title"] == ""
        assert not control_view["review-right-panel"]["visible"]
        await _submit(app, state, "Zurück", "click", True)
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
        repaint = await _submit(app, state, "Neue Annotation", "click", True)
        assert "value" not in repaint.get("Review-Begründung", {})
        await _submit(app, state, "Zeichnen abbrechen", "click", True)
        edited = await _submit(app, state, "Review-Begründung", "input", "Vorheriger Text")
        assert not edited["Reviewer"]["interactive"]
        await _submit(app, state, button, "click", True, "Aktueller Text beim Klick", *([None] * 6))
        saved = load_review_pool(dataset, directory)["source"][1]
        assert (saved.decision, saved.reason) == (decision, "Aktueller Text beim Klick")

    asyncio.run(drive())


async def _corner(app, state, x, y, *, panel=0, width=300, height=180):
    return await _submit(
        app,
        state,
        "review-images",
        "select",
        True,
        payload={"index": [panel, x, y, width, height], "value": None},
    )


def test_drawing_and_cancellation_keep_existing_box_and_undo_restores_deleted_box(
    editable_review_app,
):
    app, dataset, directory = editable_review_app
    state = SessionState(app)

    async def drive():
        await _submit(app, state, "Reviewer", "submit", "r1", True)
        await _submit(app, state, "Neue Annotation", "click", True)
        await _corner(app, state, 20, 10)
        await _corner(app, state, 30, 30)
        await _submit(
            app,
            state,
            "Einstufung",
            "input",
            True,
            0,
            "batching",
            "hard_negative",
            20,
            10,
            31,
            31,
        )
        await _submit(app, state, "Neue Annotation", "click", True)
        await _corner(app, state, 10, 20)
        await _submit(app, state, "Zeichnen abbrechen", "click", True)
        # A click outside drawing mode cannot complete the cancelled box.
        await _corner(app, state, 25, 30)
        await _submit(app, state, "Neue Annotation", "click", True)
        await _corner(app, state, 25, 15, panel=1)
        await _corner(app, state, 149.875, 94.875, width=150, height=100)
        added = await _corner(app, state, 140, 80, width=150, height=100)
        assert added["Annotation"]["value"] == 1
        assert added["x_max"]["value"] == 300 and added["y_max"]["value"] == 180
        await _submit(
            app,
            state,
            "Pattern-Klasse",
            "input",
            True,
            1,
            "batching",
            "partial",
            280,
            150,
            300,
            180,
        )
        highlighted = await _submit(app, state, "Annotation", "input", 0, False)
        with Image.open(highlighted["Original"]["path"]) as image:
            assert image.getpixel((20, 10)) == (0, 0, 0)
        await _submit(app, state, "Box korrigieren", "click", True)
        await _corner(app, state, 18, 19)
        corrected = await _corner(app, state, 40, 50)
        assert corrected["Pattern-Klasse"]["value"] == "batching"
        assert corrected["Einstufung"]["value"] == "hard_negative"
        await _submit(app, state, "Annotation löschen", "click", True)
        restored = await _submit(app, state, "Rückgängig", "click", True, "")
        assert restored["Annotation"]["value"] == 0
        assert restored["x_min"]["value"] == 18
        undone = await _submit(app, state, "Rückgängig", "click", True, "")
        assert undone["x_min"]["value"] == 20
        await _submit(
            app,
            state,
            "Freigeben und speichern",
            "click",
            True,
            "Checked",
            "batching",
            "hard_negative",
            20,
            10,
            31,
            31,
        )

    asyncio.run(drive())
    saved = load_review_pool(dataset, directory)["source"][1]
    assert [(a.type, a.bbox, a.visibility) for a in saved.annotations] == [
        ("hard_negative", (20, 10, 31, 31), None),
        ("positive", (280, 150, 300, 180), "partial"),
    ]


def test_live_form_values_are_saved_and_discard_restores_saved_draft(editable_review_app):
    app, dataset, directory = editable_review_app
    state = SessionState(app)

    async def drive():
        await _submit(app, state, "Reviewer", "submit", "r1", True)
        await _submit(app, state, "Neue Annotation", "click", True)
        await _corner(app, state, 10, 10)
        await _corner(app, state, 29, 29)
        invalid = ("batching", "partial", 31, 10, 30, 30)
        status = await _submit(app, state, "x_min", "input", True, 0, *invalid)
        assert not status["Reviewer"]["interactive"]
        assert not status["Freigeben und speichern"]["interactive"]
        with pytest.raises(ValueError):
            await _submit(
                app,
                state,
                "Freigeben und speichern",
                "click",
                True,
                "Current",
                *invalid,
            )
        assert not load_review_pool(dataset, directory)

        # The save button can receive newer values than the last form-input callback.
        valid = ("batching", "partial", 12, 10, 30, 30)
        await _submit(app, state, "Freigeben und speichern", "click", True, "Current", *valid)
        await _submit(app, state, "Reviewer", "submit", "r1", True)
        await _submit(app, state, "Aktiver Chart", "input", 0, True)
        await _submit(app, state, "Annotation", "input", 0, True)
        await _submit(app, state, "x_min", "input", True, 0, "batching", "partial", 14, 10, 30, 30)
        await _submit(app, state, "Review-Begründung", "input", "Draft reason")
        reverted = await _submit(app, state, "Entwurf verwerfen", "click", True)
        assert reverted["Review-Begründung"]["value"] == "Current"
        selected = await _submit(app, state, "Annotation", "input", 0, True)
        assert selected["x_min"]["value"] == 12

    asyncio.run(drive())
    saved = load_review_pool(dataset, directory)["source"][1]
    assert saved.reason == "Current"
    assert saved.annotations[0].bbox == (12, 10, 30, 30)
    assert saved.annotations[0].visibility == "partial"


def test_discard_restores_original_proposals_for_an_open_chart(editable_review_app):
    _, dataset, directory = editable_review_app
    pair, *others = dataset.groups
    modified, original = pair.charts
    original = replace(
        original, proposals=(AnnotationProposal("temporal_gap", "natural", (30, 20, 75, 120)),)
    )
    dataset = replace(dataset, groups=(replace(pair, charts=(modified, original)), *others))
    app = create_app(dataset, directory)
    state = SessionState(app)

    async def drive():
        await _submit(app, state, "Reviewer", "submit", "r1", True)
        await _submit(app, state, "Annotation", "input", 0, True)
        deleted = await _submit(app, state, "Annotation löschen", "click", True)
        assert deleted["Annotation"]["choices"] == []
        await _submit(app, state, "Review-Begründung", "input", "Draft only")
        restored = await _submit(app, state, "Entwurf verwerfen", "click", True)
        assert restored["Review-Begründung"]["value"] == ""
        assert restored["Reviewer"]["interactive"]
        selected = await _submit(app, state, "Annotation", "input", 0, True)
        assert selected["x_min"]["value"] == 30
        assert selected["Einstufung"]["value"] == "pending"

    asyncio.run(drive())
    assert not directory.exists()
