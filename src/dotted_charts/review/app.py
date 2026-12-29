"""Local Gradio dashboard for the shared dotted chart review pool."""

import argparse
from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Literal

import gradio as gr
from PIL import Image

from dotted_charts.data.dataset import (
    Chart,
    ChartGroup,
    Dataset,
    Review,
    download_dataset,
    load_dataset,
    load_review_pool,
    read_chart_png,
    save_reviewer_review,
    validate_reviewer_id,
)
from dotted_charts.data.patterns import PATTERN_KINDS
from dotted_charts.rendering.annotations import draw_overlay
from dotted_charts.review.annotations import (
    DraftAnnotation,
    Point,
    box_from_clicks,
    displayed_image_point,
    edit_annotation,
    make_review,
    open_annotations,
)

_UNSAVED = "Änderungen sind ungespeichert. Speichere oder verwirf den Entwurf vor dem Wechsel."
_STATUS = {"approved": "Freigegeben", "excluded": "Ausgeschlossen"}
_ROLES = {"original": "Original", "modified": "Modifiziert", "control": "Control"}
_CLASSIFICATIONS = [
    ("Offen", "pending"),
    ("Sichtbar", "visible"),
    ("Teilweise sichtbar", "partial"),
    ("Hard Negative", "hard_negative"),
]
_CLASS_LABELS = {value: label for label, value in _CLASSIFICATIONS}

# Gradio rounds and discards some edge clicks before Image.select can deliver them.
_IMAGE_CLICK_JS = """
    element.addEventListener('click', event => {
        const image = event.target.closest('#review-original img, #review-modified img');
        if (!image) return;
        const rect = image.getBoundingClientRect();
        trigger('select', {value: null, index: [
            image.closest('#review-modified') ? 1 : 0,
            event.clientX - rect.left, event.clientY - rect.top, rect.width, rect.height
        ]});
    });
"""


@dataclass(frozen=True)
class Draft:
    entries: tuple[DraftAnnotation, ...] = ()
    selected: int | None = None
    reason: str = ""


@dataclass(frozen=True)
class Session:
    reviewer: str
    groups: tuple[ChartGroup, ...]
    reviews: dict[str, tuple[str, Review]]
    read_only: bool
    group: int = 0
    side: int = 0
    draft: Draft = Draft()
    history: tuple[Draft, ...] = ()
    mode: Literal["add", "replace"] | None = None
    corner: Point | None = None
    box_error: str = ""

    @property
    def charts(self) -> tuple[Chart, ...]:
        return (
            tuple(
                sorted(self.groups[self.group].charts, key=lambda chart: chart.role == "modified")
            )
            if self.groups
            else ()
        )

    @property
    def chart(self) -> Chart:
        if not self.charts:
            raise ValueError("Keine offenen oder eigenen Charts verfügbar.")
        return self.charts[self.side]

    def review_for(self, chart: Chart) -> Review | None:
        record = self.reviews.get(chart.id)
        return record[1] if record is not None else None

    @property
    def editable(self) -> bool:
        if self.read_only or not self.charts:
            return False
        record = self.reviews.get(self.chart.id)
        return record is None or record[0] == self.reviewer

    @property
    def dirty(self) -> bool:
        return bool(self.history or self.box_error or self.mode)


def start_session(
    dataset: Dataset, directory: Path, reviewer: str, *, current: Session | None = None
) -> Session:
    if current is not None and current.dirty:
        raise ValueError(_UNSAVED)
    validate_reviewer_id(reviewer)
    read_only = bool(dataset.reviews)
    reviews = dataset.reviews if read_only else load_review_pool(dataset, directory)
    groups = dataset.groups if read_only else _pool_groups(dataset, reviewer, reviews)
    session = Session(reviewer, groups, reviews, read_only)
    for index in range(len(groups)):
        in_group = replace(session, group=index)
        for side, chart in enumerate(in_group.charts):
            if chart.id not in reviews:
                return navigate(session, index, side)
    return navigate(session, 0, 0) if groups else session


def _pool_groups(
    dataset: Dataset, reviewer: str, reviews: dict[str, tuple[str, Review]]
) -> tuple[ChartGroup, ...]:
    return tuple(
        group
        for group in dataset.groups
        if any(
            chart.id not in reviews or reviews[chart.id][0] == reviewer for chart in group.charts
        )
    )


def navigate(session: Session, group: int, side: int | None = None) -> Session:
    if session.dirty:
        raise ValueError(_UNSAVED)
    if not 0 <= group < len(session.groups):
        raise ValueError("Diese Chart-Gruppe ist im Review-Pool nicht verfügbar.")
    target = replace(session, group=group)
    if side is None:
        side = next(
            (i for i, chart in enumerate(target.charts) if chart.id not in session.reviews), 0
        )
    if not 0 <= side < len(target.charts):
        raise ValueError("Dieser Chart ist in der Gruppe nicht verfügbar.")
    return _restore(replace(target, side=side))


def _restore(session: Session) -> Session:
    chart = session.chart
    saved = session.review_for(chart)
    return replace(
        session,
        draft=Draft(open_annotations(chart, saved), reason=saved.reason if saved else ""),
        history=(),
        mode=None,
        corner=None,
        box_error="",
    )


def _change(session: Session, draft: Draft) -> Session:
    previous = session.draft
    if (draft.entries, draft.reason) == (previous.entries, previous.reason):
        return session
    return replace(session, draft=draft, history=(*session.history, previous))


def progress(dataset: Dataset, session: Session) -> tuple[int, int, int, int]:
    charts = [chart for group in dataset.groups for chart in group.charts]
    pairs = [group for group in dataset.groups if group.pair_id is not None]
    return (
        sum(chart.id in session.reviews for chart in charts),
        len(charts),
        sum(all(chart.id in session.reviews for chart in group.charts) for group in pairs),
        len(pairs),
    )


def _image(
    dataset: Dataset,
    chart: Chart,
    entries: tuple[DraftAnnotation, ...],
    overlays: bool,
    selected: int | None = None,
    corner: Point | None = None,
) -> Image.Image:
    png = read_chart_png(dataset, chart)
    if not overlays:
        entries = (entries[selected],) if selected is not None else ()
        selected = 0 if entries else None
    if entries or corner is not None:
        png = draw_overlay(png, entries, selected=selected, corner=corner)
    with Image.open(BytesIO(png)) as image:
        return image.convert("RGB")


def _edit_ready(session: Session) -> None:
    if not session.editable:
        raise ValueError("Dieser Chart ist schreibgeschützt oder nicht verfügbar.")


def create_app(dataset: Dataset, directory: Path) -> gr.Blocks:
    """Build the local UI around one already loaded, validated dataset revision."""
    with gr.Blocks(title="Dotted Charts Review", analytics_enabled=False) as app:
        state = gr.State(None)
        with gr.Row():
            reviewer = gr.Textbox(
                label="Reviewer", placeholder="Reviewer-ID eingeben und Enter drücken"
            )
            summary = gr.Markdown(f"Dataset-Revision `{dataset.revision or 'lokal'}`")
        with gr.Row():
            previous = gr.Button("Zurück", interactive=False)
            group = gr.Dropdown(label="Chart-Pool", interactive=False)
            following = gr.Button("Weiter", interactive=False)
            overlays = gr.Checkbox(value=True, label="Weitere Overlays anzeigen")
        with (
            gr.HTML(
                html_template="@children",
                js_on_load=_IMAGE_CLICK_JS,
                elem_id="review-images",
            ) as images,
            gr.Row(),
        ):
            with gr.Column(min_width=220):
                left_title = gr.Markdown("Chart", elem_id="review-original-title")
                left = gr.Image(
                    label="Original",
                    show_label=False,
                    interactive=False,
                    format="png",
                    buttons=[],
                    elem_id="review-original",
                )
            with gr.Column(
                min_width=220, visible=False, elem_id="review-right-panel"
            ) as right_panel:
                right_title = gr.Markdown(elem_id="review-modified-title")
                right = gr.Image(
                    label="Modifiziert",
                    show_label=False,
                    interactive=False,
                    format="png",
                    buttons=[],
                    elem_id="review-modified",
                )
        with gr.Row():
            side = gr.Radio(label="Aktiver Chart", interactive=False)
            status = gr.Markdown()
        notice = gr.Markdown("Wähle deine Reviewer-Kennung.")
        with gr.Row():
            selection = gr.Dropdown(label="Annotation", interactive=False)
            new = gr.Button("Neue Annotation", interactive=False)
            recapture = gr.Button("Box korrigieren", interactive=False)
            cancel = gr.Button("Zeichnen abbrechen", visible=False, interactive=False)
            remove = gr.Button("Annotation löschen", interactive=False)
            undo = gr.Button("Rückgängig", interactive=False)
        with gr.Row():
            kind = gr.Dropdown(list(PATTERN_KINDS), label="Pattern-Klasse", interactive=False)
            classification = gr.Dropdown(_CLASSIFICATIONS, label="Einstufung", interactive=False)
        with gr.Accordion("Pixelkoordinaten · Feinkorrektur", open=False):
            with gr.Row():
                coordinates = [
                    gr.Number(label=name, interactive=False, min_width=85)
                    for name in ("x_min", "y_min", "x_max", "y_max")
                ]
        reason = gr.Textbox(label="Review-Begründung", interactive=False)
        with gr.Row():
            approve = gr.Button("Freigeben und speichern", variant="primary", interactive=False)
            exclude = gr.Button("Ausschließen und speichern", interactive=False)
            discard = gr.Button("Entwurf verwerfen", interactive=False)

        navigation = [reviewer, group, side, previous, following]
        form = [kind, classification, *coordinates]
        actions = [new, recapture, cancel, remove, undo, approve, exclude, discard]
        chart_outputs = [left_title, left, right_title, right, right_panel]
        outputs = [
            state,
            summary,
            *chart_outputs,
            status,
            notice,
            selection,
            reason,
            *navigation,
            *form,
            *actions,
        ]

        def image_updates(session, show):
            charts = session.charts
            updates = []
            for index, chart in enumerate(charts):
                saved = session.review_for(chart)
                entries = (
                    session.draft.entries
                    if index == session.side
                    else open_annotations(chart, saved)
                )
                chart_status = _STATUS[saved.decision] if saved else "Offen"
                updates.extend(
                    (
                        f"{_ROLES[chart.role]} · `{chart.id}` · {chart_status}",
                        _image(
                            dataset,
                            chart,
                            entries,
                            show,
                            session.draft.selected
                            if index == session.side and session.mode != "add"
                            else None,
                            session.corner if index == session.side else None,
                        ),
                    )
                )
            if not charts:
                updates.extend(("Chart", None))
            if len(charts) < 2:
                updates.extend(("", None))
            return [*updates, gr.update(visible=len(charts) == 2)]

        def navigation_updates(session):
            enabled = not session.dirty
            topics = [
                (item.pair_id or item.charts[0].id, index)
                for index, item in enumerate(session.groups)
            ]
            return [
                gr.update(value=session.reviewer, interactive=enabled),
                gr.update(
                    choices=topics,
                    value=session.group if topics else None,
                    interactive=enabled and bool(topics),
                ),
                gr.update(
                    choices=[
                        (_ROLES[chart.role], index) for index, chart in enumerate(session.charts)
                    ],
                    value=session.side if topics else None,
                    interactive=enabled and len(session.charts) > 1,
                ),
                gr.update(interactive=enabled and session.group > 0),
                gr.update(interactive=enabled and session.group + 1 < len(topics)),
            ]

        def hint(session, message=""):
            parts = []
            if session.mode:
                target = (
                    "Neue Annotation"
                    if session.mode == "add"
                    else f"Annotation {session.draft.selected + 1} · Box korrigieren"
                )
                step = "zweite" if session.corner is not None else "erste"
                parts.append(f"**{target}.** Klicke die {step} Ecke im aktiven Chart.")
            elif session.draft.selected is not None:
                parts.append(f"**Annotation {session.draft.selected + 1} ausgewählt.**")
            if session.history or session.box_error:
                parts.append(_UNSAVED)
            return " ".join(filter(None, (*parts, session.box_error, message)))

        def form_values(session):
            if session.draft.selected is None:
                return (None,) * 6
            item = session.draft.entries[session.draft.selected]
            return (item.kind, item.classification or "pending", *(item.bbox or (None,) * 4))

        def paint(session, show, message="", *, reload_reason=False, update_form=True):
            closed, total, pairs_closed, pairs = progress(dataset, session)
            summary_text = (
                f"Dataset `{dataset.revision or 'lokal'}` · {closed}/{total} Charts "
                f"· {pairs_closed}/{pairs} Paare abgeschlossen"
            )
            choices = [
                (
                    f"{index + 1}. {item.kind} · {_CLASS_LABELS[item.classification or 'pending']}"
                    + (f" · {', '.join(item.issues)}" if item.issues else ""),
                    index,
                )
                for index, item in enumerate(session.draft.entries)
            ]
            editable = session.editable
            drawing = session.mode is not None
            idle = editable and not drawing and not session.box_error
            form_enabled = editable and not drawing and session.draft.selected is not None
            saved = session.review_for(session.chart) if session.charts else None
            label = f"Reviewer: {session.reviewer}"
            if session.charts:
                chart_status = _STATUS[saved.decision] if saved else "Offen"
                label += f" · Aktiver Chart: {session.chart.id} · {chart_status}"
                if not editable:
                    label += " · Schreibgeschützt"
            else:
                label += " · Keine offenen oder eigenen Charts"
            return [
                session,
                summary_text,
                *image_updates(session, show),
                label,
                hint(session, message),
                gr.update(
                    choices=choices,
                    value=None if session.mode == "add" else session.draft.selected,
                    interactive=bool(choices) and not drawing and not session.box_error,
                ),
                gr.update(value=session.draft.reason, interactive=editable)
                if reload_reason
                else gr.skip(),
                *navigation_updates(session),
                *(
                    gr.update(value=value, interactive=form_enabled) if update_form else gr.skip()
                    for value in ((None,) * 6 if session.mode == "add" else form_values(session))
                ),
                gr.update(interactive=idle),
                gr.update(interactive=idle and form_enabled),
                gr.update(visible=drawing, interactive=editable and drawing),
                gr.update(interactive=idle and form_enabled),
                gr.update(
                    interactive=editable
                    and not drawing
                    and bool(session.history or session.box_error)
                ),
                gr.update(interactive=idle),
                gr.update(interactive=idle),
                gr.update(interactive=editable and session.dirty),
            ]

        def switch_reviewer(session, value, show):
            return paint(
                start_session(dataset, directory, value, current=session), show, reload_reason=True
            )

        def switch_group(session, value, show):
            return paint(navigate(session, value), show, reload_reason=True)

        def switch_side(session, value, show):
            return paint(navigate(session, session.group, value), show, reload_reason=True)

        def move_back(session, show):
            return switch_group(session, session.group - 1, show)

        def move_forward(session, show):
            return switch_group(session, session.group + 1, show)

        def choose_annotation(session, index, show):
            if session.mode or session.box_error:
                return paint(session, show, update_form=False)
            if index is not None and not 0 <= index < len(session.draft.entries):
                raise ValueError("Ungültige Annotationsauswahl.")
            return paint(replace(session, draft=replace(session.draft, selected=index)), show)

        def set_mode(session, show, mode):
            _edit_ready(session)
            if session.box_error or session.mode:
                return paint(session, show, update_form=False)
            if mode == "replace" and session.draft.selected is None:
                raise ValueError("Wähle zuerst eine Annotation aus.")
            return paint(replace(session, mode=mode), show)

        def click_image(session, show, event: gr.SelectData):
            if session is None or not session.mode or not session.editable:
                return [gr.skip()] * len(outputs)
            panel, *geometry = event.index
            if panel != session.side:
                return [gr.skip()] * len(outputs)
            point = displayed_image_point(session.chart, geometry)
            if point is None:
                return [gr.skip()] * len(outputs)
            if session.corner is None:
                return paint(replace(session, corner=point), show)
            box = box_from_clicks(session.chart, session.corner, point)
            index = session.draft.selected if session.mode == "replace" else None
            old = session.draft.entries[index] if index is not None else None
            entries = edit_annotation(
                session.draft.entries,
                index,
                session.chart,
                old.kind if old else "temporal_gap",
                old.classification if old else None,
                box,
            )
            draft = replace(
                session.draft, entries=entries, selected=index if old else len(entries) - 1
            )
            return paint(replace(_change(session, draft), mode=None, corner=None), show)

        def edit_reason(session, value):
            _edit_ready(session)
            session = _change(session, replace(session.draft, reason=value))
            return [
                session,
                hint(session),
                *navigation_updates(session),
                gr.update(interactive=session.dirty),
                gr.update(
                    interactive=bool(session.history or session.box_error) and not session.mode
                ),
            ]

        def edited_box(session, values):
            index = session.draft.selected
            if index is None or values == form_values(session):
                return replace(session, box_error="")
            pattern, decision, *coordinates = values
            entries = edit_annotation(
                session.draft.entries,
                index,
                session.chart,
                pattern,
                None if decision == "pending" else decision,
                coordinates,
            )
            return _change(replace(session, box_error=""), replace(session.draft, entries=entries))

        def update_box(session, show, index, *values):
            _edit_ready(session)
            if session.mode or index is None or index != session.draft.selected:
                return [gr.skip()] * len(outputs)
            try:
                session = edited_box(session, values)
            except ValueError as error:
                session = replace(session, box_error=str(error))
            return paint(session, show, update_form=False)

        def remove_box(session, show):
            _edit_ready(session)
            if session.mode or session.box_error:
                return paint(session, show, update_form=False)
            index = session.draft.selected
            if index is None:
                raise ValueError("Wähle zuerst eine Annotation aus.")
            entries = session.draft.entries
            draft = replace(
                session.draft, entries=(*entries[:index], *entries[index + 1 :]), selected=None
            )
            return paint(_change(session, draft), show)

        def undo_change(session, show, reason_text):
            _edit_ready(session)
            if session.mode:
                return [gr.skip()] * len(outputs)
            if session.box_error:
                return paint(replace(session, box_error=""), show)
            if reason_text != session.draft.reason:
                return paint(session, show, reload_reason=True)
            if not session.history:
                return [gr.skip()] * len(outputs)
            return paint(
                replace(session, draft=session.history[-1], history=session.history[:-1]),
                show,
                reload_reason=True,
            )

        def save(decision, session, show, reason_text, *values):
            _edit_ready(session)
            if session.mode:
                raise ValueError("Schließe die Box ab oder brich das Zeichnen ab.")
            # Read current form values even if the corresponding input callback is pending.
            session = edited_box(session, values)
            review = make_review(
                session.chart, dataset.revision, decision, reason_text, session.draft.entries
            )
            saved = save_reviewer_review(
                dataset, directory, session.reviewer, review, previous=session.reviews
            )
            groups = _pool_groups(dataset, session.reviewer, saved)
            group_index = groups.index(session.groups[session.group])
            return paint(
                _restore(replace(session, groups=groups, group=group_index, reviews=saved)),
                show,
                "Review gespeichert.",
                reload_reason=True,
            )

        # All callbacks mutate only the session and share Gradio's normal serialized queue.
        callback_options = dict(
            concurrency_id="review", api_visibility="private", show_progress="hidden"
        )
        reviewer.submit(switch_reviewer, [state, reviewer, overlays], outputs, **callback_options)
        group.input(switch_group, [state, group, overlays], outputs, **callback_options)
        side.input(switch_side, [state, side, overlays], outputs, **callback_options)
        previous.click(move_back, [state, overlays], outputs, **callback_options)
        following.click(move_forward, [state, overlays], outputs, **callback_options)
        overlays.input(
            lambda session, show: (
                image_updates(session, show) if session else [gr.skip()] * len(chart_outputs)
            ),
            [state, overlays],
            chart_outputs,
            **callback_options,
        )
        selection.input(
            choose_annotation, [state, selection, overlays], outputs, **callback_options
        )
        images.select(
            click_image,
            [state, overlays],
            outputs,
            trigger_mode="multiple",
            **callback_options,
        )
        new.click(
            lambda session, show: set_mode(session, show, "add"),
            [state, overlays],
            outputs,
            **callback_options,
        )
        recapture.click(
            lambda session, show: set_mode(session, show, "replace"),
            [state, overlays],
            outputs,
            **callback_options,
        )
        cancel.click(
            lambda session, show: paint(replace(session, mode=None, corner=None), show),
            [state, overlays],
            outputs,
            **callback_options,
        )
        remove.click(remove_box, [state, overlays], outputs, **callback_options)
        undo.click(undo_change, [state, overlays, reason], outputs, **callback_options)
        reason.input(
            edit_reason,
            [state, reason],
            [state, notice, *navigation, discard, undo],
            trigger_mode="always_last",
            **callback_options,
        )
        gr.on(
            [field.input for field in form],
            update_box,
            [state, overlays, selection, *form],
            outputs,
            trigger_mode="always_last",
            **callback_options,
        )
        approve.click(
            partial(save, "approved"),
            [state, overlays, reason, *form],
            outputs,
            **callback_options,
        )
        exclude.click(
            partial(save, "excluded"),
            [state, overlays, reason, *form],
            outputs,
            **callback_options,
        )
        discard.click(
            lambda session, show: paint(
                _restore(session), show, "Entwurf verworfen.", reload_reason=True
            ),
            [state, overlays],
            outputs,
            **callback_options,
        )
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Dotted Charts lokal prüfen")
    parser.add_argument(
        "--dataset", required=True, type=Path, help="Lokaler Ordner oder Downloadziel"
    )
    parser.add_argument("--revision", help="HF-Commit-SHA oder lokale Inhaltsreferenz")
    parser.add_argument("--repo", help="Optionales HF-Dataset für den Download dieser Revision")
    parser.add_argument(
        "--reviews-dir", required=True, type=Path, help="Lokaler Ordner für Reviewer-Dateien"
    )
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.repo:
        if args.revision is None:
            parser.error("--repo requires --revision with a full Hugging Face commit SHA")
        dataset = download_dataset(args.repo, args.dataset, revision=args.revision)
    else:
        dataset = load_dataset(args.dataset, revision=args.revision)
    create_app(dataset, args.reviews_dir).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        ssr_mode=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
