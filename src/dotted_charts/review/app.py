"""Local Gradio dashboard for the shared dotted chart review pool."""

import argparse
import json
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
from dotted_charts.rendering.annotations import draw_overlay
from dotted_charts.review.annotations import (
    DraftAnnotation,
    Point,
    annotation_at,
    box_from_clicks,
    displayed_image_point,
    edit_annotation,
    make_review,
    open_annotations,
)

_UNSAVED = "Änderungen sind ungespeichert. Speichere oder verwirf den Entwurf vor dem Wechsel."
_UNAPPLIED_BOX = "Übernimm zuerst die Änderungen an der ausgewählten Box oder verwirf den Entwurf."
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
_IMAGE_CLICK_JS = """() => {
    const root = document.querySelector('#review-images');
    root.addEventListener('click', event => {
        const image = event.target.closest('#review-original img, #review-modified img');
        if (!image) return;
        const rect = image.getBoundingClientRect();
        const input = document.querySelector('#review-image-click textarea');
        input.value = JSON.stringify([
            image.closest('#review-modified') ? 1 : 0,
            event.clientX - rect.left, event.clientY - rect.top, rect.width, rect.height
        ]);
        input.dispatchEvent(new Event('input', {bubbles: true}));
    });
}"""


@dataclass(frozen=True)
class Session:
    reviewer: str
    groups: tuple[ChartGroup, ...]
    reviews: dict[str, tuple[str, Review]]
    read_only: bool
    group: int = 0
    side: int = 0
    entries: tuple[DraftAnnotation, ...] = ()
    selected: int | None = None
    mode: Literal["select", "add", "replace"] = "select"
    corner: Point | None = None
    changed: bool = False
    form_dirty: bool = False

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
        return self.changed or self.form_dirty or self.corner is not None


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
        entries=open_annotations(chart, saved),
        selected=None,
        mode="select",
        corner=None,
        changed=False,
        form_dirty=False,
    )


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
    dataset: Dataset, chart: Chart, entries: tuple[DraftAnnotation, ...], overlays: bool
) -> Image.Image:
    png = read_chart_png(dataset, chart)
    if overlays:
        png = draw_overlay(png, entries)
    with Image.open(BytesIO(png)) as image:
        return image.convert("RGB")


def _edit_ready(session: Session) -> None:
    if not session.editable:
        raise ValueError("Dieser Chart ist schreibgeschützt oder nicht verfügbar.")


def _form_ready(session: Session) -> None:
    if session.form_dirty:
        raise ValueError(_UNAPPLIED_BOX)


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
            overlays = gr.Checkbox(value=True, label="Overlays anzeigen")
        with gr.Row(elem_id="review-images"):
            left = gr.Image(
                label="Original",
                interactive=False,
                format="png",
                buttons=[],
                min_width=220,
                elem_id="review-original",
            )
            right = gr.Image(
                label="Modifiziert",
                interactive=False,
                format="png",
                buttons=[],
                min_width=220,
                visible=False,
                elem_id="review-modified",
            )
        image_click = gr.Textbox(visible="hidden", interactive=True, elem_id="review-image-click")
        with gr.Row():
            side = gr.Radio(label="Aktiver Chart", interactive=False)
            status = gr.Markdown()
        notice = gr.Markdown("Wähle deine Reviewer-Kennung.")
        with gr.Row():
            selection = gr.Dropdown(label="Annotation", interactive=False)
            select_button = gr.Button("Box wählen", interactive=False)
            new = gr.Button("Box hinzufügen", interactive=False)
            recapture = gr.Button("Box neu setzen", interactive=False)
            remove = gr.Button("Box verwerfen / löschen", interactive=False)
        with gr.Row():
            kind = gr.Dropdown(
                ["temporal_gap", "batching"], label="Pattern-Klasse", interactive=False
            )
            classification = gr.Dropdown(_CLASSIFICATIONS, label="Einstufung", interactive=False)
            coordinates = [
                gr.Number(label=name, interactive=False, min_width=85)
                for name in ("x_min", "y_min", "x_max", "y_max")
            ]
            apply = gr.Button("Box übernehmen", interactive=False)
        reason = gr.Textbox(label="Review-Begründung", interactive=False)
        with gr.Row():
            approve = gr.Button("Freigeben und speichern", variant="primary", interactive=False)
            exclude = gr.Button("Ausschließen und speichern", interactive=False)
            discard = gr.Button("Entwurf verwerfen", interactive=False)

        navigation = [reviewer, group, side, previous, following]
        form = [kind, classification, *coordinates]
        actions = [select_button, new, recapture, remove, apply, approve, exclude, discard]
        outputs = [
            state,
            summary,
            left,
            right,
            status,
            notice,
            selection,
            reason,
            *navigation,
            *form,
            *actions,
        ]

        def image_updates(session, show):
            updates = []
            for index, chart in enumerate(session.charts):
                saved = session.review_for(chart)
                entries = (
                    session.entries if index == session.side else open_annotations(chart, saved)
                )
                chart_status = _STATUS[saved.decision] if saved else "Offen"
                label = f"{_ROLES[chart.role]} · {chart.id} · {chart_status}"
                updates.append(
                    gr.update(
                        value=_image(dataset, chart, entries, show), label=label, visible=True
                    )
                )
            if not updates:
                updates.append(gr.update(value=None, label="Chart", visible=True))
            if len(updates) == 1:
                updates.append(gr.update(value=None, visible=False))
            return updates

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
            if session.dirty:
                parts.append(_UNSAVED)
            if session.mode != "select":
                parts.append(
                    "Klicke die zweite Ecke." if session.corner else "Klicke die erste Ecke."
                )
            if message:
                parts.append(message)
            return " ".join(parts)

        def form_values(session):
            if session.selected is None:
                return (None,) * 6
            item = session.entries[session.selected]
            return (item.kind, item.classification or "pending", *(item.bbox or (None,) * 4))

        def paint(session, show, message="", *, reload_reason=False):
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
                for index, item in enumerate(session.entries)
            ]
            editable = session.editable
            form_enabled = editable and session.selected is not None
            saved = session.review_for(session.chart) if session.charts else None
            label = f"Reviewer: {session.reviewer}"
            if session.charts:
                label += f" · {session.chart.id} · {_STATUS[saved.decision] if saved else 'Offen'}"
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
                gr.update(choices=choices, value=session.selected, interactive=bool(choices)),
                gr.update(value=saved.reason if saved else "", interactive=editable)
                if reload_reason
                else gr.skip(),
                *navigation_updates(session),
                *(
                    gr.update(value=value, interactive=form_enabled)
                    for value in form_values(session)
                ),
                *(
                    gr.update(interactive=value)
                    for value in (
                        editable,
                        editable,
                        form_enabled,
                        form_enabled,
                        form_enabled,
                        editable,
                        editable,
                        editable and (session.dirty or session.mode != "select"),
                    )
                ),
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
            _form_ready(session)
            if index is not None and not 0 <= index < len(session.entries):
                raise ValueError("Ungültige Annotationsauswahl.")
            return paint(replace(session, selected=index, mode="select", corner=None), show)

        def set_mode(session, show, mode):
            _edit_ready(session)
            _form_ready(session)
            if mode == "replace" and session.selected is None:
                raise ValueError("Wähle zuerst eine Annotation aus.")
            return paint(replace(session, mode=mode, corner=None), show)

        def click_image(session, show, payload):
            if session is None or not session.charts:
                return [gr.skip()] * len(outputs)
            panel, *geometry = json.loads(payload)
            if type(panel) is not int or not 0 <= panel < len(session.charts):
                raise ValueError("Ungültige Chart-Auswahl.")
            point = displayed_image_point(session.charts[panel], geometry)
            if point is None:
                return [gr.skip()] * len(outputs)
            _form_ready(session)
            switched = panel != session.side
            if switched:
                session = navigate(session, session.group, panel)
            if session.mode == "select":
                return paint(
                    replace(session, selected=annotation_at(session.entries, point)),
                    show,
                    reload_reason=switched,
                )
            _edit_ready(session)
            if session.corner is None:
                return paint(replace(session, corner=point), show)
            box = box_from_clicks(session.chart, session.corner, point)
            index = session.selected if session.mode == "replace" else None
            old = session.entries[index] if index is not None else None
            entries = edit_annotation(
                session.entries,
                index,
                session.chart,
                old.kind if old else "temporal_gap",
                old.classification if old else None,
                box,
            )
            return paint(
                replace(
                    session,
                    entries=entries,
                    selected=index if index is not None else len(entries) - 1,
                    changed=True,
                    mode="select",
                    corner=None,
                ),
                show,
            )

        def mark_input(session, *, box):
            _edit_ready(session)
            session = replace(session, form_dirty=True) if box else replace(session, changed=True)
            return [
                session,
                hint(session),
                *navigation_updates(session),
                gr.update(interactive=True),
            ]

        def apply_box(session, show, pattern, decision, left_x, top_y, right_x, bottom_y):
            _edit_ready(session)
            if session.selected is None:
                raise ValueError("Wähle zuerst eine Annotation aus.")
            entries = edit_annotation(
                session.entries,
                session.selected,
                session.chart,
                pattern,
                None if decision == "pending" else decision,
                (left_x, top_y, right_x, bottom_y),
            )
            return paint(replace(session, entries=entries, changed=True, form_dirty=False), show)

        def remove_box(session, show):
            _edit_ready(session)
            _form_ready(session)
            index = session.selected
            if index is None:
                raise ValueError("Wähle zuerst eine Annotation aus.")
            entries = (*session.entries[:index], *session.entries[index + 1 :])
            return paint(
                replace(
                    session,
                    entries=entries,
                    selected=None,
                    changed=True,
                    mode="select",
                    corner=None,
                ),
                show,
            )

        def save(decision, session, show, reason_text, pattern, visibility, x1, y1, x2, y2):
            _edit_ready(session)
            # The save click may arrive before the browser delivers a form input event.
            if (pattern, visibility, x1, y1, x2, y2) != form_values(session):
                raise ValueError(_UNAPPLIED_BOX)
            _form_ready(session)
            if session.corner is not None:
                raise ValueError(
                    "Schließe zuerst die Box mit einem zweiten Klick ab oder wechsle zur Auswahl."
                )
            review = make_review(
                session.chart, dataset.revision, decision, reason_text, session.entries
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
                image_updates(session, show) if session else [gr.skip(), gr.skip()]
            ),
            [state, overlays],
            [left, right],
            **callback_options,
        )
        selection.input(
            choose_annotation, [state, selection, overlays], outputs, **callback_options
        )
        app.load(None, js=_IMAGE_CLICK_JS, api_visibility="private")
        image_click.input(click_image, [state, overlays, image_click], outputs, **callback_options)
        select_button.click(
            lambda session, show: set_mode(session, show, "select"),
            [state, overlays],
            outputs,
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
        remove.click(remove_box, [state, overlays], outputs, **callback_options)
        dirty_outputs = [state, notice, *navigation, discard]
        reason.input(partial(mark_input, box=False), [state], dirty_outputs, **callback_options)
        gr.on(
            [field.input for field in form],
            partial(mark_input, box=True),
            [state],
            dirty_outputs,
            **callback_options,
        )
        apply.click(apply_box, [state, overlays, *form], outputs, **callback_options)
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
