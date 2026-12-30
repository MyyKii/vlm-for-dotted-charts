"""Local Gradio dashboard for the shared dotted chart review pool."""

import argparse
import json
import subprocess
from base64 import b64encode
from pathlib import Path

import gradio as gr

from dotted_charts.data.dataset import (
    ChartGroup,
    Dataset,
    Review,
    download_dataset,
    load_dataset,
    load_review_pool,
    read_chart_png,
    save_group_reviews,
)
from dotted_charts.rendering.annotations import PATTERN_COLORS
from dotted_charts.review.annotations import make_review, open_annotations

_ROLES = {"original": "Original", "modified": "Modified", "control": "Control"}
_TEMPLATE = """
<nav class="review-nav" aria-label="Chart-Navigation">
    <div class="review-actions">
        <button type="button" data-action="previous">Zurück</button>
        <button type="button" data-action="next">Weiter</button>
    </div>
    <div class="review-progress">
        <strong data-ui="position"></strong>
        <span data-ui="progress"></span>
    </div>
    <label class="editor-choice" data-ui="sync-label">
        <input type="checkbox" data-ui="sync"> Zoom und Pan koppeln
    </label>
</nav>
<div class="review-panels" data-ui="panels"></div>
<footer class="review-footer">
    <button type="button" data-action="save" disabled>Speichern und weiter</button>
    <span data-ui="notice" role="status" aria-live="polite"></span>
</footer>
"""
_CSS = """
.review-shell {
    --control-height: 2.45rem;
    --control-radius: var(--radius-md, .5rem);
    --review-muted: color-mix(in srgb, var(--body-text-color) 76%, var(--body-background-fill));
    width: 100%;
    padding: clamp(.75rem, 2vw, 2rem);
    color: var(--body-text-color);
    font-size: .9rem;
    line-height: 1.4;
}
.review-shell *, .review-shell *::before, .review-shell *::after { box-sizing: border-box; }
.review-nav, .review-footer, .chart-heading, .review-actions {
    display: flex; flex-wrap: wrap; align-items: center; gap: .55rem;
}
.review-nav, .review-footer, .chart-heading { justify-content: space-between; gap: .75rem 1rem; }
.review-nav, .review-footer { padding-block: .85rem; }
.review-nav { border-bottom: 1px solid var(--border-color-primary); }
.review-footer { border-top: 1px solid var(--border-color-primary); justify-content: flex-start; }
.review-progress { display: flex; flex-wrap: wrap; gap: .3rem .85rem; flex: 1 1 18rem; }
.review-progress span, .chart-identity small, .review-footer span {
    color: var(--review-muted);
}
.review-progress strong { font-variant-numeric: tabular-nums; }
.review-panels {
    display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr);
    gap: clamp(1.25rem, 3vw, 2.75rem); margin-block: 1.25rem;
}
.chart-editor {
    display: grid; grid-template-columns: minmax(0, 1fr); align-content: start; gap: 1rem;
}
.chart-heading { flex-wrap: nowrap; }
.chart-heading .review-actions { flex-wrap: nowrap; }
.chart-identity { min-width: 0; }
.chart-identity h2 {
    margin: 0; font-size: 1.15rem; line-height: 1.25; font-weight: 650;
}
.chart-identity small {
    display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    font-size: .8rem;
}
.chart-viewport {
    display: block; width: 100%; height: auto; min-height: 14rem; max-height: min(58vh, 37rem);
    border-radius: var(--control-radius); outline: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary); touch-action: none; user-select: none;
    cursor: grab; overflow: hidden;
}
.chart-viewport[data-drawing="true"] { cursor: crosshair; }
.pattern-tools { display: grid; gap: .9rem; }
.pattern-toolbar, .pattern-properties {
    display: flex; flex-wrap: wrap; align-items: end; gap: .65rem 1rem;
}
.pattern-toolbar > .editor-field { flex: 1 1 10rem; min-width: 0; }
.pattern-properties > .editor-field { flex: 0 1 10rem; min-width: 9rem; }
.chart-editor fieldset { margin: 0; padding: 0; border: 0; min-width: 0; }
.chart-editor legend, .editor-field { font-size: .8rem; font-weight: 600; }
.chart-editor legend { margin-bottom: .3rem; padding: 0; }
.chart-editor fieldset:has(.editor-choice) {
    display: flex; flex-wrap: wrap; gap: .3rem .45rem;
}
.editor-field { display: grid; gap: .3rem; }
.pixel-fields > div {
    display: grid; grid-template-columns: repeat(4, minmax(0, 5.5rem)); gap: .5rem;
}
[data-edit="coordinate-error"]:empty { display: none; }
.chart-editor .chart-decision { border-top: 1px solid var(--border-color-primary); }
.chart-decision legend { padding-right: .55rem; }
.review-shell button, .review-shell select, .review-shell input[type="number"], .editor-choice {
    min-height: var(--control-height);
    padding: .35rem .65rem;
    border: 1px solid var(--input-border-color);
    border-radius: var(--control-radius);
    font: inherit;
    color: var(--body-text-color);
    background: var(--input-background-fill);
}
.review-shell select, .review-shell input[type="number"] {
    width: 100%; min-width: 0; font-weight: 400;
}
.review-shell select { appearance: auto; }
.review-shell select option {
    color: var(--body-text-color); background: var(--input-background-fill);
}
.review-shell select[data-placeholder] { color: var(--review-muted); }
.review-shell button { cursor: pointer; white-space: nowrap; }
.review-shell button, .editor-choice { background: var(--button-secondary-background-fill); }
.review-shell button:hover:not(:disabled), .editor-choice:hover:not(:has(:disabled)) {
    background: var(--button-secondary-background-fill-hover);
    border-color: var(--input-border-color-hover);
}
.review-shell :is(select, input[type="number"]):hover:not(:disabled) {
    border-color: var(--input-border-color-hover);
}
.review-shell :is(button, select, input, .chart-viewport):focus-visible {
    outline: 2px solid var(--color-accent);
    outline-offset: 2px;
}
.review-shell :is(button, select, input):disabled, .editor-choice:has(:disabled) {
    color: var(--review-muted);
    background: var(--background-fill-secondary);
    cursor: default;
}
.review-shell [aria-pressed="true"], .editor-choice:has(:checked) {
    border-color: var(--color-accent);
    background: var(--color-accent-soft);
    color: var(--body-text-color);
}
.editor-choice { display: inline-flex; gap: .4rem; align-items: center; cursor: pointer; }
.editor-choice input { accent-color: var(--color-accent); margin: 0; }
.editor-choice[hidden] { display: none; }
.review-shell .icon-button {
    display: inline-grid; place-items: center; width: var(--control-height); padding: 0;
}
.icon-button svg {
    display: block; width: 1.15rem; height: 1.15rem;
    fill: none; stroke: currentColor; stroke-width: 1.75;
    stroke-linecap: round; stroke-linejoin: round;
}
.review-footer button:not(:disabled) {
    background: var(--color-accent-soft);
    border-color: var(--color-accent);
    font-weight: 650;
}
.review-footer button:hover:not(:disabled) {
    background: var(--button-secondary-background-fill-hover);
}
@media (max-width: 760px) {
    .review-panels { grid-auto-flow: row; grid-auto-columns: minmax(0, 1fr); gap: 1.75rem; }
}
"""


def reviewer_name(checkout: Path) -> str:
    result = subprocess.run(
        ["git", "config", "user.name"], cwd=checkout, capture_output=True, text=True, check=False
    )
    if result.returncode or not result.stdout.strip():
        raise ValueError("Kein Git-Reviewer-Name konfiguriert. Setze git config user.name.")
    return result.stdout.strip()


def next_open_group(groups: tuple[ChartGroup, ...], reviews: dict[str, Review], start: int) -> int:
    for offset in range(len(groups)):
        index = (start + offset) % len(groups)
        if any(chart.id not in reviews for chart in groups[index].charts):
            return index
    return start % len(groups)


def create_app(dataset: Dataset, directory: Path, reviewer: str) -> gr.Blocks:
    """Load one validated dataset into a local pair-review workspace."""
    load_review_pool(dataset, directory)
    groups = dataset.groups
    total = sum(len(group.charts) for group in groups)

    def charts_at(index):
        return sorted(groups[index].charts, key=lambda chart: chart.role == "modified")

    def view(index, reviews, serial=0):
        charts = []
        for chart in charts_at(index):
            saved = reviews.get(chart.id)
            png = b64encode(read_chart_png(dataset, chart)).decode("ascii")
            charts.append(
                {
                    "id": chart.id,
                    "role": _ROLES[chart.role],
                    "width": chart.width,
                    "height": chart.height,
                    "image": f"data:image/png;base64,{png}",
                    "decision": saved.decision if saved else "",
                    "reviewer": saved.reviewer if saved else "",
                    "annotations": open_annotations(chart, saved),
                }
            )
        included = sum(review.decision == "approved" for review in reviews.values())
        return json.dumps(
            {
                "serial": serial,
                "index": index,
                "groups": len(groups),
                "total": total,
                "completed": len(reviews),
                "approved": included,
                "excluded": len(reviews) - included,
                "charts": charts,
                "colors": PATTERN_COLORS,
            }
        )

    def load():
        reviews = load_review_pool(dataset, directory)
        index = next_open_group(groups, reviews, 0)
        return (index, reviews), view(index, reviews)

    def request(session, event: gr.EventData):
        if session is None:
            return load()
        index, reviews = session
        serial = getattr(event, "serial", 0)
        try:
            if event.index != index:
                raise ValueError("Dieser Entwurf gehört zu einer anderen Chart-Gruppe.")
            if event.action == "save":
                charts = charts_at(index)
                drafts = event.drafts
                if not isinstance(drafts, list) or len(drafts) != len(charts):
                    raise ValueError("Der Entwurf muss jeden Chart der Gruppe enthalten.")
                records = [
                    make_review(chart, dataset.revision, reviewer, draft, reviews.get(chart.id))
                    for chart, draft in zip(charts, drafts, strict=True)
                ]
                reviews = save_group_reviews(
                    dataset, directory, groups[index], records, previous=reviews
                )
                if len(reviews) < total:
                    index = next_open_group(groups, reviews, index + 1)
            elif event.action in ("previous", "next"):
                target = index + (-1 if event.action == "previous" else 1)
                if not 0 <= target < len(groups):
                    raise ValueError("Diese Chart-Gruppe ist nicht verfügbar.")
                reviews = load_review_pool(dataset, directory)
                index = target
            else:
                raise ValueError("Ungültige Review-Aktion.")
            return (index, reviews), view(index, reviews, serial)
        except (AttributeError, OSError, ValueError) as error:
            return session, json.dumps({"error": str(error), "serial": serial})

    with gr.Blocks(title="Dotted Charts Review", fill_width=True, analytics_enabled=False) as app:
        session = gr.State()
        workspace = gr.HTML(
            html_template=f'<section class="review-shell">{_TEMPLATE}</section>',
            js_on_load=Path(__file__).with_name("editor.js").read_text(encoding="utf-8"),
            css_template=_CSS,
            container=False,
        )
        app.load(
            load, outputs=[session, workspace], api_visibility="private", show_progress="hidden"
        )
        workspace.review_request(
            request, session, [session, workspace], api_visibility="private", show_progress="hidden"
        )
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Dotted Charts lokal prüfen")
    parser.add_argument(
        "--dataset", required=True, type=Path, help="Lokaler Ordner oder Downloadziel"
    )
    parser.add_argument("--revision", help="HF-Commit-SHA oder lokale Inhaltsreferenz")
    parser.add_argument("--repo", help="Optionales HF-Dataset für den Download dieser Revision")
    parser.add_argument("--reviews-dir", required=True, type=Path, help="Ordner mit reviews.jsonl")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.repo and not args.revision:
        parser.error("--repo requires --revision with a full Hugging Face commit SHA")

    try:
        reviewer = reviewer_name(Path.cwd())
        dataset = (
            download_dataset(args.repo, args.dataset, revision=args.revision)
            if args.repo
            else load_dataset(args.dataset, revision=args.revision)
        )
        app = create_app(dataset, args.reviews_dir, reviewer)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    app.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        ssr_mode=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
