import asyncio
import json
import subprocess
from hashlib import sha256
from io import BytesIO

import gradio as gr
import pytest
from gradio.state_holder import SessionState
from PIL import Image

from dotted_charts.data.dataset import Chart, ChartGroup, Dataset, rgb_hash
from dotted_charts.rendering.annotations import AnnotationProposal
from dotted_charts.review.app import create_app, reviewer_name
from dotted_charts.review.store import load_review_pool


@pytest.fixture
def workspace(tmp_path):
    buffer = BytesIO()
    Image.new("RGB", (300, 180)).save(buffer, "PNG")
    png = buffer.getvalue()
    root = tmp_path / "dataset"
    (root / "images").mkdir(parents=True)

    def chart(name, role):
        path = f"images/{name}.png"
        (root / path).write_bytes(png)
        proposals = (
            (
                AnnotationProposal("workload_change", "injected", (10, 10, 80, 60)),
                AnnotationProposal("outlier", "natural", (30, 40, 100, 110)),
            )
            if role == "modified"
            else ()
        )
        return Chart(
            name,
            role,
            path,
            300,
            180,
            sha256(png).hexdigest(),
            proposals,
            rgb_hash(png, name, 300, 180),
        )

    dataset = Dataset(
        (
            ChartGroup(
                "pair",
                "group",
                None,
                (chart("changed", "modified"), chart("source", "original")),
            ),
            ChartGroup(None, "group", None, (chart("control", "control"),)),
        ),
        {"group": "train"},
        root,
    )
    return dataset, root / "reviews.jsonl"


def driver(app):
    state = SessionState(app)

    async def send(action=None, *, index=0, drafts=None):
        event = "load" if action is None else "review_request"
        fn = next(fn for fn in app.fns.values() if fn.targets[0][1] == event)
        target = next((block for block in app.blocks.values() if isinstance(block, gr.HTML)), None)
        payload = gr.EventData(target, {"action": action, "index": index, "drafts": drafts})
        result = await app.process_api(
            fn, [] if action is None else [None], state=state, event_data=payload
        )
        return json.loads(result["data"][1])

    return send


def draft(chart_id, decision, annotations=None):
    return {"id": chart_id, "decision": decision, "annotations": annotations or []}


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("approved", "approved"),
        ("approved", "excluded"),
        ("excluded", "approved"),
        ("excluded", "excluded"),
    ],
)
def test_save_pair_once_then_open_control_and_resume(workspace, left, right):
    dataset, directory = workspace
    send = driver(create_app(dataset, directory, "Reviewer One"))

    async def review():
        opened = await send()
        assert opened["completed"] == 0
        assert [chart["id"] for chart in opened["charts"]] == ["source", "changed"]
        refused = await send("save", drafts=[draft("source", left), draft("changed", "")])
        assert "final decision" in refused["error"]
        assert not directory.exists()
        next_group = await send("save", drafts=[draft("source", left), draft("changed", right)])
        assert next_group["completed"] == 2
        assert next_group["approved"] == (left, right).count("approved")
        assert next_group["excluded"] == (left, right).count("excluded")
        assert [chart["role"] for chart in next_group["charts"]] == ["Control"]
        again = driver(create_app(dataset, directory, "Reviewer Two"))
        assert (await again())["index"] == 1
        completed = await again("save", index=1, drafts=[draft("control", "approved")])
        assert completed["completed"] == 3

    asyncio.run(review())
    saved = load_review_pool(dataset, directory)
    assert (saved["source"].decision, saved["changed"].decision) == (left, right)
    assert saved["source"].annotations == ()
    assert saved["source"].reviewer == "Reviewer One"
    assert saved["control"].reviewer == "Reviewer Two"


def test_navigation_reopens_the_saved_review_and_correction_preserves_the_partner(workspace):
    dataset, directory = workspace

    async def review():
        initial = driver(create_app(dataset, directory, "Original Reviewer"))
        await initial()
        entries = [
            {
                "kind": "cluster",
                "bbox": [40, 20, 90, 60],
                "classification": "visible",
                "proposal_index": None,
                "origin": "manual",
            }
        ]
        await initial(
            "save", drafts=[draft("source", "approved", entries), draft("changed", "excluded")]
        )
        previous = load_review_pool(dataset, directory)
        correction = driver(create_app(dataset, directory, "Second Reviewer"))
        assert (await correction())["index"] == 1
        opened = await correction("previous", index=1)
        assert [chart["decision"] for chart in opened["charts"]] == ["approved", "excluded"]
        assert opened["charts"][0]["reviewer"] == "Original Reviewer"
        assert opened["charts"][0]["annotations"] == entries
        await correction("next", drafts=[draft("source", "excluded")])
        assert load_review_pool(dataset, directory) == previous
        await correction("previous", index=1)
        entries[0]["bbox"] = [55, 30, 110, 75]
        rejected = await correction(
            "save", drafts=[draft("source", "", entries), draft("changed", "excluded")]
        )
        assert "error" in rejected
        assert load_review_pool(dataset, directory) == previous
        await correction(
            "save", drafts=[draft("source", "approved", entries), draft("changed", "excluded")]
        )
        saved = load_review_pool(dataset, directory)
        assert saved["source"].annotations[0].bbox == (55, 30, 110, 75)
        assert saved["source"].reviewer == "Second Reviewer"
        assert saved["changed"] == previous["changed"]

    asyncio.run(review())


def test_origins_survive_editing_saving_and_reopening(workspace):
    dataset, path = workspace

    async def review():
        send = driver(create_app(dataset, path, "Reviewer"))
        opened = await send()
        injected, detected = opened["charts"][1]["annotations"]
        assert [injected["origin"], detected["origin"]] == ["injected", "natural"]
        injected.update(kind="cluster", bbox=[20, 20, 110, 75], classification="partial")
        detected.update(classification="hard_negative")
        manual = {"kind": "temporal_gap", "bbox": [10, 10, 80, 60], "classification": "visible"}

        async def save(entries):
            return await send(
                "save", drafts=[draft("source", "approved"), draft("changed", "approved", entries)]
            )

        rejected = await save([{**injected, "proposal_index": 2}])
        assert "error" in rejected
        assert not path.exists()
        saved = await save([detected, manual, injected])
        assert saved["index"] == 1
        reload = driver(create_app(dataset, path, "Reviewer"))
        assert (await reload())["index"] == 1
        reopened = await reload("previous", index=1)
        assert reopened["charts"][1]["annotations"] == [
            detected,
            {**manual, "origin": "manual", "proposal_index": None},
            injected,
        ]

    asyncio.run(review())


def test_git_identity_comes_from_the_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    subprocess.run(["git", "init", "--quiet", tmp_path], check=True)
    with pytest.raises(ValueError, match="user.name"):
        reviewer_name(tmp_path)
    subprocess.run(["git", "config", "user.name", "Reviewer Ö"], cwd=tmp_path, check=True)
    assert reviewer_name(tmp_path) == "Reviewer Ö"


def test_changed_png_prevents_saving_both_charts(workspace):
    dataset, directory = workspace
    send = driver(create_app(dataset, directory, "Reviewer"))

    async def review():
        await send()
        group = dataset.groups[0]
        (dataset.source / group.charts[0].path).write_bytes(b"changed externally")
        result = await send(
            "save", drafts=[draft("source", "approved"), draft("changed", "excluded")]
        )
        assert "checksum" in result["error"]
        assert load_review_pool(dataset, directory) == {}

    asyncio.run(review())


def test_failed_navigation_preserves_conflict_baseline(workspace):
    dataset, path = workspace
    (control,) = dataset.groups[1].charts
    send = driver(create_app(dataset, path, "First Reviewer"))

    async def review():
        opened = await send()
        assert [chart["decision"] for chart in opened["charts"]] == ["", ""]
        other = driver(create_app(dataset, path, "Second Reviewer"))
        await other()
        await other("save", drafts=[draft("source", "excluded"), draft("changed", "approved")])
        external = load_review_pool(dataset, path)
        assert set(external) == {"source", "changed"}

        image = dataset.source / control.path
        png = image.read_bytes()
        image.unlink()
        assert "error" in await send("next")
        image.write_bytes(png)
        stale = await send(
            "save", drafts=[draft("source", "approved"), draft("changed", "excluded")]
        )
        assert "changed on disk" in stale.get("error", "")
        assert load_review_pool(dataset, path) == external

    asyncio.run(review())


def test_failed_advance_returns_the_saved_pair_and_reports_navigation_error(workspace):
    dataset, path = workspace
    (control,) = dataset.groups[1].charts
    send = driver(create_app(dataset, path, "Reviewer"))

    async def review():
        await send()
        image = dataset.source / control.path
        png = image.read_bytes()
        image.unlink()
        saved = await send(
            "save", drafts=[draft("source", "approved"), draft("changed", "excluded")]
        )
        assert set(load_review_pool(dataset, path)) == {"source", "changed"}
        assert "error" not in saved
        assert saved["navigation_error"]
        assert saved["index"] == 0
        assert saved["completed"] == 2
        assert [chart["decision"] for chart in saved["charts"]] == ["approved", "excluded"]

        image.write_bytes(png)
        assert (await send("next"))["index"] == 1

    asyncio.run(review())
