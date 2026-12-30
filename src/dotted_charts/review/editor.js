const svgNS = "http://www.w3.org/2000/svg";
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const freshView = () => ({zoom: 1, x: 0.5, y: 0.5});
const classifications = [
    ["visible", "Sichtbar"], ["partial", "Teilweise sichtbar"], ["hard_negative", "Hard Negative"]
];
const decisions = [
    ["", "Nicht abgeschlossen"], ["approved", "Aufnehmen"], ["excluded", "Ausschließen"]
];
const dashes = {visible: "", partial: "7 4", hard_negative: "1 4"};
const handles = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];

function svgElement(name, attributes) {
    const node = document.createElementNS(svgNS, name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
}

function editor(chart, colors, onChange, shareView) {
    const panel = document.createElement("section");
    panel.className = "chart-editor";
    panel.innerHTML = `
        <header class="chart-heading">
            <div class="chart-identity"><h2></h2><small></small></div>
            <div class="review-actions">
                <button type="button" class="icon-button" data-edit="visibility"
                    aria-label="Bounding Boxes ein- oder ausblenden"
                    title="Bounding Boxes ein- oder ausblenden" aria-pressed="true">
                    <svg viewBox="0 0 24 24" aria-hidden="true">
                        <path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z"/>
                        <circle cx="12" cy="12" r="2.5"/>
                    </svg>
                </button>
                <button type="button" class="icon-button" data-edit="reset"
                    aria-label="Ansicht zurücksetzen" title="Ansicht zurücksetzen">
                    <svg viewBox="0 0 24 24" aria-hidden="true">
                        <path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5"/>
                        <rect x="8" y="9" width="8" height="6" rx="1"/>
                    </svg>
                </button>
            </div>
        </header>
        <svg class="chart-viewport" tabindex="0" role="group"><g></g></svg>
        <div class="pattern-tools">
            <div class="pattern-toolbar">
                <label class="editor-field">Pattern <select data-edit="selection"></select></label>
                <div class="review-actions">
                    <button type="button" data-edit="new" aria-pressed="false">Neues Pattern</button>
                    <button type="button" data-edit="remove">Pattern entfernen</button>
                    <button type="button" class="icon-button" data-edit="undo"
                        aria-label="Letzte Änderung rückgängig machen"
                        title="Letzte Änderung rückgängig machen">
                        <svg viewBox="0 0 24 24" aria-hidden="true">
                            <path d="m9 5-5 5 5 5m-5-5h10a5 5 0 0 1 0 10h-2"/>
                        </svg>
                    </button>
                </div>
            </div>
            <div class="pattern-properties">
                <label class="editor-field">Klasse <select data-edit="kind"></select></label>
                <fieldset data-edit="classification"><legend>Einstufung</legend></fieldset>
            </div>
            <fieldset class="pixel-fields">
                <legend>Pixelkoordinaten</legend>
                <div data-edit="coordinates"></div>
            </fieldset>
            <small data-edit="coordinate-error" role="status"></small>
        </div>
        <fieldset class="chart-decision" data-edit="decision"><legend>Review-Entscheidung</legend></fieldset>`;
    panel.querySelector("h2").textContent = chart.role;
    const identity = panel.querySelector("small");
    identity.textContent = chart.id + (chart.reviewer ? ` · Review von ${chart.reviewer}` : "");
    identity.title = identity.textContent;
    const svg = panel.querySelector(".chart-viewport");
    svg.setAttribute("aria-label", `${chart.role}-Chart`);
    const scene = svg.querySelector("g");
    const {width, height} = chart;
    svg.style.aspectRatio = `${width} / ${height}`;
    const layers = svgElement("g", {});
    scene.append(svgElement("image", {href: chart.image, width, height}), layers);
    const control = key => panel.querySelector(`[data-edit="${key}"]`);
    const pattern = control("selection");
    const kind = control("kind");
    kind.replaceChildren(...Object.keys(colors).map(value => new Option(value, value)));
    const grade = control("classification");
    const decisionField = control("decision");
    const fields = ["x_min", "y_min", "x_max", "y_max"].map(key => {
        const label = document.createElement("label");
        const field = document.createElement("input");
        label.className = "editor-field";
        label.textContent = key;
        Object.assign(field, {type: "number", step: 1, min: 0, required: true});
        label.append(field);
        control("coordinates").append(label);
        return field;
    });

    let annotations = chart.annotations;
    let decision = chart.decision;
    let selected = -1;
    let showBoxes = true;
    let drawing = false;
    let drag = null;
    let invalid = false;
    let busy = false;
    let viewport = freshView();
    const history = [];
    const radioGroup = (group, choices, suffix, change) => choices.map(([value, name]) => {
        const label = document.createElement("label");
        label.className = "editor-choice";
        const radio = document.createElement("input");
        Object.assign(radio, {type: "radio", name: `${chart.role}-${suffix}`, value});
        radio.addEventListener("change", () => change(value));
        label.append(radio, name);
        group.append(label);
        return radio;
    });
    const grades = radioGroup(grade, classifications, "grade", value => {
        updateSelected({classification: value});
    });
    const ratings = radioGroup(decisionField, decisions, "decision", value => {
        decision = value;
        onChange();
    });

    const previewRect = svgElement("rect", {
        fill: "none", stroke: colors.temporal_gap, "stroke-width": 2,
        "vector-effect": "non-scaling-stroke", "pointer-events": "none"
    });
    scene.append(previewRect);
    let activeRects = [];
    let gripRects = [];
    let viewWidth = 0;
    let viewHeight = 0;
    let fitScale = 1;
    let frame = 0;

    function positionRect(rect, [left, top, right, bottom]) {
        rect.setAttribute("x", left);
        rect.setAttribute("y", top);
        rect.setAttribute("width", right - left);
        rect.setAttribute("height", bottom - top);
    }

    function positionOverlays(scale) {
        const preview = drag?.preview;
        previewRect.style.display = drawing && preview ? "" : "none";
        if (drawing && preview) positionRect(previewRect, preview);
        if (!activeRects.length) return;

        const box = !drawing && preview ? preview : annotations[selected].bbox;
        activeRects.forEach(rect => positionRect(rect, box));
        if (!gripRects.length) return;
        const [left, top, right, bottom] = box;
        const midX = (left + right) / 2;
        const midY = (top + bottom) / 2;
        const points = [
            [left, top], [midX, top], [right, top], [right, midY],
            [right, bottom], [midX, bottom], [left, bottom], [left, midY]
        ];
        const radius = 4 / scale;
        gripRects.forEach((rect, index) => {
            const [x, y] = points[index];
            positionRect(rect, [x - radius, y - radius, x + radius, y + radius]);
        });
    }

    function renderBoxes() {
        layers.style.display = showBoxes ? "" : "none";
        activeRects = [];
        gripRects = [];
        const boxes = document.createDocumentFragment();
        function renderBox(item, index) {
            const active = selected === index;
            if (active) {
                const outline = svgElement("rect", {
                    fill: "none", stroke: "white", "stroke-width": 6,
                    "vector-effect": "non-scaling-stroke", "pointer-events": "none"
                });
                boxes.append(outline);
                activeRects.push(outline);
            }
            const rect = svgElement("rect", {
                fill: "transparent", stroke: colors[item.kind],
                "vector-effect": "non-scaling-stroke", "stroke-linecap": "round",
                "stroke-width": active ? 3 : 2, "stroke-dasharray": dashes[item.classification],
                "data-index": index, style: "cursor: move"
            });
            positionRect(rect, item.bbox);
            boxes.append(rect);
            if (active) activeRects.push(rect);
        }
        annotations.forEach((item, index) => { if (index !== selected) renderBox(item, index); });
        if (selected !== -1) renderBox(annotations[selected], selected);
        if (selected !== -1 && !drawing) {
            gripRects = handles.map(handle => svgElement("rect", {
                fill: "white", stroke: "#20242b", "vector-effect": "non-scaling-stroke",
                "data-handle": handle, style: `cursor: ${handle}-resize`
            }));
            boxes.append(...gripRects);
        }
        layers.replaceChildren(boxes);
        positionOverlays(fitScale * viewport.zoom);
    }

    // One transform for the image and boxes. Geometry stays in PNG pixels.
    function transform() {
        const scale = fitScale * viewport.zoom;
        return {
            scale,
            x: viewWidth / 2 - viewport.x * width * scale,
            y: viewHeight / 2 - viewport.y * height * scale
        };
    }

    function schedulePaint() {
        if (frame) return;
        frame = requestAnimationFrame(() => {
            frame = 0;
            const {scale, x, y} = transform();
            const value = `translate(${x} ${y}) scale(${scale})`;
            if (scene.getAttribute("transform") !== value) scene.setAttribute("transform", value);
            if (showBoxes) positionOverlays(scale);
        });
    }

    function setView(view) {
        viewport = view.zoom === 1 ? freshView() : {
            zoom: view.zoom, x: clamp(view.x, 0, 1), y: clamp(view.y, 0, 1)
        };
        schedulePaint();
    }

    function viewportPoint(event) {
        const bounds = svg.getBoundingClientRect();
        return {
            x: (event.clientX - bounds.left) * viewWidth / bounds.width,
            y: (event.clientY - bounds.top) * viewHeight / bounds.height
        };
    }

    function browserPoint(event) {
        const point = viewportPoint(event);
        const {scale, x, y} = transform();
        return {x: (point.x - x) / scale, y: (point.y - y) / scale};
    }

    function renderPatterns() {
        pattern.replaceChildren(new Option("Pattern auswählen", "-1"), ...annotations.map(
            (entry, index) => new Option(
                `${index + 1}. ${entry.kind} · ${classifications.find(
                    ([value]) => value === entry.classification
                )[1]}`, String(index)
            )
        ));
    }

    function renderControls(updateFields = true) {
        const item = annotations[selected];
        pattern.value = String(selected);
        pattern.toggleAttribute("data-placeholder", selected === -1);
        kind.toggleAttribute("data-placeholder", !item);
        pattern.disabled = busy || drawing || !annotations.length;
        kind.disabled = busy || drawing || !item;
        kind.value = item?.kind ?? "";
        grade.disabled = busy || drawing || !item;
        grades.forEach(radio => { radio.checked = radio.value === item?.classification; });
        fields.forEach((field, index) => {
            field.disabled = busy || drawing || !item;
            field.max = index % 2 === 0 ? width : height;
            if (updateFields) field.value = item?.bbox[index] ?? "";
        });
        ratings.forEach(radio => { radio.checked = radio.value === decision; });
        decisionField.disabled = busy || drawing || invalid;
        control("new").disabled = busy || drawing;
        control("visibility").disabled = drawing;
        control("new").setAttribute("aria-pressed", String(drawing));
        control("remove").disabled = busy || drawing || !item;
        control("undo").disabled = busy || drawing || !history.length;
        svg.dataset.drawing = String(drawing);
    }

    function clearError() {
        invalid = false;
        control("coordinate-error").textContent = "";
    }

    function select(index) {
        selected = index;
        clearError();
        renderControls();
        renderBoxes();
        onChange();
    }

    function commit(entries, index) {
        if (JSON.stringify(entries) === JSON.stringify(annotations)) return;
        history.push({annotations, selected});
        annotations = entries;
        renderPatterns();
        decision = "";
        select(index);
    }

    function updateSelected(change) {
        if (selected === -1) return;
        const entries = annotations.slice();
        entries[selected] = {...entries[selected], ...change};
        commit(entries, selected);
    }

    function undo() {
        const previous = history.pop();
        if (!previous) return;
        annotations = previous.annotations;
        renderPatterns();
        decision = "";
        select(previous.selected);
    }

    function coordinatesChanged() {
        const box = fields.map(field => field.valueAsNumber);
        const [left, top, right, bottom] = box;
        invalid = !box.every(Number.isInteger) || left < 0 || top < 0 ||
            left >= right || top >= bottom || right > width || bottom > height;
        control("coordinate-error").textContent =
            invalid ? "Vier gültige ganzzahlige XYXY-Koordinaten erforderlich." : "";
        decisionField.disabled = busy || drawing || invalid;
        if (!invalid) updateSelected({bbox: box});
        onChange();
    }

    fields.forEach(field => field.addEventListener("change", coordinatesChanged));
    pattern.addEventListener("change", () => select(Number(pattern.value)));
    kind.addEventListener("change", () => updateSelected({kind: kind.value}));
    control("undo").addEventListener("click", undo);
    control("remove").addEventListener("click", () => {
        commit(annotations.filter((_, index) => index !== selected), -1);
    });
    control("visibility").addEventListener("click", () => {
        showBoxes = !showBoxes;
        control("visibility").setAttribute("aria-pressed", String(showBoxes));
        layers.style.display = showBoxes ? "" : "none";
        if (showBoxes) positionOverlays(fitScale * viewport.zoom);
    });
    control("new").addEventListener("click", () => {
        drawing = true;
        showBoxes = true;
        control("visibility").setAttribute("aria-pressed", "true");
        select(selected);
        svg.focus({preventScroll: true});
    });
    control("reset").addEventListener("click", () => {
        setView(freshView());
        shareView(panel, viewport);
    });

    svg.addEventListener("wheel", event => {
        event.preventDefault();
        if (drag || busy || !viewWidth) return;
        const deltaUnit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewHeight : 1;
        const distance = clamp(event.deltaY * deltaUnit, -160, 160);
        const zoom = clamp(viewport.zoom * Math.exp(-distance * 0.003), 1, 16);
        if (zoom === viewport.zoom) return;
        const point = browserPoint(event);
        const ratio = viewport.zoom / zoom;
        setView({
            zoom,
            x: point.x / width + (viewport.x - point.x / width) * ratio,
            y: point.y / height + (viewport.y - point.y / height) * ratio
        });
        shareView(panel, viewport);
    }, {passive: false});

    svg.addEventListener("pointerdown", event => {
        if (event.button !== 0 || drag || busy || !viewWidth) return;
        const from = browserPoint(event);
        const handle = event.target.dataset.handle;
        const index = event.target.dataset.index;
        if (drawing && (from.x < 0 || from.x > width || from.y < 0 || from.y > height)) return;
        const mode = drawing ? "draw" : handle ? "resize" : index !== undefined ? "move" : "pan";
        if (mode === "pan" && viewport.zoom === 1) return;
        svg.setPointerCapture(event.pointerId);
        svg.focus({preventScroll: true});
        event.preventDefault();
        if (mode === "move" && Number(index) !== selected) select(Number(index));
        drag = {
            mode, handle, from, pointer: event.pointerId, view: viewport,
            start: viewportPoint(event), scale: transform().scale,
            box: annotations[selected]?.bbox
        };
        onChange();
    });

    function previewBox(event) {
        const point = browserPoint(event);
        const {from, mode, handle, box} = drag;
        if (mode === "draw") {
            const x1 = clamp(Math.round(from.x), 0, width);
            const y1 = clamp(Math.round(from.y), 0, height);
            const x2 = clamp(Math.round(point.x), 0, width);
            const y2 = clamp(Math.round(point.y), 0, height);
            return [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
        }
        const [left, top, right, bottom] = box;
        const dx = Math.round(point.x - from.x);
        const dy = Math.round(point.y - from.y);
        if (mode === "move") {
            const x = clamp(dx, -left, width - right);
            const y = clamp(dy, -top, height - bottom);
            return [left + x, top + y, right + x, bottom + y];
        }
        return [
            handle.includes("w") ? clamp(left + dx, 0, right - 1) : left,
            handle.includes("n") ? clamp(top + dy, 0, bottom - 1) : top,
            handle.includes("e") ? clamp(right + dx, left + 1, width) : right,
            handle.includes("s") ? clamp(bottom + dy, top + 1, height) : bottom
        ];
    }

    function pan(event) {
        const point = viewportPoint(event);
        const dx = (point.x - drag.start.x) / drag.scale / width;
        const dy = (point.y - drag.start.y) / drag.scale / height;
        setView({...drag.view, x: drag.view.x - dx, y: drag.view.y - dy});
        shareView(panel, viewport);
    }

    svg.addEventListener("pointermove", event => {
        if (event.pointerId !== drag?.pointer) return;
        if (drag.mode === "pan") {
            pan(event);
        } else {
            drag.preview = previewBox(event);
            schedulePaint();
        }
    });

    svg.addEventListener("pointerup", event => {
        if (event.pointerId !== drag?.pointer) return;
        const {mode, start} = drag;
        const end = viewportPoint(event);
        const moved = end.x !== start.x || end.y !== start.y;
        const box = mode !== "pan" && moved ? previewBox(event) : null;
        if (mode === "pan") pan(event);
        drag = null;
        if (mode === "draw" && box && box[0] < box[2] && box[1] < box[3]) {
            drawing = false;
            commit([...annotations, {kind: "temporal_gap", bbox: box, classification: "visible"}],
                annotations.length);
        } else if (box && mode !== "draw") {
            updateSelected({bbox: box});
        }
        schedulePaint();
        onChange();
    });

    function cancelGesture() {
        if (!drawing && !drag) return;
        const pointer = drag?.pointer;
        drag = null;
        drawing = false;
        if (pointer !== undefined && svg.hasPointerCapture(pointer)) svg.releasePointerCapture(pointer);
        renderControls();
        renderBoxes();
        onChange();
    }
    svg.addEventListener("pointercancel", cancelGesture);
    svg.addEventListener("lostpointercapture", () => { if (drag) cancelGesture(); });
    panel.addEventListener("keydown", event => {
        if (event.key === "Escape") cancelGesture();
    });

    const observer = new ResizeObserver(([entry]) => {
        const {width: w, height: h} = entry.contentRect;
        if (!w || !h) return;
        viewWidth = w;
        viewHeight = h;
        fitScale = Math.min(w / width, h / height);
        svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
        schedulePaint();
    });
    observer.observe(svg);
    renderPatterns();
    renderControls();
    renderBoxes();
    return {
        panel, setView,
        view: () => viewport,
        draft: () => ({id: chart.id, decision, annotations}),
        dirty: () => invalid || decision !== chart.decision ||
            JSON.stringify(annotations) !== JSON.stringify(chart.annotations),
        ready: () => !!decision && !invalid && !drawing && !drag,
        busy: value => { busy = value; renderControls(false); },
        destroy: () => {
            observer.disconnect();
            if (frame) cancelAnimationFrame(frame);
        }
    };
}

let state;
let editors = [];
let busy = false;
let synced = false;
let message = "";
let serial = 0;
const ui = key => element.querySelector(`[data-ui="${key}"]`);
const actionButton = key => element.querySelector(`[data-action="${key}"]`);

function refresh() {
    if (!state) return;
    const complete = state.total === state.completed;
    const saved = state.charts.filter(chart => chart.decision).length;
    const pair = state.charts.length === 2 ? "Paar" : "Control";
    const status = editors.some(item => item.dirty()) ? "mit ungespeichertem Entwurf"
        : saved === state.charts.length ? "abgeschlossen" : "offen";
    ui("position").textContent = `${state.index + 1} / ${state.groups}`;
    ui("progress").textContent =
        `${state.completed} abgeschlossen · ` +
        `${state.approved} aufgenommen · ${state.excluded} ausgeschlossen · ` +
        `${state.total - state.completed} offen · ${pair} ${status}`;
    const ready = editors.every(item => item.ready());
    actionButton("previous").disabled = busy || state.index === 0;
    actionButton("next").disabled = busy || state.index === state.groups - 1;
    actionButton("save").disabled = busy || !ready;
    ui("notice").textContent = message || (busy ? "Review wird geladen …" : !ready
        ? "Es fehlt eine abschließende Entscheidung oder eine Bearbeitung ist noch offen."
        : complete ? "Alle Charts sind abgeschlossen." : "");
}

function receive() {
    if (!props.value) return;
    const incoming = JSON.parse(props.value);
    busy = false;
    message = incoming.error || incoming.navigation_error || "";
    if (!incoming.error) {
        incoming.charts.forEach((chart, index) => {
            chart.image ??= state.charts[index].image;
        });
        editors.forEach(item => item.destroy());
        state = incoming;
        editors = state.charts.map(chart => editor(chart, state.colors, refresh, (panel, view) => {
            if (synced) editors.find(item => item.panel !== panel)?.setView(view);
        }));
        ui("panels").replaceChildren(...editors.map(item => item.panel));
        ui("sync-label").hidden = editors.length !== 2;
        ui("sync").checked = synced;
    } else {
        const panels = ui("panels");
        if (!panels.firstChild) panels.replaceChildren(...editors.map(item => item.panel));
        ui("sync-label").hidden = editors.length !== 2;
        ui("sync").checked = synced;
        editors.forEach(item => item.busy(false));
    }
    refresh();
}

element.addEventListener("change", event => {
    if (event.target !== ui("sync")) return;
    synced = event.target.checked;
    if (synced && editors.length === 2) editors[1].setView(editors[0].view());
});
element.addEventListener("click", event => {
    const action = event.target.closest("[data-action]")?.dataset.action;
    if (!action || !state || busy) return;
    if (action !== "save" && editors.some(item => item.dirty()) &&
        !window.confirm("Ungespeicherte Änderungen verwerfen? Abbrechen bearbeitet den Entwurf weiter.")) {
        return;
    }
    const drafts = action === "save" ? editors.map(item => item.draft()) : null;
    busy = true;
    message = "";
    editors.forEach(item => item.busy(true));
    refresh();
    trigger("review_request", {action, index: state.index, drafts, serial: ++serial});
});
watch("value", receive);
receive();
