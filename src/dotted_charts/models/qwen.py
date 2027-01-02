"""Backend-independent prompts, targets, examples, and predictions for Qwen."""

import json
import re
from collections.abc import Sequence

from dotted_charts.data.patterns import PATTERN_KINDS
from dotted_charts.data.samples import Sample, index_samples
from dotted_charts.models.image_space import XYXY, ImageTransform
from dotted_charts.models.predictions import (
    ChartPrediction,
    _is_finite_number,
    _unique_json_keys,
    validate_predictions,
)

PROMPT_VERSION = "dotted-charts-en-v3"
BASE_PROMPT = """Locate visible patterns in the plotted events of a process-mining dotted chart.
The horizontal axis is time. Each horizontal row is a case.
Use these labels:
- temporal_gap: an interval with no events across the plotted case rows that stands
  out relative to nearby event spacing. Ordinary spacing between events does not
  qualify. Include a gap that is partly visible at a plot edge only if it is
  clearly recognizable from the visible event context. Box the visible time span
  of the gap between its boundaries. If it extends beyond the plot, clip it at
  the plot edge. Use the full height of the plotted case area.
- batching: events from several cases executed at nearly the same time. Box the
  participating visible markers, including their radii, from the earliest to the
  latest participating event and from the topmost to the bottommost participating row.
- cluster: a compact, connected concentration of events across nearby case rows and
  timestamps that is visibly denser than its surroundings and the chart overall.
  Enclose the markers that form the concentration, including their radii.
- outlier: an event unusually isolated from the other plotted events, such as a
  delayed final event in a case. Center the box on that marker, with width and height
  each equal to two marker diameters, clipped to the plot.
- workload_change: a clear, sustained change in the arrival rate of cases, judged by their
  first events. Increases and decreases may be abrupt or gradual. A temporary change can
  have two transitions. Ordinary fluctuations, isolated gaps and brief bursts alone do
  not qualify. For each transition, enclose the visible first-event markers of both
  local trends, including their radii. Use only the starts that describe that transition.
Use one XYXY box per recognizable instance, including clearly recognizable partial patterns.
Coordinates are normalized to 0–1000 across
the input image, with the origin at the top left. Return only JSON in this format:
{"patterns":[{"label":"temporal_gap","bbox_2d":[120,80,260,900]}]}
Return {"patterns":[]} if there is no visible pattern."""
CHART_REQUEST = "Locate the patterns in this chart."


def chart_message() -> dict:
    return {
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": CHART_REQUEST}],
    }


def few_shot_samples(samples: Sequence[Sample], chart_ids: Sequence[str]) -> tuple[Sample, ...]:
    indexed = index_samples(samples)
    if len(set(chart_ids)) != len(chart_ids):
        raise ValueError("Few-shot chart IDs must be distinct")
    result = []
    for chart_id in chart_ids:
        sample = indexed.get(chart_id)
        if sample is None or sample.split != "train":
            raise ValueError(f"Few-shot chart {chart_id!r} must be an approved training sample")
        result.append(sample)
    return tuple(result)


def json_target(sample: Sample, transform: ImageTransform) -> str:
    width, height = transform.input_size
    annotations = sorted(
        sample.positive_annotations, key=lambda a: (PATTERN_KINDS.index(a.kind), a.bbox)
    )
    return json.dumps(
        {
            "patterns": [
                {
                    "label": annotation.kind,
                    "bbox_2d": [
                        value / dimension * 1000
                        for value, dimension in zip(
                            transform.to_input(annotation.bbox), (width, height) * 2, strict=True
                        )
                    ],
                }
                for annotation in annotations
            ]
        },
        separators=(",", ":"),
        allow_nan=False,
    )


def _response_object(pairs: list[tuple[str, object]]) -> dict[str, object] | None:
    try:
        return _unique_json_keys(pairs)
    except ValueError:
        # Keep malformed objects local to their instance in the patterns array.
        return None


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number constant: {value}")


def parse_response(chart_id: str, raw: str, transform: ImageTransform) -> ChartPrediction:
    text = raw.strip()
    text = re.sub(r"\A<think>.*?</think>\s*", "", text, count=1, flags=re.DOTALL)
    if fenced := re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL):
        text = fenced[1]
    try:
        record = json.loads(
            text, object_pairs_hook=_response_object, parse_constant=_reject_json_constant
        )
        if not isinstance(record, dict) or not isinstance(record.get("patterns"), list):
            raise ValueError("Expected a JSON object with a patterns array")
    except (ValueError, RecursionError) as error:
        return ChartPrediction(chart_id, raw_output=raw, errors=(str(error),))

    def to_original(box: list) -> XYXY:
        x1, y1, x2, y2 = box
        width, height = transform.input_size
        return transform.to_original(
            (x1 / 1000 * width, y1 / 1000 * height, x2 / 1000 * width, y2 / 1000 * height)
        )

    candidates = []
    for pattern in record["patterns"]:
        try:
            if not isinstance(pattern, dict):
                raise ValueError("Expected a pattern object")
            box = pattern.get("bbox_2d")
            if not isinstance(box, list) or len(box) != 4 or not all(map(_is_finite_number, box)):
                raise ValueError("Expected four finite bbox_2d numbers")
            candidates.append({"pattern_type": pattern.get("label"), "bbox": to_original(box)})
        except (ValueError, OverflowError) as error:
            candidates.append(str(error))
    width, height = transform.original_size
    return validate_predictions(chart_id, candidates, width=width, height=height, raw_output=raw)
