"""Draw box overlays on a copy of the exported chart pixels."""

from collections.abc import Iterable
from math import ceil, floor

from PIL import Image, ImageDraw


def draw_boxes(
    image: Image.Image,
    boxes: Iterable[tuple[tuple[float, float, float, float], str, str]],
) -> Image.Image:
    """Draw xyxy pixel boxes, captions and colors on a new RGB image."""
    marked = image.convert("RGB")
    draw = ImageDraw.Draw(marked)
    for (x1, y1, x2, y2), caption, color in boxes:
        draw.rectangle((floor(x1), floor(y1), ceil(x2) - 1, ceil(y2) - 1), outline=color, width=2)
        draw.text(
            (x1 + 2, max(0, y1 - 12)),
            caption,
            fill=color,
            stroke_width=1,
            stroke_fill="white",
        )
    return marked
