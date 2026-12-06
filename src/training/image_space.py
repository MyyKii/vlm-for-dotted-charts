"""Map boxes through a crop, resize, and optional padding."""

from dataclasses import dataclass

from PIL import Image

from training.dataset import Box, Size, checked_box

PixelRect = tuple[int, int, int, int]


@dataclass(frozen=True)
class ImageTransform:
    original_size: Size
    input_size: Size
    crop_xyxy: PixelRect
    content_xyxy: PixelRect

    @classmethod
    def resize(
        cls,
        original: Size,
        target: Size,
        *,
        crop: PixelRect | None = None,
        letterbox: bool = False,
    ) -> "ImageTransform":
        """Record exact integer crop, resize and padding edges for a raster operation."""
        if any(type(n) is not int or n <= 0 for n in (*original, *target)):
            raise ValueError("Image dimensions must be positive integers")
        crop = (0, 0, *original) if crop is None else crop
        checked_box(crop, original, "crop")
        if any(type(edge) is not int for edge in crop):
            raise ValueError("Crop edges must be integer pixels")
        width, height = target
        if letterbox:
            crop_width, crop_height = crop[2] - crop[0], crop[3] - crop[1]
            scale = min(width / crop_width, height / crop_height)
            scaled_width, scaled_height = (
                max(1, round(crop_width * scale)),
                max(1, round(crop_height * scale)),
            )
        else:
            scaled_width, scaled_height = width, height
        left, top = (width - scaled_width) // 2, (height - scaled_height) // 2
        return cls(original, target, crop, (left, top, left + scaled_width, top + scaled_height))

    def apply(self, image: Image.Image) -> Image.Image:
        """Apply the recorded pixel operations with white padding."""
        if image.size != self.original_size:
            raise ValueError("Image dimensions differ from the transform")
        x1, y1, x2, y2 = self.content_xyxy
        content_size = (x2 - x1, y2 - y1)
        result = image if image.mode == "RGB" else image.convert("RGB")
        if self.crop_xyxy != (0, 0, *image.size):
            result = result.crop(self.crop_xyxy)
        if result.size != content_size:
            result = result.resize(content_size, Image.Resampling.BICUBIC)
        if result.size == self.input_size:
            return result.copy() if result is image else result
        canvas = Image.new("RGB", self.input_size, "white")
        canvas.paste(result, (x1, y1))
        return canvas

    def to_input(self, box: Box) -> Box | None:
        """Map an original box, clipped to the retained image crop."""
        return _map_box(box, self.crop_xyxy, self.content_xyxy)

    def to_original(self, box: Box) -> Box | None:
        """Map an input box, removing padding and discarding empty results."""
        return _map_box(box, self.content_xyxy, self.crop_xyxy)


def _map_box(box: Box, source: PixelRect, target: PixelRect) -> Box | None:
    x1, y1, x2, y2 = box
    left, top, right, bottom = source
    x1, y1, x2, y2 = max(x1, left), max(y1, top), min(x2, right), min(y2, bottom)
    if x1 >= x2 or y1 >= y2:
        return None
    tx, ty, tr, tb = target
    return (
        tx + (x1 - left) / (right - left) * (tr - tx),
        ty + (y1 - top) / (bottom - top) * (tb - ty),
        tx + (x2 - left) / (right - left) * (tr - tx),
        ty + (y2 - top) / (bottom - top) * (tb - ty),
    )
