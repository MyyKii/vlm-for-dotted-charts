"""Bounding-box coordinates for original images and effective input rasters."""

from dataclasses import dataclass

XYXY = tuple[float, float, float, float]


@dataclass(frozen=True)
class ImageTransform:
    """Describe actual raster sizes (width, height) and padding offset (left, top).

    The model-specific preprocessing selects an aspect-ratio-preserving resize
    and records its realized raster sizes here for coordinate conversion.
    """

    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    input_size: tuple[int, int]
    padding: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        if any(
            type(size) is not int or size <= 0
            for size in (*self.original_size, *self.resized_size, *self.input_size)
        ):
            raise ValueError("Raster dimensions must be positive integers")
        if any(
            type(offset) is not int or offset < 0 or offset + resized > effective
            for offset, resized, effective in zip(
                self.padding, self.resized_size, self.input_size, strict=True
            )
        ):
            raise ValueError("The resized raster must fit inside the padded input")

    @property
    def scale(self) -> tuple[float, float]:
        width, height = self.original_size
        resized_width, resized_height = self.resized_size
        return resized_width / width, resized_height / height

    def to_input(self, box: XYXY) -> XYXY:
        x1, y1, x2, y2 = box
        sx, sy = self.scale
        left, top = self.padding
        return x1 * sx + left, y1 * sy + top, x2 * sx + left, y2 * sy + top

    def to_original(self, box: XYXY) -> XYXY:
        x1, y1, x2, y2 = box
        sx, sy = self.scale
        left, top = self.padding
        return (x1 - left) / sx, (y1 - top) / sy, (x2 - left) / sx, (y2 - top) / sy
