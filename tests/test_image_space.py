import pytest

from dotted_charts.models.image_space import ImageTransform


@pytest.mark.parametrize(
    ("resize", "input_size", "padding", "expected"),
    [
        ((2400, 1200), (2400, 1200), (0, 0), (600, 300, 1500, 900)),
        ((1200, 600), (1200, 600), (0, 0), (300, 150, 750, 450)),
        ((1200, 600), (1200, 840), (0, 120), (300, 270, 750, 570)),
        ((1200, 600), (1230, 660), (7, 42), (307, 192, 757, 492)),
    ],
)
def test_original_and_input_boxes_are_mutually_convertible(resize, input_size, padding, expected):
    transform = ImageTransform((2400, 1200), resize, input_size, padding)
    original = (600, 300, 1500, 900)
    assert transform.to_input(original) == expected
    assert transform.to_original(expected) == original


def test_small_box_uses_actual_raster_sizes_without_pixel_rounding():
    transform = ImageTransform((601, 303), (300, 151), (320, 160), (9, 2))
    assert transform.to_input((0, 0, 601, 303)) == (9, 2, 309, 153)
    box = (510.12, 225.29, 510.18, 225.31)
    assert transform.to_original(transform.to_input(box)) == pytest.approx(box, rel=0, abs=1e-12)


@pytest.mark.parametrize(
    ("original", "resize", "input_size", "padding"),
    [
        ((0, 8), (6, 4), (6, 4), (0, 0)),
        ((12, 8), (12, 8), (11, 8), (0, 0)),
        ((12, 8), (6, 4), (8, 8), (3, 0)),
        ((12, 8), (6, 4), (8, 8), (-1, 0)),
    ],
)
def test_rejects_impossible_raster_geometry(original, resize, input_size, padding):
    with pytest.raises(ValueError):
        ImageTransform(original, resize, input_size, padding)
