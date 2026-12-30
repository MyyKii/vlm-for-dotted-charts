from io import BytesIO
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from dotted_charts.data.patterns import Batching, PatternRegion, TemporalGap, inject_patterns
from dotted_charts.rendering.annotations import draw_overlay
from dotted_charts.rendering.charts import ChartStyle, render_chart_pair

_START = pd.Timestamp("2025-01-01T00:00:00Z")
_STYLE = ChartStyle(width=401, height=241, marker_diameter_pt=5, alpha=1, palette=("red", "blue"))


def _at(minutes):
    return _START + pd.Timedelta(minutes=minutes)


def _events(*rows):
    frame = pd.DataFrame(rows, columns=["case_id", "event_id", "minute", "activity"])
    frame["timestamp"] = _START + pd.to_timedelta(frame.pop("minute"), unit="min")
    frame["source_row"] = range(len(frame))
    return frame.sort_values(["case_id", "timestamp", "source_row"], ignore_index=True)


def _pixels(png):
    with Image.open(BytesIO(png)) as image:
        return np.asarray(image.convert("RGB"))


def _ink_box(png, color):
    pixels = _pixels(png)
    channel, other = (0, 2) if color == "red" else (2, 0)
    rows, cols = np.where(pixels[:, :, channel] > pixels[:, :, other].astype(int) + 32)
    return (cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)


def test_pair_uses_shared_time_scale_colors_and_case_order_from_original():
    events = _events(("z-early", "e", 10, "A"), ("a-late", "l", 50, "B"))
    modified = events.copy()
    modified.loc[modified.event_id == "l", "timestamp"] = _at(80)

    left, right = render_chart_pair(events, modified, style=_STYLE)

    assert _pixels(left.png).shape == _pixels(right.png).shape == (241, 401, 3)
    assert _ink_box(left.png, "red") == _ink_box(right.png, "red")
    early, late, moved = (
        _ink_box(left.png, "red"),
        _ink_box(left.png, "blue"),
        _ink_box(right.png, "blue"),
    )
    assert early[0] < late[0] < moved[0]
    assert early[1] > late[1] == moved[1]


def test_window_compacts_only_rows_absent_from_both_charts():
    events = _events(
        ("enters", "e", 0, "A"),
        ("absent", "x", 5, "A"),
        ("stays", "s", 20, "B"),
        ("leaves", "l", 23, "A"),
    )
    modified = events.copy()
    modified.loc[modified.event_id == "e", "timestamp"] = _at(22)
    modified.loc[modified.event_id == "l", "timestamp"] = _at(26)
    options = dict(window=(_at(18), _at(24)), style=_STYLE)
    left, right = render_chart_pair(events, modified, **options)
    expected = render_chart_pair(
        events.loc[events.event_id != "x"], modified.loc[modified.event_id != "x"], **options
    )

    assert (left, right) == expected
    assert _ink_box(left.png, "blue") == _ink_box(right.png, "blue")
    assert _ink_box(left.png, "red")[1] < _ink_box(left.png, "blue")[1]
    assert _ink_box(right.png, "red")[1] > _ink_box(right.png, "blue")[1]


def test_pair_renders_257_activities_with_consistent_colors():
    events = _events(*(("a", f"e{i}", i, f"activity-{i:03d}") for i in range(257)))
    modified = events.copy()
    modified.loc[modified.event_id == "e256", "timestamp"] = _at(259)
    left, right = render_chart_pair(
        events, modified, window=(_at(-1), _at(260)), style=ChartStyle(width=1801, height=241)
    )
    original_pixels, modified_pixels = _pixels(left.png), _pixels(right.png)

    # Only the last marker moves, near the right edge of the shared plot.
    np.testing.assert_array_equal(original_pixels[:, :1500], modified_pixels[:, :1500])
    assert not np.array_equal(original_pixels, modified_pixels)
    assert np.ptp(original_pixels[:, :1500].astype(int), axis=2).max() > 50


def test_window_compacts_case_with_only_an_inkless_edge_cap():
    events = _events(("edge", "e", 10, "A"), ("inside", "i", 15, "A"))
    inside = events.loc[events.case_id == "inside"]
    options = dict(
        window=(_at(10.1709438), _at(20.1709438)),
        style=ChartStyle(width=401, height=244, marker_diameter_pt=5, alpha=1),
    )

    assert render_chart_pair(events, events, **options) == render_chart_pair(
        inside, inside, **options
    )


def test_default_png_size_and_empty_window():
    events = _events(("a", "one", 0, "A"))
    left, right = render_chart_pair(events, events, window=(_at(10), _at(20)))

    assert _pixels(left.png).shape == (1200, 2400, 3)
    assert left == right
    assert left.proposals == ()


@pytest.mark.parametrize("size", [(2400, 1200), (321, 179)])
def test_plot_uses_canvas_without_clipping_or_overlapping_timestamp_labels(monkeypatch, size):
    width, height = size
    expected_frames = []
    draw = FigureCanvasAgg.draw

    def inspect_draw(canvas):
        draw(canvas)
        (axes,) = canvas.figure.axes
        renderer = canvas.get_renderer()
        tight = axes.get_tightbbox(renderer)
        assert 0 < tight.x0 < tight.x1 < width
        assert 0 < tight.y0 < tight.y1 < height
        low, high = axes.get_xlim()
        labels = [
            label for label in axes.get_xticklabels() if low <= label.get_position()[0] <= high
        ]
        assert any("00:00:00.987654321" in label.get_text() for label in labels)
        boxes = [label.get_window_extent(renderer) for label in labels]
        assert all(left.x1 < right.x0 for left, right in pairwise(boxes))
        expected_frames.append(tuple(axes.bbox.bounds))

    monkeypatch.setattr(FigureCanvasAgg, "draw", inspect_draw)
    start = _START + pd.Timedelta("987654321ns")
    end = start + pd.Timedelta("12ns")
    events = _events(("early", "a", 0, "A"), ("late", "b", 1, "B"))
    events["timestamp"] = pd.DatetimeIndex([start, end])
    modified = events.copy()
    modified.loc[modified.event_id == "b", "timestamp"] = end + pd.Timedelta("2ns")
    render_chart_pair(
        events, modified, window=(start, end), style=ChartStyle(width=width, height=height)
    )

    original, modified_frame = expected_frames
    assert original == modified_frame
    if size == (2400, 1200):
        assert original[2] * original[3] / (width * height) > 0.85


def test_submicrosecond_window_separates_distinct_events():
    events = _events(("a", "one", 0, "A"), ("a", "two", 0, "B"))
    events["timestamp"] = pd.DatetimeIndex([_START, _START + pd.Timedelta("1ns")]).as_unit("ns")
    chart, _ = render_chart_pair(
        events, events, window=(_START, _START + pd.Timedelta("2ns")), style=_STYLE
    )

    assert _ink_box(chart.png, "blue")[0] - _ink_box(chart.png, "red")[2] > 100


def test_batch_box_encloses_the_actual_png_marker_pixels():
    events = _events(
        ("a", "a0", 0, "A"), ("a", "a1", 70, "B"), ("b", "b0", 5, "A"), ("b", "b1", 90, "B")
    )
    run = inject_patterns(events, [Batching(2, 2, center=_at(50))], seed=2)
    _, chart = render_chart_pair(run.original, run.modified, regions=run.regions, style=_STYLE)

    (proposal,) = chart.proposals
    assert proposal.kind == "batching"
    assert proposal.issues == ()
    assert proposal.bbox == pytest.approx(_ink_box(chart.png, "blue"), abs=1)


def test_gap_uses_injected_width_and_flags_a_crop_with_one_visible_flank():
    events = _events(("c", "before", 0, "A"), ("c", "after", 20, "B"))
    run = inject_patterns(events, [TemporalGap("20min", _at(20))], seed=1)
    baseline, full = render_chart_pair(
        run.original, run.modified, regions=run.regions, window=(_at(-5), _at(45)), style=_STYLE
    )
    _, partial = render_chart_pair(
        run.original, run.modified, regions=run.regions, window=(_at(25), _at(45)), style=_STYLE
    )
    _, missing = render_chart_pair(
        run.original, run.modified, regions=run.regions, window=(_at(25), _at(35)), style=_STYLE
    )

    assert baseline.proposals == ()
    (gap,) = full.proposals
    assert gap.issues == ()
    after_box = _ink_box(full.png, "blue")
    before_box = _ink_box(full.png, "red")
    x_min, y_min, x_max, y_max = gap.bbox
    assert x_max == pytest.approx((after_box[0] + after_box[2]) / 2, abs=1)
    assert x_max - x_min == pytest.approx((after_box[0] - before_box[0]) / 2, abs=2)
    assert y_min < after_box[1] < after_box[3] < y_max
    ink = (_pixels(full.png) < 64).all(axis=2)
    top, bottom = np.flatnonzero(ink.sum(axis=1) > _STYLE.width * 0.60)
    assert (y_min, y_max) == pytest.approx((top, bottom), abs=1)
    (clipped,) = partial.proposals
    assert clipped.bbox is not None
    assert set(clipped.issues) == {"clipped", "insufficient_context"}
    assert missing.proposals[0].bbox is None


def test_batch_counts_visible_caps_but_requires_two_visible_cases():
    events = _events(
        ("a", "a0", 0, "A"),
        ("a", "a1", 40, "B"),
        ("b", "b0", 2, "A"),
        ("b", "b1", 41, "B"),
        ("c", "c0", 3, "A"),
        ("c", "c1", 46, "B"),
    )
    batch = PatternRegion("batching", _at(40), _at(46), ("a1", "b1", "c1"), (1,))
    _, partial = render_chart_pair(
        events, events, regions=[batch], window=(_at(40.01), _at(42)), style=_STYLE
    )
    _, sparse = render_chart_pair(
        events, events, regions=[batch], window=(_at(40.5), _at(42)), style=_STYLE
    )
    _, outside = render_chart_pair(
        events, events, regions=[batch], window=(_at(10), _at(20)), style=_STYLE
    )

    (visible,) = partial.proposals
    assert visible.issues == ("clipped",)
    assert visible.bbox == pytest.approx(_ink_box(partial.png, "blue"), abs=1)
    assert sparse.proposals[0].bbox is None
    assert set(sparse.proposals[0].issues) == {"clipped", "insufficient_context"}
    assert outside.proposals[0].bbox is None
    assert outside.proposals[0].issues == ("out_of_view",)


def test_batch_marker_cap_remains_visible_above_the_frame_and_is_clipped():
    events = _events(
        ("a", "a0", 0, "B"),
        ("a", "a1", 40, "A"),
        ("b", "b0", 3, "A"),
        ("b", "b1", 41, "B"),
        ("empty", "c0", 25, "A"),
    )
    batch = PatternRegion("batching", _at(40), _at(41), ("a1", "b1"), (1,))
    options = dict(regions=[batch], window=(_at(40.023), _at(42)), style=_STYLE)
    _, chart = render_chart_pair(events, events, **options)
    visible_rows = events.loc[events.case_id != "empty"]
    assert chart == render_chart_pair(visible_rows, visible_rows, **options)[1]

    (proposal,) = chart.proposals
    assert proposal.issues == ("clipped",)
    red, blue = _ink_box(chart.png, "red"), _ink_box(chart.png, "blue")
    assert red[0] == proposal.bbox[0]
    assert red[2] - red[0] <= 2  # A visible sliver, not an unclipped marker.
    assert proposal.bbox == pytest.approx((red[0], blue[1], blue[2], red[3]), abs=1)


def test_natural_gaps_use_consecutive_visible_times_and_a_configurable_threshold():
    events = _events(
        ("a", "one", 0, "A"), ("a", "two", 29, "A"), ("b", "three", 29, "A"), ("b", "four", 59, "B")
    )
    left, right = render_chart_pair(events, events, natural_gaps=True, style=_STYLE)
    shorter, _ = render_chart_pair(
        events, events, natural_gaps=True, natural_gap_min="29min", style=_STYLE
    )
    cropped, _ = render_chart_pair(
        events, events, natural_gaps=True, window=(_at(30), _at(65)), style=_STYLE
    )
    disabled, _ = render_chart_pair(events, events, style=_STYLE)

    (natural,) = left.proposals
    assert natural.kind == "temporal_gap"
    assert natural.origin == "natural"
    assert natural.issues == ()
    assert natural.bbox is not None
    assert left == right
    assert len(shorter.proposals) == 2
    assert cropped.proposals == disabled.proposals == ()
    assert disabled.png == left.png


def test_window_end_counts_as_a_visible_natural_gap_boundary():
    end = _START + pd.Timedelta(seconds=29)
    events = _events(("a", "one", 0, "A"), ("b", "two", 1, "B"))
    events.loc[events.event_id == "two", "timestamp"] = end
    chart, _ = render_chart_pair(
        events,
        events,
        window=(_START, end),
        natural_gaps=True,
        natural_gap_min="29s",
        style=ChartStyle(width=317, height=241),
    )

    (proposal,) = chart.proposals
    assert proposal.bbox is not None
    assert proposal.issues == ()


def test_injected_gap_suppresses_duplicate_only_in_modified_chart_and_overlay_is_separate():
    events = _events(("a", "before", 0, "A"), ("a", "after", 35, "B"))
    run = inject_patterns(events, [TemporalGap("20min", _at(35))], seed=2)
    left, right = render_chart_pair(
        run.original, run.modified, regions=run.regions, natural_gaps=True, style=_STYLE
    )
    _, clean = render_chart_pair(run.original, run.modified, style=_STYLE)

    assert [proposal.origin for proposal in left.proposals] == ["natural"]
    assert [proposal.origin for proposal in right.proposals] == ["injected"]
    assert right.png == clean.png
    overlay = draw_overlay(right.png, right.proposals)
    assert not np.array_equal(_pixels(overlay), _pixels(right.png))
    assert right.png == clean.png


def test_injected_gap_without_a_box_does_not_suppress_a_visible_natural_gap():
    events = _events(("a", "before", 0, "A"), ("a", "after", 35, "B"))
    run = inject_patterns(events, [TemporalGap("1s", _at(35))], seed=2)

    _, chart = render_chart_pair(
        run.original, run.modified, regions=run.regions, natural_gaps=True, style=_STYLE
    )

    injected, natural = chart.proposals
    assert injected.origin == "injected"
    assert injected.bbox is None
    assert injected.issues == ("insufficient_context",)
    assert natural.origin == "natural"
    assert natural.bbox is not None


def test_cluster_box_uses_only_visible_sequence_members_and_requires_three_cases():
    events = _events(
        *(
            (case, f"{case}{i}", start + minute, activity)
            for start, case in enumerate(("a", "b", "c"))
            for i, (minute, activity) in enumerate(((0, "A"), (10, "B"), (11, "B"), (12, "B")))
        )
    )
    members = tuple(events.event_id[events.activity == "B"])
    region = PatternRegion("cluster", _at(10), _at(14), members, (1,))
    _, full = render_chart_pair(events, events, regions=[region], style=_STYLE)
    assert full.proposals[0].bbox == pytest.approx(_ink_box(full.png, "blue"), abs=1)

    _, partial = render_chart_pair(
        events, events, regions=[region], style=_STYLE, window=(_at(11), _at(15))
    )
    assert partial.proposals[0].issues == ("clipped",)
    assert partial.proposals[0].bbox == pytest.approx(_ink_box(partial.png, "blue"), abs=1)
    _, sparse = render_chart_pair(
        events, events, regions=[region], style=_STYLE, window=(_at(12), _at(15))
    )
    assert sparse.proposals[0].bbox is None
    assert "insufficient_context" in sparse.proposals[0].issues


def test_outlier_box_is_enlarged_and_clipped_at_the_plot_edge():
    events = _events(
        ("a", "a0", 0, "A"),
        ("a", "a1", 10, "B"),
        ("a", "a2", 16, "A"),
        ("a", "a3", 16.1, "A"),
        ("b", "b0", 25, "A"),
    )
    outlier = PatternRegion("outlier", _at(10), _at(10), ("a1",), (1,))
    natural, chart = render_chart_pair(
        events,
        events,
        regions=[outlier],
        window=(_at(10), _at(20)),
        style=_STYLE,
        natural_outlier_min_distance_ratio=1.5,
    )
    (reviewed,), (injected,) = natural.proposals, chart.proposals
    assert reviewed.issues == injected.issues == ("clipped",)
    assert reviewed.bbox == injected.bbox
    left, top, right, bottom = _ink_box(chart.png, "blue")
    assert injected.bbox == pytest.approx((left, top - 4, right + 4, bottom + 4), abs=1)
    _, hidden = render_chart_pair(
        events, events, regions=[outlier], window=(_at(15), _at(25)), style=_STYLE
    )
    assert hidden.proposals[0].bbox is None
    assert hidden.proposals[0].issues == ("out_of_view",)


def test_outlier_cap_without_raster_ink_has_no_box():
    events = _events(("a", "a0", 10, "A"), ("a", "a1", 15, "A"), ("b", "b0", 15, "B"))
    outlier = PatternRegion("outlier", _at(10), _at(10), ("a0",), (1,))
    window = (_at(10.17158), _at(20.17158))
    _, chart = render_chart_pair(events, events, regions=[outlier], window=window, style=_STYLE)
    _, without = render_chart_pair(
        events, events[events.event_id != "a0"], window=window, style=_STYLE
    )
    np.testing.assert_array_equal(_pixels(chart.png), _pixels(without.png))
    assert chart.proposals[0].bbox is None
    assert chart.proposals[0].issues == ("out_of_view",)


def test_natural_outlier_shares_the_injected_box_rule_and_is_not_duplicated():
    events = _events(
        ("a", "a0", 20, "A"), ("a", "a1", 21, "A"), ("a", "a2", 22, "A"), ("a", "a3", 80, "B")
    )
    region = PatternRegion("outlier", _at(80), _at(80), ("a3",), (1,))
    options = dict(window=(_at(10), _at(100)), style=_STYLE)
    left, right = render_chart_pair(
        events, events, regions=[region], natural_outlier_min_distance_ratio=1.5, **options
    )
    plain, _ = render_chart_pair(events, events, **options)

    assert left.png == right.png == plain.png
    assert not plain.proposals
    (natural,), (injected,) = left.proposals, right.proposals
    assert (natural.kind, natural.origin, injected.origin) == ("outlier", "natural", "injected")
    assert natural.bbox == injected.bbox
    x0, y0, x1, y1 = _ink_box(left.png, "blue")
    assert natural.bbox == pytest.approx((x0 - 4, y0 - 4, x1 + 4, y1 + 4), abs=1)

    shifted = events.copy()
    shifted.loc[shifted.event_id == "a3", "timestamp"] = _at(70)
    _, modified = render_chart_pair(
        events, shifted, natural_outlier_min_distance_ratio=1.5, **options
    )
    (shifted_proposal,) = modified.proposals
    assert shifted_proposal.origin == "natural"
    assert shifted_proposal.bbox[2] < natural.bbox[0]


def test_natural_outlier_reference_excludes_candidate_and_updates_its_neighbors():
    events = _events(
        ("a", "a0", 10, "A"), ("a", "a1", 10, "A"), ("a", "a2", 60, "B"), ("a", "a3", 80, "B")
    )
    options = dict(window=(_at(0), _at(100)), style=_STYLE, natural_outlier_min_distance_ratio=1.1)
    left, _ = render_chart_pair(events, events, **options)
    fewer = events.loc[events.event_id != "a3"]
    isolated, _ = render_chart_pair(fewer, fewer, **options)

    assert not left.proposals
    (natural,) = isolated.proposals
    assert natural.kind == "outlier" and natural.origin == "natural"


@pytest.mark.parametrize(
    ("height", "candidate_minute", "expected"), [(241, 25, 1), (479, 25, 0), (479, 27, 1)]
)
def test_natural_outlier_requires_clearance_relative_to_shorter_plot_dimension(
    height, candidate_minute, expected
):
    events = _events(
        ("a", "a0", 20, "A"),
        ("a", "a1", 20.5, "A"),
        ("a", "a2", 21, "A"),
        ("a", "a3", candidate_minute, "B"),
    )
    chart, _ = render_chart_pair(
        events,
        events,
        window=(_at(0), _at(100)),
        style=ChartStyle(width=401, height=height, marker_diameter_pt=1),
        natural_outlier_min_distance_ratio=2.5,
    )
    assert len(chart.proposals) == expected


@pytest.mark.parametrize(("separation", "expected"), [(4, 0), (6, 2)])
def test_natural_outlier_requires_clearance_with_only_two_visible_events(separation, expected):
    events = _events(("a", "a0", 20, "A"), ("a", "a1", 20 + separation, "A"))
    chart, _ = render_chart_pair(
        events,
        events,
        window=(_at(0), _at(100)),
        style=ChartStyle(width=401, height=479, marker_diameter_pt=1),
        natural_outlier_min_distance_ratio=2.5,
    )
    assert len(chart.proposals) == expected


def test_natural_outlier_ignores_edge_cap_without_raster_ink():
    events = _events(
        ("a", "a0", 10, "B"), ("a", "a1", 15, "A"), ("a", "a2", 15.1, "A"), ("a", "a3", 15.2, "A")
    )
    chart, _ = render_chart_pair(
        events,
        events,
        window=(_at(10.17158), _at(20.17158)),
        style=_STYLE,
        natural_outlier_min_distance_ratio=1.5,
    )
    assert not chart.proposals
