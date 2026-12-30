from dataclasses import replace
from io import BytesIO

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from PIL import Image, ImageChops

from dotted_charts.data.patterns import (
    Batching,
    Cluster,
    Outlier,
    PatternRegion,
    TemporalGap,
    inject_patterns,
)
from dotted_charts.rendering.charts import ChartStyle, render_chart_pair

_START = pd.Timestamp("2025-01-01T00:00:00Z")


def _at(seconds):
    return _START + pd.Timedelta(seconds=seconds)


def _events(*rows):
    frame = pd.DataFrame(rows, columns=["case_id", "event_id", "second"])
    frame["timestamp"] = _START + pd.to_timedelta(frame.pop("second"), unit="s")
    frame["source_row"] = range(len(frame))
    frame["activity"] = "work"
    frame["note"] = frame["event_id"] + " additional attribute"
    return frame.sort_values(["case_id", "timestamp", "source_row"], ignore_index=True)


def _times(frame):
    return frame.set_index("event_id")["timestamp"].to_dict()


def test_cluster_moves_offscreen_events_and_preserves_complete_traces():
    events = _events(
        *(
            (str(case), f"{case}-{index}", second)
            for case in range(32)
            for index, second in enumerate((case, 2400 + case, 2500 + case))
        )
    )
    snapshot = events.copy()
    options = dict(seed=42, window=(_at(0), _at(1800)))
    first = inject_patterns(events, [Cluster()], **options)
    replay = inject_patterns(events, [Cluster()], **options)

    assert_frame_equal(events, snapshot)
    assert_frame_equal(first.modified, replay.modified)
    assert first.regions == replay.regions
    assert first.effective_recipe == replay.effective_recipe
    assert_frame_equal(first.modified.drop(columns="timestamp"), events.drop(columns="timestamp"))
    groups = first.modified.groupby("case_id")["timestamp"]
    assert groups.first().equals(events.groupby("case_id")["timestamp"].first())
    assert groups.apply(lambda stamps: stamps.is_monotonic_increasing).all()
    (region,) = first.regions
    assert region.kind == "cluster"
    assert len(region.event_ids) >= 7
    assert (events.set_index("event_id").loc[list(region.event_ids), "timestamp"] > _at(1800)).all()
    assert _at(0) < region.start < region.end < _at(1800)
    original, modified = render_chart_pair(
        first.original, first.modified, regions=first.regions, window=options["window"]
    )
    (proposal,) = modified.proposals
    with Image.open(BytesIO(original.png)) as left, Image.open(BytesIO(modified.png)) as right:
        x0, y0, x1, y1 = ImageChops.difference(left, right).getbbox()
    left, top, right, bottom = proposal.bbox
    assert 0 < left <= x0 < x1 <= right < 2400
    assert 0 < top <= y0 < y1 <= bottom < 1200


def test_cluster_varies_by_seed_and_uses_more_points_with_denser_background():
    def chart(background):
        return _events(
            *(
                (str(case), f"{case}-{index}", second)
                for case in range(100)
                for index, second in enumerate(
                    (case, *(200 + (53 * case + 157 * i) % 1470 for i in range(background)), 2200)
                )
            )
        )

    def clusters(events):
        for seed in (7, 17, 42, 91):
            result = inject_patterns(events, [Cluster()], seed=seed, window=(_at(0), _at(1800)))
            (region,) = result.regions
            yield region

    sparse = list(clusters(chart(0)))
    dense = list(clusters(chart(25)))
    assert len({len(region.event_ids) for region in sparse}) > 1
    assert len({region.end - region.start for region in sparse}) > 1
    assert len({region.start for region in sparse}) == len(sparse)
    assert sum(len(region.event_ids) for region in dense) > sum(
        len(region.event_ids) for region in sparse
    )


def test_infeasible_cluster_reports_its_recipe_step():
    events = _events(*((str(case), str(case), case) for case in range(30)))
    with pytest.raises(ValueError, match="Injection step 1.*cluster"):
        inject_patterns(events, [Cluster()], seed=4)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [("min_points", 0), ("min_points", True), ("min_cases", -1), ("min_cases", 1.5)],
)
def test_cluster_minima_must_be_positive_integers(parameter, value):
    events = _events(("a", "a0", 0), ("a", "a1", 1))
    with pytest.raises(ValueError, match=rf"Injection step 1.*{parameter}.*positive integer"):
        inject_patterns(events, [Cluster(**{parameter: value})], seed=4)


@pytest.mark.parametrize("step", [Cluster(min_points=65), Cluster(min_cases=33)])
def test_cluster_fails_when_the_available_events_cannot_meet_its_minimum(step):
    events = _events(
        *(
            (str(case), f"{case}-{index}", second)
            for case in range(32)
            for index, second in enumerate((case, 2400 + case, 2500 + case))
        )
    )
    with pytest.raises(ValueError, match="Injection step 1.*too few movable events"):
        inject_patterns(events, [step], seed=42, window=(_at(0), _at(1800)))


@pytest.mark.parametrize(
    ("step", "visible_fraction"),
    [(Cluster(min_points=30), 0.50), (Cluster(min_cases=12), 0.55)],
)
def test_final_cluster_enforces_configured_minimum_after_a_partial_displacement(
    step, visible_fraction
):
    events = _events(
        *(
            (str(case), f"{case}-{index}", second)
            for case in range(100)
            for index, second in enumerate((case, 2400 + case, 2500 + case))
        )
    )
    window = (_at(0), _at(1800))
    original = inject_patterns(events, [step], seed=42, window=window)
    (cluster,) = original.regions
    moved = original.modified.loc[original.modified.event_id.isin(cluster.event_ids)]
    assert len(moved) > (step.min_points or 0)
    assert moved.case_id.nunique() > (step.min_cases or 0)
    cutoff = moved.timestamp.sort_values().iloc[int(len(moved) * visible_fraction)]

    changed = inject_patterns(events, [step, TemporalGap("1800s", cutoff)], seed=42, window=window)
    assert all(region.kind != "cluster" for region in changed.regions)
    assert any(item.step == 1 for item in changed.invalidated)
    _, without_limits = render_chart_pair(
        events, changed.modified, regions=[replace(cluster, cluster=None)], window=window
    )
    _, with_limits = render_chart_pair(events, changed.modified, regions=[cluster], window=window)
    assert any(
        proposal.kind == "cluster" and proposal.bbox for proposal in without_limits.proposals
    )
    assert not any(
        proposal.kind == "cluster" and proposal.bbox for proposal in with_limits.proposals
    )


def test_final_cluster_survives_an_unrelated_gap_but_not_displacement_out_of_view():
    events = _events(
        *(
            (str(case), f"{case}-{index}", second)
            for case in range(32)
            for index, second in enumerate((case, 2400 + case, 2500 + case))
        )
    )
    options = dict(seed=42, window=(_at(0), _at(1800)))
    (cluster,) = inject_patterns(events, [Cluster()], **options).regions
    survives = inject_patterns(events, [Cluster(), TemporalGap("10s", _at(2200))], **options)
    assert cluster in survives.regions
    before = inject_patterns(events, [TemporalGap("10s", _at(2200)), Cluster()], **options)
    assert any(region.kind == "cluster" for region in before.regions)
    destroyed = inject_patterns(events, [Cluster(), TemporalGap("1800s", cluster.start)], **options)
    assert all(region.kind != "cluster" for region in destroyed.regions)
    assert any(item.step == 1 for item in destroyed.invalidated)
    _, modified = render_chart_pair(
        destroyed.original, destroyed.modified, regions=destroyed.regions, window=options["window"]
    )
    assert all(proposal.kind != "cluster" for proposal in modified.proposals)


@pytest.mark.parametrize(
    ("other", "kind"),
    [(Batching(8, 3, center=_at(600)), "batching"), (Outlier(1.05, "50s"), "outlier")],
)
@pytest.mark.parametrize("cluster_first", [False, True])
def test_cluster_combines_with_batching_and_outlier_in_both_orders(other, kind, cluster_first):
    events = _events(
        *(
            (str(case), f"{case}-{index}", second)
            for case in range(32)
            for index, second in enumerate(
                (case, 2400 + case, 2500 + case) if case < 31 else (case, 1700)
            )
        )
    )
    recipe = [Cluster(), other] if cluster_first else [other, Cluster()]
    window = (_at(0), _at(1800))
    result = inject_patterns(events, recipe, seed=42, window=window)
    _, modified = render_chart_pair(
        result.original, result.modified, regions=result.regions, window=window
    )
    assert {proposal.kind for proposal in modified.proposals if proposal.bbox} == {"cluster", kind}


def test_batching_can_move_cluster_members_into_a_line_and_invalidate_the_cluster():
    events = _events(
        *(
            (str(case), f"{case}-{index}", second)
            for case in range(100)
            for index, second in enumerate((case, 2220))
        )
    )
    options = dict(seed=42, window=(_at(0), _at(1800)))
    (cluster,) = inject_patterns(events, [Cluster()], **options).regions
    center = (cluster.start + (cluster.end - cluster.start) / 2).round("us")
    size = len(cluster.event_ids)
    batch = Batching(
        size,
        size,
        center=center,
        injection_window=(cluster.start, cluster.end + pd.Timedelta("1us")),
    )
    result = inject_patterns(events, [Cluster(), batch], **options)

    (region,) = result.regions
    assert region.kind == "batching"
    assert set(region.event_ids) == set(cluster.event_ids)
    assert region.start == region.end == center
    assert result.invalidated[0].step == 1


def test_control_recipe_selects_complete_cases_reproducibly():
    events = _events(("a", "a0", 0), ("b", "b0", 1), ("b", "b1", 2), ("c", "c0", 3))
    first = inject_patterns(events, [], seed=17, case_count=2)
    second = inject_patterns(events, [], seed=17, case_count=2)

    assert len(first.selected_case_ids) == 2
    assert first.selected_case_ids == second.selected_case_ids
    assert_frame_equal(first.original, events.loc[events.case_id.isin(first.selected_case_ids)])
    assert_frame_equal(first.original, first.modified)
    assert first.regions == ()
    assert first.effective_recipe == ()


def test_case_start_window_limits_sampling_without_truncating_cases():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 12),
        ("b", "b0", 10),
        ("b", "b1", 22),
        ("c", "c0", 15),
        ("c", "c1", 40),
        ("d", "d0", 20),
    )
    window = (_at(10), _at(20))
    all_cases = inject_patterns(events, [], seed=17, case_start_window=window)
    sample = inject_patterns(events, [], seed=17, case_start_window=window, case_count=1)
    replay = inject_patterns(events, [], seed=17, case_start_window=window, case_count=1)
    assert all_cases.selected_case_ids == ("b", "c")
    assert sample.selected_case_ids == replay.selected_case_ids
    assert_frame_equal(sample.original, events.loc[events.case_id.isin(sample.selected_case_ids)])
    assert sample.original.timestamp.max() > window[1]
    with pytest.raises(ValueError, match="case_start_window"):
        inject_patterns(events, [], seed=17, case_start_window=(_at(41), _at(42)))


def test_case_event_window_samples_active_cases_and_retains_complete_traces():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 10),
        ("a", "a2", 30),
        ("b", "b0", 12),
        ("b", "b1", 30),
        ("c", "c0", 5),
        ("c", "c1", 20),
        ("d", "d0", 3),
        ("d", "d1", 21),
    )
    window = (_at(10), _at(20))
    result = inject_patterns(events, [], seed=17, case_event_window=window)
    assert result.selected_case_ids == ("a", "b")
    assert_frame_equal(result.original, events.loc[events.case_id.isin(("a", "b"))])
    options = dict(seed=17, case_count=1, case_event_window=window)
    sample = inject_patterns(events, [], **options)
    assert_frame_equal(sample.original, inject_patterns(events, [], **options).original)
    assert sample.original.case_id.nunique() == 1
    with pytest.raises(ValueError, match="case_event_window"):
        inject_patterns(events, [], seed=17, case_event_window=(_at(31), _at(32)))


@pytest.mark.parametrize("center", [None, _at(10)])
def test_batch_intersects_window_shift_jitter_and_event_order(center):
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 8),
        ("a", "a2", 30),
        ("b", "b0", 1),
        ("b", "b1", 11),
        ("b", "b2", 31),
        ("c", "c0", 0),
        ("c", "c1", 14),
        ("d", "d0", 0),
        ("d", "d1", 7),
    )
    window = (_at(8), _at(14))
    recipe = [Batching(4, 2, "1s", center, max_shift="2s", injection_window=window)]
    result = inject_patterns(events, recipe, seed=2)
    replay = inject_patterns(events, recipe, seed=2)
    assert_frame_equal(result.modified, replay.modified)
    (region,) = result.regions
    assert set(region.event_ids) == {"a1", "b1"}
    chosen = result.effective_recipe[0].parameters.center
    assert window[0] <= chosen < window[1]
    before, after = _times(events), _times(result.modified)
    for event_id in region.event_ids:
        assert window[0] <= before[event_id] < window[1]
        assert window[0] <= after[event_id] < window[1]
        assert pd.Timedelta(0) < abs(after[event_id] - before[event_id]) <= pd.Timedelta("2s")
        assert abs(after[event_id] - chosen) <= pd.Timedelta("1s")
    _assert_order_and_starts(events, result.modified)


@pytest.mark.parametrize("center", [None, _at(5)])
def test_batch_reports_unreachable_minimum_under_shift_limit(center):
    events = _events(("a", "a0", 0), ("a", "a1", 3), ("b", "b0", 0), ("b", "b1", 8))
    with pytest.raises(ValueError, match="step 1.*minimum"):
        inject_patterns(events, [Batching(2, 2, center=center, max_shift="1s")], seed=2)


def test_batch_window_excludes_its_end_and_preserves_nanosecond_limits():
    events = _events(("a", "a0", 0), ("a", "a1", 1), ("b", "b0", 0), ("b", "b1", 1), ("c", "c0", 2))
    events["timestamp"] = events.timestamp.dt.as_unit("s")
    end = _at(1) + pd.Timedelta("2ns")
    center = end - pd.Timedelta("1ns")
    settings = dict(max_shift="1ns", injection_window=(_at(1), end))
    result = inject_patterns(events, [Batching(2, 2, center=center, **settings)], seed=2)
    assert result.regions[0].start == result.regions[0].end == center
    with pytest.raises(ValueError, match="step 1.*window"):
        inject_patterns(events, [Batching(2, 2, center=end, **settings)], seed=2)


def test_batch_after_gap_measures_shift_and_window_against_current_times():
    events = _events(("a", "a0", 0), ("a", "a1", 5), ("b", "b0", 0), ("b", "b1", 6), ("c", "c0", 9))
    gap = TemporalGap("10s", _at(5))
    batch = Batching(2, 2, center=_at(17), max_shift="2s", injection_window=(_at(15), _at(18)))
    result = inject_patterns(events, [gap, batch], seed=2)
    assert _times(result.modified)["a1"] == _times(result.modified)["b1"] == _at(17)
    assert [(r.kind, r.start, r.end) for r in result.regions] == [
        ("temporal_gap", _at(5), _at(15)),
        ("batching", _at(17), _at(17)),
    ]


def test_manual_gap_shifts_the_suffix_and_excludes_the_natural_gap():
    events = _events(
        ("a", "a0", 0), ("a", "a1", 9), ("b", "b0", 9), ("b", "b1", 12), ("c", "c0", 4)
    )
    snapshot = events.copy()
    result = inject_patterns(events, [TemporalGap("5s", _at(4))], seed=2, case_ids=["a", "b"])

    assert_frame_equal(events, snapshot)
    assert_frame_equal(
        result.original.drop(columns="timestamp"), result.modified.drop(columns="timestamp")
    )
    assert result.selected_case_ids == ("a", "b")
    assert _times(result.modified) == {"a0": _at(0), "a1": _at(14), "b0": _at(14), "b1": _at(17)}
    assert result.effective_recipe[0].parameters.cutoff == _at(4)
    (region,) = result.regions
    assert (region.kind, region.start, region.end) == ("temporal_gap", _at(9), _at(14))
    assert set(region.event_ids) == {"a0", "a1", "b0"}


def test_seeded_gap_preserves_tied_events_and_is_reproducible():
    events = _events(("a", "a0", 0), ("a", "a1", 3), ("b", "b0", 3), ("b", "b1", 8))
    recipe = [TemporalGap("5s")]
    first = inject_patterns(events, recipe, seed=3)
    second = inject_patterns(events, recipe, seed=3)

    assert_frame_equal(first.modified, second.modified)
    assert first.effective_recipe == second.effective_recipe
    cutoff = first.effective_recipe[0].parameters.cutoff
    for event_id, original_time in _times(events).items():
        expected = original_time + pd.Timedelta("5s") if original_time >= cutoff else original_time
        assert _times(first.modified)[event_id] == expected


@pytest.mark.parametrize(
    "gap", [TemporalGap("0s"), TemporalGap("1s", _at(0)), TemporalGap("1s", _at(3))]
)
def test_infeasible_gap_reports_its_recipe_step(gap):
    events = _events(("a", "a0", 0), ("a", "a1", 2))

    with pytest.raises(ValueError, match="step 1"):
        inject_patterns(events, [gap], seed=3)


def test_zero_jitter_batch_preserves_case_starts_and_stable_ties():
    events = _events(
        ("a", "a1", 4),
        ("a", "a0", 2),
        ("a", "a2", 6),
        ("b", "b0", 0),
        ("b", "b1", 4),
        ("b", "b2", 4),
        ("c", "c0", 1),
        ("c", "c1", 5),
        ("d", "d0", 0),
        ("d", "d1", 2),
    )
    result = inject_patterns(events, [Batching(4, 2, center=_at(2))], seed=1)

    (region,) = result.regions
    assert (region.kind, region.start, region.end) == ("batching", _at(2), _at(2))
    assert set(region.event_ids) == {"b1", "c1"}
    assert result.effective_recipe[0].moved_count == 2
    assert _times(result.modified) == {**_times(events), "b1": _at(2), "c1": _at(2)}
    _assert_order_and_starts(events, result.modified)


def test_batch_jitter_moves_events_toward_the_center_inside_neighbor_limits():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 1),
        ("a", "a2", 3),
        ("b", "b0", 6),
        ("b", "b1", 9),
        ("b", "b2", 11),
    )
    center = _at(5)
    result = inject_patterns(events, [Batching(2, 2, "2s", center)], seed=1)

    (region,) = result.regions
    assert "b1" in region.event_ids
    assert len(region.event_ids) == 2
    assert set(region.event_ids) & {"a1", "a2"}
    before, after = _times(events), _times(result.modified)
    for event_id in region.event_ids:
        assert abs(after[event_id] - center) <= pd.Timedelta("2s")
        assert abs(after[event_id] - center) < abs(before[event_id] - center)
    assert (region.start, region.end) == (
        min(after[key] for key in region.event_ids),
        max(after[key] for key in region.event_ids),
    )
    _assert_order_and_starts(events, result.modified)


def test_seeded_batch_counts_distinct_cases_and_prefers_requested_size():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 3),
        ("a", "a2", 7),
        ("b", "b0", 0),
        ("b", "b1", 4),
        ("c", "c0", 0),
        ("c", "c1", 5),
    )
    recipe = [Batching(3, 2)]
    first = inject_patterns(events, recipe, seed=2)
    second = inject_patterns(events, recipe, seed=2)

    assert first.effective_recipe == second.effective_recipe
    assert_frame_equal(first.modified, second.modified)
    (applied,) = first.effective_recipe
    assert _at(0) <= applied.parameters.center <= _at(7)
    assert applied.moved_count == 3
    (region,) = first.regions
    assert (
        len(set(first.modified.loc[first.modified.event_id.isin(region.event_ids), "case_id"])) == 3
    )
    _assert_order_and_starts(events, first.modified)


def test_automatic_center_cannot_leave_the_selected_current_time_range():
    events = _events(
        ("a", "a0", 5), ("a", "a1", 5), ("b", "b0", 5), ("b", "b1", 5), ("c", "c0", 12)
    )

    with pytest.raises(ValueError, match="step 1.*minimum"):
        inject_patterns(events, [Batching(2, 2)], seed=0, case_ids=["a", "b"])


def test_automatic_center_samples_all_optimal_ticks_by_interval_length():
    events = _events(
        ("a", "a0", 0), ("a", "a1", 3), ("b", "b0", 0), ("b", "b1", 3), ("c", "c0", 20)
    )
    events["timestamp"] = events["timestamp"].dt.as_unit("s")
    recipe = [Batching(2, 2)]
    centers = [
        inject_patterns(events, recipe, seed=seed).effective_recipe[0].parameters.center
        for seed in range(80)
    ]

    # Both cases can move in [0, 2] and [4, 20]. The second interval contains 17 of 20 ticks.
    assert all(_at(0) <= center <= _at(20) and center != _at(3) for center in centers)
    assert any(_at(4) < center < _at(20) for center in centers)
    assert sum(center >= _at(4) for center in centers) > 55
    assert any(center <= _at(2) for center in centers)
    assert (
        inject_patterns(events, recipe, seed=0).effective_recipe[0].parameters.center == centers[0]
    )


def test_automatic_center_uses_the_current_range_after_a_gap():
    events = _events(
        ("a", "a0", 10),
        ("a", "a1", 10),
        ("b", "b0", 10),
        ("b", "b1", 10),
        ("c", "c0", 0),
        ("d", "d0", 11),
    )
    result = inject_patterns(events, [TemporalGap("10s", _at(10)), Batching(2, 2)], seed=2)

    assert _at(20) < result.effective_recipe[1].parameters.center <= _at(21)
    assert _times(result.modified)["a0"] == _times(result.modified)["b0"] == _at(20)


def test_batch_can_fill_an_earlier_gap_and_invalidates_only_that_region():
    events = _events(("a", "a0", 0), ("a", "a1", 8), ("b", "b0", 1), ("b", "b1", 9))
    gap = TemporalGap("4s", _at(8))
    recipe = [gap, Batching(2, 2, center=_at(9))]
    before_batch = inject_patterns(events, [gap], seed=2)
    result = inject_patterns(events, recipe, seed=2)

    assert _times(result.modified) == {"a0": _at(0), "a1": _at(9), "b0": _at(1), "b1": _at(9)}
    assert [(region.kind, region.steps) for region in result.regions] == [("batching", (2,))]
    (failure,) = result.invalidated
    assert failure.step == 1
    _assert_order_and_starts(before_batch.modified, result.modified)


def test_batch_region_moves_with_a_later_gap_and_keeps_its_members():
    events = _events(("a", "a0", 0), ("a", "a1", 7), ("b", "b0", 1), ("b", "b1", 8))
    recipe = [Batching(2, 2, center=_at(5)), TemporalGap("3s", _at(5))]
    result = inject_patterns(events, recipe, seed=2)

    batch, gap = result.regions
    assert (batch.kind, batch.start, batch.end) == ("batching", _at(8), _at(8))
    assert set(batch.event_ids) == {"a1", "b1"}
    assert (gap.kind, gap.start, gap.end) == ("temporal_gap", _at(5), _at(8))
    assert result.invalidated == ()


@pytest.mark.parametrize("minimum", [2, 4])
def test_second_batch_preserves_case_starts_and_rechecks_earlier_batch_size(minimum):
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 3),
        ("b", "b0", 4),
        ("b", "b1", 8),
        ("c", "c0", 4),
        ("c", "c1", 9),
        ("d", "d0", 1),
        ("d", "d1", 3),
        ("e", "e0", 4),
        ("e", "e1", 10),
    )
    gap = TemporalGap("2s", _at(3))
    first_batch = Batching(5, minimum, center=_at(7))
    second_batch = Batching(2, 2, center=_at(5))
    before_first = inject_patterns(events, [gap], seed=4).modified
    before_second = inject_patterns(events, [gap, first_batch], seed=4).modified
    result = inject_patterns(events, [gap, first_batch, second_batch], seed=4)

    _assert_order_and_starts(before_first, before_second)
    _assert_order_and_starts(before_second, result.modified)
    assert _times(before_second)["a1"] == _at(7)
    assert _times(result.modified)["a1"] == _at(5)
    assert {region.kind for region in result.regions} == {"temporal_gap", "batching"}
    by_step = {region.steps: region for region in result.regions}
    assert set(by_step[3,].event_ids) == {"a1", "d1"}
    if minimum == 2:
        assert set(by_step[2,].event_ids) == {"b1", "c1", "e1"}
        assert (by_step[2,].start, by_step[2,].end) == (_at(7), _at(7))
        assert result.invalidated == ()
    else:
        assert (2,) not in by_step
        assert [failure.step for failure in result.invalidated] == [2]


def test_adjacent_valid_gap_contributions_form_one_final_region():
    events = _events(("a", "a0", 0), ("a", "a1", 10))
    recipe = [TemporalGap("2s", _at(10)), TemporalGap("3s", _at(12))]
    result = inject_patterns(events, recipe, seed=3)

    (region,) = result.regions
    assert (region.start, region.end, region.steps) == (_at(10), _at(15), (1, 2))
    assert region.event_ids == ("a0", "a1")


def test_batch_is_invalid_when_its_members_return_to_their_pre_batch_times():
    events = _events(("a", "a0", 0), ("a", "a1", 4), ("b", "b0", 1), ("b", "b1", 4))
    recipe = [Batching(2, 2, "1s", _at(5)), Batching(2, 2, center=_at(4))]
    result = inject_patterns(events, recipe, seed=3)

    assert_frame_equal(result.modified, events)
    (region,) = result.regions
    assert region.steps == (2,)
    assert [failure.step for failure in result.invalidated] == [1]


def test_identical_final_batches_share_one_region_with_both_steps():
    events = _events(("a", "a0", 0), ("a", "a1", 8), ("b", "b0", 1), ("b", "b1", 9))
    recipe = [Batching(2, 2, center=_at(6)), Batching(2, 2, center=_at(4))]
    result = inject_patterns(events, recipe, seed=3)

    (region,) = result.regions
    assert (region.kind, region.start, region.end) == ("batching", _at(4), _at(4))
    assert set(region.event_ids) == {"a1", "b1"}
    assert region.steps == (1, 2)
    assert result.invalidated == ()


def test_later_gap_translates_earlier_gap_without_absorbing_natural_space():
    events = _events(("a", "a0", 0), ("a", "a1", 6), ("a", "a2", 10))
    recipe = [TemporalGap("2s", _at(10)), TemporalGap("3s", _at(6))]
    result = inject_patterns(events, recipe, seed=3)

    first, second = result.regions
    assert (first.start, first.end, first.event_ids) == (_at(13), _at(15), ("a1", "a2"))
    assert (second.start, second.end, second.event_ids) == (_at(6), _at(9), ("a0", "a1"))


def test_gap_can_refine_the_resolution_of_a_loaded_event_log(tmp_path):
    from dotted_charts.data.event_logs import load_event_log

    path = tmp_path / "events.csv"
    path.write_text(
        "case_id,activity,timestamp\na,start,2025-01-01T00:00:00Z\na,end,2025-01-01T00:00:01Z\n"
    )
    events = load_event_log(path, source_group="process").events
    result = inject_patterns(events, [TemporalGap("1ns", _at(1))], seed=3)

    assert result.modified.timestamp.tolist() == [_at(0), _at(1) + pd.Timedelta("1ns")]
    assert_frame_equal(result.original, events)


def test_seeded_gap_injection_window_keeps_full_gap_and_flanks_inside_window():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 10),
        ("a", "a2", 14),
        ("b", "b0", 12),
        ("b", "b1", 18),
        ("b", "b2", 30),
    )
    window = (_at(10), _at(20))
    recipe = [TemporalGap("4s", injection_window=window)]
    result = inject_patterns(events, recipe, seed=3)
    replay = inject_patterns(events, recipe, seed=3)

    assert_frame_equal(result.modified, replay.modified)
    (region,) = result.regions
    cutoff = result.effective_recipe[0].parameters.cutoff
    assert window[0] <= cutoff < window[1]
    assert window[0] <= region.start < region.end < window[1]
    assert any(window[0] <= t < region.start for t in result.modified["timestamp"])
    assert any(region.end <= t < window[1] for t in result.modified["timestamp"])


@pytest.mark.parametrize("seed", [0, 1, 2, 7, 42])
def test_seeded_gap_injection_window_accounts_for_duration(seed):
    events = _events(("a", "a0", 0), ("a", "a1", 10), ("a", "a2", 12), ("b", "b0", 18))
    window = (_at(10), _at(20))
    result = inject_patterns(events, [TemporalGap("7s", injection_window=window)], seed=seed)

    assert result.effective_recipe[0].parameters.cutoff == _at(12)
    (region,) = result.regions
    assert (region.start, region.end) == (_at(12), _at(19))


def test_gap_injection_window_rejects_infeasible_duration_and_out_of_window_cutoff():
    events = _events(("a", "a0", 0), ("a", "a1", 10), ("a", "a2", 14), ("b", "b0", 30))
    window = (_at(10), _at(20))

    with pytest.raises(ValueError, match="step 1"):
        inject_patterns(events, [TemporalGap("6s", injection_window=window)], seed=3)
    with pytest.raises(ValueError, match="step 1.*window"):
        inject_patterns(events, [TemporalGap("2s", cutoff=_at(9), injection_window=window)], seed=3)
    with pytest.raises(ValueError, match="step 1.*window"):
        inject_patterns(
            events, [TemporalGap("2s", cutoff=_at(20), injection_window=window)], seed=3
        )


def test_manual_gap_cutoff_inside_injection_window_succeeds():
    events = _events(("a", "a0", 0), ("a", "a1", 10), ("a", "a2", 14), ("b", "b0", 30))
    window = (_at(10), _at(20))
    result = inject_patterns(
        events, [TemporalGap("2s", cutoff=_at(14), injection_window=window)], seed=3
    )

    assert result.effective_recipe[0].parameters.cutoff == _at(14)
    assert result.effective_recipe[0].parameters.injection_window == window


def test_effective_recipe_replays_a_seeded_combination_on_the_selected_cases():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 4),
        ("a", "a2", 6),
        ("b", "b0", 0),
        ("b", "b1", 4),
        ("b", "b2", 8),
        ("c", "c0", 0),
        ("c", "c1", 4),
        ("c", "c2", 9),
        ("d", "d0", 0),
        ("d", "d1", 6),
        ("d", "d2", 10),
    )
    run = inject_patterns(events, [TemporalGap("4s"), Batching(3, 2, "2s")], seed=27, case_count=3)
    replay = inject_patterns(
        events,
        [step.parameters for step in run.effective_recipe],
        seed=run.seed,
        case_ids=run.selected_case_ids,
    )

    assert_frame_equal(replay.modified, run.modified)
    assert replay.regions == run.regions
    assert replay.invalidated == run.invalidated


def _assert_order_and_starts(before, after):
    ordered = after.sort_values(["case_id", "timestamp", "source_row"])
    assert ordered.event_id.tolist() == before.event_id.tolist()
    assert (
        ordered.groupby("case_id").first()["timestamp"].to_dict()
        == before.groupby("case_id").first()["timestamp"].to_dict()
    )


@pytest.mark.parametrize(("height", "expected"), [(1200, (53, 54)), (200, (50.5, 50.6))])
def test_outlier_uses_stable_last_event_and_searches_for_the_most_isolated_target(height, expected):
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 1),
        ("a", "a2", 1),
        ("b", "b0", 0),
        ("b", "b1", 1),
        ("b", "b2", 100),
        ("b", "b3", 100),
    )
    outlier = Outlier(2, "20s", (_at(1), _at(90)))
    result = inject_patterns(events, [outlier], seed=4, style=ChartStyle(height=height))
    (region,) = result.regions
    (applied,) = result.effective_recipe

    assert applied.placement == "internal"
    assert applied.event_row == 2
    # The last event of the neighboring case near t=100 makes the right edge
    # worse than the interior, even though t=90 is farther from the source.
    assert _at(expected[0]) < region.start < _at(expected[1])
    assert region.event_ids == ("a2",)
    assert _times(result.modified) == {**_times(events), "a2": region.start}
    assert_frame_equal(result.original, events)
    assert_frame_equal(result.modified.drop(columns="timestamp"), events.drop(columns="timestamp"))


def test_outlier_fallback_uses_offset_after_last_visible_timestamp():
    events = _events(("a", "a0", 0), ("a", "a1", 1), ("a", "a2", 9), ("a", "a3", 10))
    outlier = Outlier(2, "20s")
    result = inject_patterns(events, [outlier], seed=2)
    (applied,) = result.effective_recipe

    assert applied.placement == "fallback"
    assert applied.target == _at(30)
    assert result.regions[0].event_ids == ("a3",)
    assert _times(result.modified)["a3"] == _at(30)

    with pytest.raises(ValueError, match="step 1: outlier fallback.*Chart window"):
        inject_patterns(events, [outlier], seed=2, window=(_at(0), _at(10)))
    shown = inject_patterns(events, [outlier], seed=2, window=(_at(0), _at(30)))
    assert shown.regions[0].start == _at(30)

    bounded = Outlier(2, "20s", (_at(0), _at(30)))
    with pytest.raises(ValueError, match="fallback.*injection_window"):
        inject_patterns(events, [bounded], seed=2)


def test_outlier_fallback_rejects_nonisolated_target():
    events = _events(("a", "a0", 0), ("a", "a1", 1), ("a", "a2", 99), ("a", "a3", 100))
    with pytest.raises(ValueError, match="step 1: outlier fallback.*global isolation threshold"):
        inject_patterns(events, [Outlier(2, "20s")], seed=2)


def test_outlier_uses_fallback_when_internal_target_fails_background_isolation():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 1),
        ("a", "a2", 99),
        ("a", "a3", 100),
        ("b", "b0", 200),
        ("b", "b1", 200),
    )
    result = inject_patterns(
        events,
        [Outlier(1.5, "200s")],
        seed=2,
        style=ChartStyle(height=190),
    )
    (step,) = result.effective_recipe
    (region,) = result.regions
    assert step.placement == "fallback"
    assert step.target == _at(400)
    assert region.event_ids == ("a3",)
    assert region.start == step.target


def test_outlier_fallback_ignores_raster_invisible_marker_at_right_edge():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 1),
        ("a", "a2", 2),
        ("a", "a3", 599),
        ("b", "b0", 610.2948),
    )
    style = ChartStyle(width=401, height=241, marker_diameter_pt=5, alpha=1)
    window = (_at(0), _at(600))
    edge = PatternRegion("outlier", _at(610.2948), _at(610.2948), ("b0",), (1,))
    _, chart = render_chart_pair(events, events, regions=[edge], window=window, style=style)
    assert chart.proposals[0].bbox is None

    recipe = [Outlier(1.5, "1s")]
    result = inject_patterns(events, recipe, seed=2, window=window, style=style)
    without = inject_patterns(
        events[events.case_id == "a"], recipe, seed=2, window=window, style=style
    )
    assert result.regions == without.regions
    (step,) = result.effective_recipe
    assert step.placement == "fallback"
    assert step.target == _at(600)
    assert result.regions[0].event_ids == ("a3",)


def test_final_outlier_checks_isolation_after_batching_and_merges_identical_regions():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 1),
        ("a", "a2", 10),
        ("b", "b0", 0),
        ("b", "b1", 1),
        ("b", "b2", 2),
        ("c", "c0", 90),
        ("c", "c1", 90),
    )
    style = ChartStyle(width=900, height=190)
    first = Outlier(1.1, "10s", (_at(10), _at(26)))
    second = Outlier(1.1, "10s", (_at(25), _at(41)))
    run = inject_patterns(events, [first, second], seed=4, style=style)
    (outlier,) = run.regions
    assert outlier.event_ids == ("a2",) and outlier.steps == (1, 2)
    assert _at(40) < outlier.start < _at(41)
    assert run.invalidated == ()

    batch = Batching(2, 2, center=_at(22), max_shift="30s")
    crowded = inject_patterns(events, [first, batch], seed=4, style=style)
    assert [region.kind for region in crowded.regions] == ["batching"]
    assert [entry.step for entry in crowded.invalidated] == [1]


def test_outlier_revalidates_the_final_timestamp_after_a_gap():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 1),
        ("a", "a2", 10),
        ("b", "b0", 0),
        ("b", "b1", 1),
        ("b", "b2", 2),
        ("c", "c0", 90),
        ("c", "c1", 90),
    )
    outlier = Outlier(1.1, "10s", (_at(10), _at(26)))
    gap = TemporalGap("5s", _at(8))
    result = inject_patterns(events, [outlier, gap], seed=3)
    applied = result.effective_recipe[0]
    region = next(region for region in result.regions if region.kind == "outlier")
    assert result.invalidated == ()
    assert region.event_ids == ("a2",)
    assert region.start == applied.target + pd.Timedelta("5s")
    assert region.start == _times(result.modified)["a2"]

    cropped = inject_patterns(events, [outlier, gap], seed=3, window=(_at(0), _at(23)))
    assert [entry.step for entry in cropped.invalidated] == [1]
    assert all(region.kind != "outlier" for region in cropped.regions)


def test_gap_transforms_batch_references_before_the_first_shifted_event():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 10),
        ("b", "b0", 1),
        ("b", "b1", 10),
        ("c", "c0", 14),
    )
    recipe = [
        Batching(2, 2, center=_at(6)),
        TemporalGap("5s", _at(8)),
        Batching(2, 2, center=_at(10)),
    ]
    result = inject_patterns(events, recipe, seed=3)
    batch, gap = result.regions
    assert (batch.kind, batch.steps, batch.start) == ("batching", (1, 3), _at(10))
    assert (gap.start, gap.end) == (_at(14), _at(19))
    assert result.invalidated == ()
