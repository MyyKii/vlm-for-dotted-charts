import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from dotted_charts.data.patterns import Batching, Cluster, Outlier, TemporalGap, inject_patterns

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


@pytest.mark.parametrize("later", [False, True])
def test_cluster_compresses_only_selected_sequences(later):
    events = _events(
        *(
            (case, f"{case}{i}", offset + second)
            for offset, case in enumerate(("z", "a", "m"))
            for i, second in enumerate((0, 10, 13, 30, 60))
        )
    )
    window = (_at(10), _at(19)) if later else (_at(0), _at(7))
    step = Cluster(3, "4s", 0.5, max_shift="35s", injection_window=window)
    run = inject_patterns(events, [step], seed=2)
    replay = inject_patterns(events, [step], seed=2)
    assert_frame_equal(run.original, events)
    assert_frame_equal(run.modified, replay.modified)
    assert_frame_equal(run.modified.drop(columns="timestamp"), events.drop(columns="timestamp"))
    (region,) = run.regions
    assert region.kind == "cluster"
    ids = {f"{case}{i}" for case in ("z", "a", "m") for i in ((1, 2, 3) if later else (0, 1, 2))}
    assert set(region.event_ids) == ids
    after = _times(run.modified)
    for offset, case in enumerate(("z", "a", "m")):
        first, middle, last = (1, 2, 3) if later else (0, 1, 2)
        assert after[f"{case}{first}"] == _at(offset + (10 if later else 0))
        assert after[f"{case}{last}"] - after[f"{case}{first}"] == pd.Timedelta("4s")
        expected_ns = 600_000_000 if later else 3_076_923_077
        assert (after[f"{case}{middle}"] - after[f"{case}{first}"]).value == expected_ns
    assert run.effective_recipe[0].approximated_timestamps == (0 if later else 3)


def test_cluster_cannot_skip_an_ineligible_case_row():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 10),
        ("a", "a2", 12),
        ("z", "z0", 1),
        ("b", "b0", 2),
        ("b", "b1", 12),
        ("b", "b2", 14),
        ("c", "c0", 3),
        ("c", "c1", 13),
        ("c", "c2", 15),
    )
    with pytest.raises(ValueError, match="cluster"):
        inject_patterns(events, [Cluster(3, "4s", 0.5)], seed=2)


def test_outlier_uses_stable_last_event_and_checks_neighbor_distance():
    events = _events(
        ("z", "z0", 0),
        ("z", "z1", 10),
        ("z", "z2", 10),
        ("a", "a0", 1),
        ("a", "a1", 23),
        ("b", "b0", 50),
    )
    window = (_at(10), _at(22))
    with pytest.raises(ValueError, match="outlier"):
        inject_patterns(events, [Outlier("10s", "4s", 1, window)], seed=4)
    result = inject_patterns(events, [Outlier("10s", "3s", 1, window)], seed=4)
    assert result.regions[0].event_ids == ("z2",)
    assert _times(result.modified) == {**_times(events), "z2": _at(20)}


def test_final_outlier_requires_full_delay_even_if_still_isolated():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 10),
        ("b", "b0", 1),
        ("b", "b1", 16),
        ("c", "c0", 2),
        ("c", "c1", 40),
    )
    outlier = Outlier("10s", "3s", 0, (_at(10), _at(21)))
    batch = Batching(2, 2, center=_at(18))
    result = inject_patterns(events, [outlier, batch], seed=3)
    assert result.regions[0].kind == "batching"
    assert [entry.step for entry in result.invalidated] == [1]


def test_later_temporal_gap_can_keep_or_break_a_cluster():
    events = _events(
        *(
            (case, f"{case}{i}", second)
            for case in ("a", "b", "c")
            for i, second in enumerate((10, 20, 40))
        ),
        ("before", "beyond0", 0),
        ("after", "beyond1", 50),
    )
    cluster = Cluster(3, "6s", 0.5)
    kept = inject_patterns(events, [cluster, TemporalGap("3s", _at(10))], seed=2)
    assert kept.regions[0].kind == "cluster"
    assert kept.regions[0].start == _at(13)
    assert kept.invalidated == ()
    broken = inject_patterns(events, [cluster, TemporalGap("3s", _at(12))], seed=2)
    assert [region.kind for region in broken.regions] == ["temporal_gap"]
    assert [entry.step for entry in broken.invalidated] == [1]


def test_final_outlier_checks_isolation_after_batching_and_merges_identical_regions():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 10),
        ("b", "b0", 1),
        ("b", "b1", 14),
        ("c", "c0", 2),
        ("c", "c1", 12),
        ("d", "d0", 90),
    )
    first = Outlier("10s", "4s", 1, (_at(10), _at(21)))
    second = Outlier("10s", "4s", 1, (_at(20), _at(31)))
    run = inject_patterns(events, [first, second], seed=4)
    (outlier,) = run.regions
    assert outlier.event_ids == ("a1",) and outlier.steps == (1, 2)
    assert outlier.start == _at(30)
    assert run.invalidated == ()

    batch = Batching(2, 2, center=_at(18), max_shift="6s")
    crowded = inject_patterns(events, [first, batch], seed=4)
    assert [entry.step for entry in crowded.invalidated] == [1]


def test_cluster_rejects_rounded_ties_that_would_reorder_events():
    events = _events(
        *(
            (case, f"{case}{i}", second)
            for case in ("a", "b", "c")
            for i, second in enumerate((0.000000001, 0, 0.000000009))
        )
    )
    with pytest.raises(ValueError, match="cluster"):
        inject_patterns(events, [Cluster(3, "1ns", 0.5)], seed=2)


def test_outlier_minimum_delay_is_measured_against_gap_shifted_reference():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 10),
        ("b", "b0", 1),
        ("b", "b1", 8),
        ("b", "b2", 16),
        ("c", "c0", 40),
    )
    steps = [Outlier("10s", "3s", 0, (_at(10), _at(21))), TemporalGap("5s", _at(8))]
    run = inject_patterns(events, steps, seed=3)
    assert run.regions[0].event_ids == ("a1",) and run.regions[0].start == _at(25)
    assert run.invalidated == ()

    with_later_batch = inject_patterns(
        events, [*steps, Batching(2, 2, center=_at(24), max_shift="4s")], seed=3
    )
    assert _times(with_later_batch.modified)["a1"] == _at(24)
    assert [entry.step for entry in with_later_batch.invalidated] == [1]


def test_gap_transforms_outlier_reference_at_manual_cutoff_between_events():
    events = _events(
        ("a", "a0", 0),
        ("a", "a1", 10),
        ("b", "b0", 1),
        ("b", "b1", 16),
        ("c", "c0", 2),
        ("c", "c1", 40),
    )
    outlier = Outlier("10s", "2s", 0, (_at(10), _at(21)))
    gap = TemporalGap("5s", _at(8), (_at(7), _at(9)))
    batch = Batching(2, 2, center=_at(24), max_shift="4s")
    result = inject_patterns(events, [outlier, gap, batch], seed=3)
    assert _times(result.modified)["a1"] == _at(24)
    assert [entry.step for entry in result.invalidated] == [1]
    assert result.effective_recipe[1].parameters.cutoff == _at(8)
    gap_region = next(region for region in result.regions if region.kind == "temporal_gap")
    assert (gap_region.start, gap_region.end) == (_at(16), _at(21))
    replay = inject_patterns(events, [step.parameters for step in result.effective_recipe], seed=3)
    assert_frame_equal(result.modified, replay.modified)
    assert result.regions == replay.regions


def test_cluster_tries_next_endpoint_if_shortest_sequence_reorders_a_tie():
    events = _events(
        *(
            (case, f"{case}{ticks}", ticks / 1e9)
            for case in ("a", "b", "c")
            for ticks in (0, 6, 5, 11)
        )
    )
    cluster = Cluster(3, "3ns", 0.5, injection_window=(_START, _START + pd.Timedelta("4ns")))
    result = inject_patterns(events, [cluster], seed=2)
    assert list(result.modified.timestamp - _START) == [
        pd.Timedelta(ns, unit="ns") for ns in (0, 1, 2, 3) * 3
    ]
    assert len(result.regions[0].event_ids) == 12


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
