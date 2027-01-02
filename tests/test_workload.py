"""Workload transitions in actual rendered case-start sequences."""

import json

import numpy as np
import pandas as pd
import pytest

from dotted_charts.data.dataset import load_dataset
from dotted_charts.data.event_logs import case_starts
from dotted_charts.data.generate import generate_dataset
from dotted_charts.data.patterns import TemporalGap, WorkloadChange, inject_patterns
from dotted_charts.data.samples import derive_samples
from dotted_charts.data.workload import WorkloadCriteria
from dotted_charts.rendering.charts import ChartStyle, render_chart_pair
from dotted_charts.review.annotations import make_review, open_annotations
from dotted_charts.review.store import load_review_pool, save_group_reviews


def _events(gaps, *, duration=0.25):
    starts = np.r_[0, np.cumsum(gaps)]
    rows = [
        (f"case-{i:03}", f"event-{i:03}-{j}", float(start) + offset, str(j))
        for i, start in enumerate(starts)
        for j, offset in enumerate((0, duration))
    ]
    events = pd.DataFrame(rows, columns=["case_id", "event_id", "timestamp", "activity"])
    events["timestamp"] = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(
        events["timestamp"], unit="s"
    )
    return events.assign(source_row=np.arange(len(rows)))


def _natural(events, **kwargs):
    chart, _ = render_chart_pair(events, events, natural_workload_changes=True, **kwargs)
    return tuple(p for p in chart.proposals if p.kind == "workload_change")


@pytest.mark.parametrize("before,after", [(4, 1), (1, 4)])
def test_natural_abrupt_transitions_use_both_windows(before, after):
    events = _events([before] * 9 + [after] * 10)
    (proposal,) = _natural(events)
    assert proposal.origin == "natural"
    assert proposal.bbox is not None


@pytest.mark.parametrize(
    "gaps",
    [1.1 ** np.arange(19), [1] * 14 + [20] + [1] * 4, [1] * 12 + [0.01] * 4 + [1] * 3],
    ids=["weak-gradual", "isolated-gap", "brief-batch"],
)
def test_natural_contrast_rejects_lookalikes(gaps):
    assert _natural(_events(gaps)) == ()


def test_rate_and_residual_thresholds_separately_control_proposals():
    exact = _events([2] * 9 + [1] * 10)
    assert _natural(exact, workload_criteria=WorkloadCriteria(min_rate_ratio=2))
    assert not _natural(exact, workload_criteria=WorkloadCriteria(min_rate_ratio=2.01))

    uneven = _events([4, 5, 6, 5] * 2 + [4] + [1] * 10)
    assert _natural(uneven)
    assert not _natural(uneven, workload_criteria=WorkloadCriteria(max_normalized_residual=0))


def test_natural_temporary_change_has_two_separate_transitions():
    events = _events([4] * 11 + [1] * 12 + [4] * 12)
    first, second = _natural(events)
    assert first.bbox[0] < second.bbox[0]


def test_single_weak_contrast_does_not_duplicate_one_natural_increase():
    rng = np.random.default_rng(49)
    events = _events(np.r_[4 * rng.lognormal(0, 0.35, 18), rng.lognormal(0, 0.35, 18)])
    (proposal,) = _natural(events)
    assert proposal.bbox is not None


def test_distinct_intermediate_rate_keeps_overlapping_increases_separate():
    rng = np.random.default_rng(1)
    events = _events(
        np.r_[
            16 * rng.lognormal(0, 0.3, 14), 4 * rng.lognormal(0, 0.3, 8), rng.lognormal(0, 0.3, 17)
        ]
    )
    first, second = _natural(events)
    assert first.bbox[0] < second.bbox[0] < first.bbox[2]
    assert second.bbox[1] < first.bbox[1] < second.bbox[3]


def test_sustained_gradual_acceleration_produces_one_proposal():
    gaps = np.r_[np.full(30, 256), np.geomspace(256, 1, 39), np.ones(30)]
    (proposal,) = _natural(_events(gaps))
    assert proposal.origin == "natural"
    assert proposal.bbox is not None


def test_natural_box_centers_on_temporary_change_with_equal_window_rates():
    events = _events([4] * 30 + [1] * 32 + [4] * 30)
    _, decrease = _natural(events, workload_criteria=WorkloadCriteria(window_size=30))
    # Case 62 is the junction of the fast and slow runs. On the rendered image
    # its row is around y=382. An eight-case shift would move the box by ~96 px.
    _, top, _, bottom = decrease.bbox
    assert (top + bottom) / 2 == pytest.approx(382, abs=20)


@pytest.mark.parametrize("direction,multiplier", [("increase", 0.25), ("decrease", 4)])
def test_temporary_injection_moves_complete_cases_and_restores_gaps(direction, multiplier):
    events = _events(np.resize([4, 5, 6, 5], 35))
    original = events.copy(deep=True)
    result = inject_patterns(
        events, [WorkloadChange(direction, start_index=11, end_index=23, rate_factor=4)], seed=2
    )
    pd.testing.assert_frame_equal(events, original)
    pd.testing.assert_frame_equal(
        result.modified.drop(columns="timestamp"), events.drop(columns="timestamp")
    )
    assert case_starts(result.modified).index.equals(case_starts(events).index)
    delta = result.modified["timestamp"] - events["timestamp"]
    assert pd.Series(delta).groupby(events["case_id"]).nunique().eq(1).all()
    before = case_starts(events).diff().dt.total_seconds().to_numpy()[1:]
    after = case_starts(result.modified).diff().dt.total_seconds().to_numpy()[1:]
    expected = before.copy()
    expected[10:22] *= multiplier
    np.testing.assert_array_equal(after, expected)
    _, rendered = render_chart_pair(
        result.original, result.modified, regions=result.regions, natural_workload_changes=True
    )
    assert result.invalidated == ()
    assert [p.origin for p in rendered.proposals] == ["injected", "injected"]
    for index, region in zip([11, 23], result.regions, strict=True):
        assert region.event_ids == tuple(f"event-{i:03}-0" for i in range(index - 10, index + 10))


def test_seeded_injection_replays_effective_positions_and_factor():
    events = _events([4] * 44)
    recipe = [WorkloadChange("increase", length=12)]
    first = inject_patterns(events, recipe, seed=3)
    second = inject_patterns(events, recipe, seed=3)
    replay = inject_patterns(events, [first.effective_recipe[0].parameters], seed=8)
    pd.testing.assert_frame_equal(first.modified, second.modified)
    pd.testing.assert_frame_equal(first.modified, replay.modified)
    assert first.effective_recipe == second.effective_recipe
    assert 2.5 <= first.effective_recipe[0].parameters.rate_factor <= 5


def test_workload_recipes_reject_mixing_and_noncontiguous_selection():
    events = _events([4] * 25)
    workload = WorkloadChange("increase", start_index=10)
    with pytest.raises(ValueError, match="separate"):
        inject_patterns(events, [workload, TemporalGap("10s")], seed=1)
    with pytest.raises(ValueError, match="contiguous"):
        inject_patterns(
            events, [workload], seed=1, case_ids=[f"case-{i:03}" for i in range(26) if i != 12]
        )
    with pytest.raises(ValueError, match="no suitable"):
        inject_patterns(_events([4] * 8 + [1] * 15), [workload], seed=1)


def test_later_step_invalidates_only_the_destroyed_transition():
    events = _events([4] * 50)
    result = inject_patterns(
        events,
        [
            WorkloadChange("increase", start_index=15, rate_factor=4),
            WorkloadChange("decrease", start_index=23, rate_factor=4),
        ],
        seed=2,
    )
    assert [region.steps for region in result.regions] == [(2,)]
    assert [failure.step for failure in result.invalidated] == [1]
    assert result.effective_recipe[1].workload_transitions[0].direction == "decrease"


def test_duplicate_start_times_and_first_event_id_are_deterministic():
    gaps = [4, 0, 7, 5, 5, 4, 4, 6, 3, 5, 0, 6, 5, 4, 7, 5, 4, 6, 4]
    events = _events(gaps, duration=0)
    result = inject_patterns(events, [WorkloadChange("increase", 10, rate_factor=4)], seed=1)
    shuffled = inject_patterns(
        events.sample(frac=1, random_state=9),
        [WorkloadChange("increase", 10, rate_factor=4)],
        seed=1,
    )
    assert case_starts(result.modified).index.equals(case_starts(events).index)
    assert case_starts(result.modified).duplicated().sum() == 2
    assert shuffled.regions == result.regions
    assert all(event.endswith("-0") for event in result.regions[0].event_ids)


@pytest.mark.parametrize("gaps", [[0] * 9 + [1] * 10, [5] * 9 + [1] * 9])
def test_unusable_or_missing_start_windows_do_not_produce_proposals(gaps):
    assert _natural(_events(gaps)) == ()


def test_crop_cannot_use_later_visible_events_as_starts():
    events = _events([4] * 9 + [1] * 10, duration=10)
    first, last = case_starts(events).iloc[[0, -1]]
    assert len(_natural(events)) == 1
    (edge,) = _natural(events, window=(first, last))
    assert edge.issues == ("clipped",)
    assert _natural(events, window=(first + pd.Timedelta(seconds=5), last)) == ()


def test_semantically_valid_transition_can_fail_pixel_thresholds():
    events = _events([4] * 9 + [1] * 10)
    assert _natural(events, style=ChartStyle(width=2400, height=150)) == ()
    assert _natural(events, workload_criteria=WorkloadCriteria(min_horizontal_diameters=100)) == ()
    assert _natural(events, workload_criteria=WorkloadCriteria(min_vertical_diameters=100)) == ()
    assert _natural(events, style=ChartStyle(alpha=0.0001)) == ()


def test_natural_detection_uses_contiguous_source_runs_and_preserves_clean_png():
    events = _events([4] * 12 + [1] * 12)
    full_order = case_starts(events).index
    control = events[events["case_id"] != "case-010"]
    assert _natural(control)
    assert _natural(control, source_case_order=full_order) == ()
    plain, _ = render_chart_pair(events, events)
    annotated, _ = render_chart_pair(events, events, natural_workload_changes=True)
    assert len(annotated.proposals) == 1  # Adjacent same-direction candidates collapse.
    assert plain.png == annotated.png


def test_workload_box_excludes_late_events_and_includes_marker_padding():
    events = _events([4] * 9 + [1] * 10, duration=5)
    (proposal,) = _natural(events)
    # First start at x=78.33 with 2.67 px radius. The right edge includes padding
    # after the final start, but stays well left of the much later final event.
    left, top, right, bottom = proposal.bbox
    assert left < 80
    assert right < 2150
    assert bottom - top > 1000


def test_configured_windows_change_injected_and_detected_boxes():
    events = _events([4] * 59)
    step = WorkloadChange("increase", start_index=30, rate_factor=4)
    heights = {"injected": [], "natural": []}
    for size in (10, 20, 30):
        criteria = WorkloadCriteria(window_size=size)
        run = inject_patterns(events, [step], seed=2, workload_criteria=criteria)
        (region,) = run.regions
        assert region.event_ids == tuple(f"event-{i:03}-0" for i in range(30 - size, 30 + size))
        original, injected = render_chart_pair(
            run.original,
            run.modified,
            regions=run.regions,
            natural_workload_changes=True,
            workload_criteria=criteria,
        )
        _, detected = render_chart_pair(
            run.original, run.modified, natural_workload_changes=True, workload_criteria=criteria
        )
        assert not original.proposals
        for chart, origin in ((injected, "injected"), (detected, "natural")):
            (proposal,) = chart.proposals
            assert proposal.origin == origin
            heights[origin].append(proposal.bbox[3] - proposal.bbox[1])
    for box_heights in heights.values():
        assert box_heights[0] < box_heights[1] < box_heights[2]
    assert heights["injected"] == pytest.approx(heights["natural"], abs=1)


def test_workload_injection_keeps_independent_overlapping_detected_gaps():
    events = _events([4] * 24)
    run = inject_patterns(
        events, [WorkloadChange("increase", start_index=12, rate_factor=4)], seed=2
    )
    original, modified = render_chart_pair(
        run.original,
        run.modified,
        regions=run.regions,
        natural_workload_changes=True,
        natural_gaps=True,
        natural_gap_min="3s",
    )
    _, only_injected = render_chart_pair(run.original, run.modified, regions=run.regions)
    assert original.proposals and all(p.kind == "temporal_gap" for p in original.proposals)
    injected, *detected = modified.proposals
    assert (injected,) == only_injected.proposals
    assert detected and all((p.kind, p.origin) == ("temporal_gap", "natural") for p in detected)
    left, top, right, bottom = injected.bbox
    assert any(
        a < right and left < c and b < bottom and top < d
        for a, b, c, d in (p.bbox for p in detected)
    )


def test_workload_generation_review_and_samples_round_trip(tmp_path):
    source = tmp_path / "source.csv"
    _events([4] * 40).drop(columns="source_row").to_csv(source, index=False)
    config = tmp_path / "source.json"
    config.write_text(
        json.dumps(
            {
                "sources": {"orders": {"source": source.name, "source_group": "orders"}},
                "jobs": [
                    {
                        "generation_id": "workload-local",
                        "source_ref": "orders",
                        "seed": 5,
                        "case_count": 35,
                        "natural_workload_changes": True,
                        "workload_criteria": {"window_size": 8},
                        "recipe": [
                            {
                                "kind": "workload_change",
                                "direction": "increase",
                                "start_index": 11,
                                "length": 11,
                                "rate_factor_range": [4, 4],
                            }
                        ],
                    }
                ],
                "splits": {"orders": "train"},
            }
        )
    )
    root = tmp_path / "dataset"
    generate_dataset(config, root, git_commit="f" * 40, git_dirty=False)
    dataset = load_dataset(root)
    (group,) = dataset.groups
    original, modified = group.charts
    (step,) = group.provenance.recipe
    assert group.provenance.render["workload"]["window_size"] == 8
    assert (step["start_index"], step["end_index"], step["rate_factor"]) == (11, 22, 4)
    np.testing.assert_allclose(step["transition_rates"], [[0.25, 1], [1, 0.25]])
    box = list(modified.proposals[0].bbox)
    other_box = list(modified.proposals[1].bbox)
    annotations = [
        {"kind": "workload_change", "bbox": box, "classification": "partial"},
        {"kind": "temporal_gap", "bbox": other_box, "classification": "visible"},
        {"kind": "workload_change", "bbox": other_box, "classification": "hard_negative"},
    ]
    reviewed = [
        make_review(c, "Reviewer", {"id": c.id, "decision": "approved", "annotations": items})
        for c, items in [(original, []), (modified, annotations)]
    ]
    path = root / "reviews.jsonl"
    save_group_reviews(dataset, path, group, reviewed, previous={})
    reloaded = load_review_pool(dataset, path)
    assert open_annotations(modified, reloaded[modified.id]) == [
        {**entry, "bbox": tuple(entry["bbox"]), "proposal_index": None, "origin": "manual"}
        for entry in annotations
    ]
    split = derive_samples(dataset, reloaded, split="train")
    samples = {sample.chart_id: sample for sample in split.samples}
    assert not samples[original.id].annotations
    assert [annotation.kind for annotation in samples[modified.id].positive_annotations] == [
        "workload_change",
        "temporal_gap",
    ]
