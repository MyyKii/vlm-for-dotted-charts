# Use a fixed 30-minute gap proposal rule

- Updated `docs/natural_temporal_gap_proposals_refactoring_plan.md` so every
  interval of at least 30 minutes between consecutive visible timestamps
  produces a separate proposal. Removed the local contrast check, plot-width
  minimum, and per-chart limit from the plan.
- Updated the boundary and multi-gap acceptance checks. Removed candidate
  counts from the earlier heuristic because they do not measure the fixed rule.
- Verified the documented rule, example, Markdown links, and `git diff --check`.
  This was a documentation-only change. Runtime tests were outside this check.
