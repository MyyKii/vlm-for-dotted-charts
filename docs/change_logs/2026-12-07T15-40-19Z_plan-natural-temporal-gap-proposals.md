# Plan natural Temporal Gap proposals

- Added `docs/natural_temporal_gap_proposals_refactoring_plan.md` to specify
  natural Gap suggestions for baseline and control charts. It defines a
  30-minute minimum, local activity contrast, and a minimum on-chart width.
- The plan lists files and acceptance checks for role-specific view replay,
  PNG coordinate mapping, draft and notebook integration, and train-only
  calibration before use on held-out sources.
- Verified the document paths and `git diff --check`. All 28 existing tests
  for annotation proposals, the review widget, and chart export passed, with
  two toolbar deprecation warnings. Candidate recall and review time are
  pending pilot measurements. The change is documentation only.
