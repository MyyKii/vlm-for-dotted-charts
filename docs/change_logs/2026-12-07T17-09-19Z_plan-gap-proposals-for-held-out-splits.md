# Plan Gap proposals for validation and test

- Added `docs/natural_gap_validation_test_implementation_plan.md`. It
  identifies the notebook's BPIC2012 restriction and specifies how future
  drafts will use the same 30-minute rule for all three standard splits.
- Documented the BPIC2013 draft transition, compatible review carry-forward,
  and synthetic test coverage while BPIC2020 exports are pending.
- Checked document links and ran the proposed group-selection example against
  the BPIC cohort and a manual assignment. All 33 current proposal and review
  widget tests passed with three toolbar deprecation warnings. `git diff --check`
  passed. The change is documentation only.
