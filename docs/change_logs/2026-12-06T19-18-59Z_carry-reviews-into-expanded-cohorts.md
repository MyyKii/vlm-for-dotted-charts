# Carry reviews into expanded chart cohorts

A new draft version can seed its published dataset from a previous manifest.
Reviews carry forward when the sample ID, PNG checksum, source group, assigned
split, and annotation policy match. New or incompatible samples stay pending.
The expanded manifest goes through PNG and split-isolation validation before
atomic publication. Reopening the version preserves any subsequent edits.

- The focused dataset, proposals, and widget tests passed (40 tests).
- The full offline suite passed 576 tests. The sandbox skipped one CPU-DDP
  test because it requires loopback. Ruff lint, Ruff formatting, and the Git
  whitespace check passed.
- Seven warm saves per cohort size, using valid synthetic manifests and a
  128 × 64 PNG, took a median of 5.3 ms for 500 rows and 44.9 ms for 5,000
  rows. This included PNG validation for the saved sample, JSON parsing and
  serialization, cohort comparison, and atomic replacement. Initial
  publication and widget interaction were outside the timed interval.
