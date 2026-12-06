# Plan chart counts by source split

The optional cohort JSON sets the training chart target and assigns independent
source groups to train, validation, and test. Series commands can preflight
multiple per-source plans before generating variants. Counts include both roles
of a paired export, and the report shows any difference from 80/10/10 targets.
The existing BPIC2012 pilot configuration retains its train-only assignments.

The review notebook and experiment CLI now show the same split summary for
target, present, reviewed, and fully resolved charts. The guide documents the
cohort example and the validation split for new model comparisons. Legacy
selection splits remain supported.

- The series, dataset, and experiment tests passed (34 tests). The series tests
  verify the split targets, both-role counts, and that cross-split fingerprints
  stop generation before artifacts are published.
