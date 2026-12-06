# Align the experiment CLI and record the refactoring baseline

The README, experiment guide, CLI tests, and torchrun test use
`scripts/run_chart_experiment.py`. Both BPIC2012 pilot configs validated the
same 20 charts, of which 18 have fully resolved reviews.

The original scope of `src/training/*.py`, `src/evaluation/metrics.py`, and
the experiment CLI contains 2,127 physical lines and 84 definitions. Adding
the existing review notebook's code cells gives the comparison baseline of
2,416 physical lines, 2,161 nonblank and noncomment lines, and 90 definitions.
This scope also includes the extracted review module after the refactor.

AST function lengths average 21.98 lines and peak at 182 for `_train()`.
`loss_for()` is the 41-line stateful closure inside it. Ruff C901 reports
18 for `_train()`, 8 for `loss_for()`, and a sum of 329 across the scope.
The deepest control nesting is five levels in `_train()`. The observed
local optimizer-to-model path is
`train → _train → _fit → loss_for → loss_from_features → _chart_loss`.
The experiment tests and annotation proposal test have 1,893 physical and
1,694 nonblank and noncomment lines.

The full offline suite collected 555 tests and reported 554 passes, the
loopback-dependent DDP skip, and the existing MLflow SQLAlchemy warning.
