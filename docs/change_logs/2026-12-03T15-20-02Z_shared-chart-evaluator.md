# Shared chart detection metrics

- Added canonical pixel-space predictions and one evaluator for chart-level
  presence, IoU-based localization, invalid responses, and confirmed-negative
  false positives. Matching maximizes valid pairs before total IoU.
- Documented the prediction contract and metric definitions. Declared SciPy,
  already installed with the event-log stack, as the assignment solver.
- All 20 focused experiment tests and Ruff lint passed. Both model adapters
  will use this contract in the next phase.
