# Train the initial DINOv3 head on 100 reviewed charts

- Set the DINOv3 smoke configuration to 100 steps and updated the experiment
  guide. A batch size of one gives one pass over the current annotated set.
- Loaded the existing training manifest and verified that the first 100
  steps cover all 100 resolved training IDs exactly once. Verified that the
  configuration starts a new head and the requested output path is free.
- Seven experiment tests and `git diff --check` passed. A full training run
  was outside this configuration check.
