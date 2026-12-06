# Simplify review overlay captions

- Replaced the filled label background with smaller text placed directly above the bounding box. The caption still matches the number used in the review prompt.
- Updated the notebook, box drawing helper, and review guide. Added a test that checks that the caption renders with the chart background visible underneath.
- Passed 40 focused annotation and dataset tests, Ruff lint and format checks, and `git diff --check`. Inspected the change on a scaled BPIC2012 preview.
