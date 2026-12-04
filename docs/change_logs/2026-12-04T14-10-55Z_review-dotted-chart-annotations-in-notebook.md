# Review dotted chart annotations in the notebook

The existing review notebook now displays the saved PNG beside a proposal overlay. It prepopulates the labels and boxes and leaves visibility unset and evidence blank. After confirming the whole chart, reviewers can save edited or additional instances to `dataset.json`. The save validates the current chart, preserves previous reviews, and leaves the original PNG and draft readable for comparison.

All 34 focused tests passed. They cover blank evidence, corrected boxes, added instances, and reloading a positive, a confirmed negative, and an ambiguous chart. A headless run of the notebook cells drafted, displayed, and published two synthetic chart reviews with unchanged PNG bytes and draft. Focused Ruff lint and whitespace checks passed.
