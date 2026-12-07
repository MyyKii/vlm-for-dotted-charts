# Enable natural gap proposals for all BPIC splits

The review notebook takes the enabled source groups from the cohort mapping,
so BPIC2012, BPIC2013, and BPIC2020 use the same 30-minute threshold when
their drafts are created. The experiment guide records the scope.

Both notebook cells ran in an in-process Jupyter kernel against the existing
63 BPIC2013 PNGs. The rebuilt draft verified the original image paths and
checksums, produced 104 natural gap proposals, and opened at 0/63 reviewed.
The prior manifests were moved into a local backup. The next saved review
will create a new `dataset.json`.

All 33 focused proposal and widget tests passed. Ruff lint, Ruff formatting,
and `git diff --check` passed.
