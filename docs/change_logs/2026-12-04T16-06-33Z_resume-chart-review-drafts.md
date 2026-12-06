# Resume chart review drafts

- The review notebook opens a saved draft before generating proposals. New drafts are published exclusively after writing a complete manifest. This lets users rerun the draft cell with their chart selection still populated.
- Simplified review prompts and box numbering in the notebook and review helper. Updated the training and rendering guides to describe resuming a draft and saving a review.
- Passed 36 focused annotation and dataset tests, Ruff lint, and `git diff --check`. The updated notebook cells reopened the existing BPIC2012 draft twice and displayed the selected chart. Its draft bytes matched before and after the check.
- Verification used the notebook cells directly and synthetic review input. A browser session and model training were outside this check.
