# Clarify chart review prompts

- Reduced the review-overlay label size by about one third on the default chart width. The overlay and review prompts still use matching box numbers.
- Added numbered input choices and short visibility definitions. Prompts explain when Enter keeps existing values, what order to use for box coordinates, and how to confirm saving.
- Updated the notebook, review input helper, training and rendering guides, and focused prompt tests.
- All 39 focused tests passed, along with Ruff checks and `git diff --check`. Checked the smaller caption on a scaled BPIC2012 preview and verified with simulated input that the notebook saves only on explicit confirmation.
- Verification used a rendered preview and simulated input. Live interaction in JupyterLab was outside this check.
