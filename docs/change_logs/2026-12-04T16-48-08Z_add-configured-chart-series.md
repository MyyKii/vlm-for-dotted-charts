# Add a configured chart series

- Moved the BPIC2012 pilot settings into a versionable series plan. The plan describes 16 variants and 20 chart exports, including four matched baselines and two mixed recipes.
- Added a thin CLI that checks the plan and calls the existing injection, variant saving, and chart export functions. Updated the training guide with the dry-run and generation commands.
- Passed 31 focused CLI and rendering tests, Ruff checks, and `git diff --check`. The real pilot plan passed the dry run without writing variants or charts.
- Actual pilot generation and visual annotation review are separate steps. The dry run checks settings and counts, while the generation and review steps check injection feasibility and pattern visibility.
