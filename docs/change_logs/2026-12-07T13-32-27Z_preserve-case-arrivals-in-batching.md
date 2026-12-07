# Preserve case arrivals in batching

- The batch resolver protects the first event of each complete selected case,
  using timestamp and source-row order immediately before the step. The
  protected events still bound their neighbors. Explicit targets that name
  a protected event fail, and automatic selection counts cases only after
  removing protected events.
- New batches record `exclude_first_case_event_v1` in the manifest and
  variant identity. Reloading checks the policy against the frame reconstructed
  before each step. Unmarked batch manifests still load under the legacy
  rules. A BPIC2012 control and gap-only variant both kept their exact IDs
  when compared with the pre-refactor code.
- The Phase-2 and experiment guides document the policy, smoke results,
  and how to generate a new cohort under fresh output paths.

## Checks

- All 200 Phase-2 tests and 55 focused rendering, export, proposal, and series
  tests passed. The full offline suite passed 586 tests. One CPU-DDP test
  skipped because the sandbox blocks loopback. Ruff lint, Ruff formatting,
  and `git diff --check` passed.
- Generated ten temporary series variants and 20 paired PNGs with the normal
  generator. Verified original-pixel proposal coverage and compared first
  event IDs and timestamps before and after each batch, including a
  one-event case. Inspected one annotated chart from each source visually.
- BPIC2012 jobs 120, 184, and 323 moved 14 of 22, 14 of 34, and 21 of 30
  requested events. The eligible case counts account for those shortfalls.
  Every tested job met its 12-event minimum. The smoke used the checked-in
  series recipes and left the full-series regeneration for a separate run.
- The earlier BPIC2013 review chart 4 still reloads with its eight legacy
  changed case starts. Existing source logs, charts, and annotations were
  preserved.
