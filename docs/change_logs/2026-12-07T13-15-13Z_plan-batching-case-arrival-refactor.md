# Plan arrival-preserving batching

- Added `docs/batching_case_arrival_refactoring_plan.md`. It traces the
  current selection, timestamp assignment, validation, and rendering behavior
  and specifies how future batch injections will preserve the first event of
  each case.
- The plan covers deterministic tie-breaking, explicit event targets,
  feasibility, provenance, legacy reads, and a staged smoke check for the
  BPIC2012 and BPIC2013 series.
- Verified the document links and `git diff --check`. All 194 existing
  pattern-injection tests passed against the current implementation.
- The refactor and chart regeneration are planned work. This change contains
  documentation only.
