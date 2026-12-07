# Suggest natural temporal gaps during chart review

- The proposal builder scans adjacent distinct timestamps of the saved
  baseline or control view. Every interval of at least 30 minutes becomes a
  separate full-height plot box in original PNG pixels. The builder replays
  the saved role and filters, checks source provenance, and records the
  interval, duration, and heuristic origin.
- A new draft records the rule and enabled source groups. The notebook
  enables the rule for BPIC2012 training and shows the duration in the
  existing proposal hint. Published manifests contain the saved decisions
  and preserve compatible annotations from earlier cohorts.

## Verification

- The combined proposal, widget, and export run passed 42 tests. It covered
  the exact threshold, edges, filters, hidden and missing sources, subpixel
  boxes, saved decisions, and compatible review transfer.
- The temporary BPIC2012 smoke used preselected jobs 2, 6, 11, and 13.
  Inspection of the clean charts preceded generation of the five
  suggestions. The original PNGs confirmed each proposal's empty interior
  and marked boundaries. Independent reviewer rejection rates, missed gaps,
  correction rates, and review timings remain open.
- The full offline suite passed 600 tests. One CPU-DDP test skipped because
  the sandbox blocks loopback. Ruff lint, Ruff formatting, and
  `git diff --check` passed.
