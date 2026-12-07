# Suggest natural gaps on modified charts

The review draft keeps existing injection proposals first and scans visible
timestamps for additional gaps of at least 30 minutes. Natural gaps with
positive UTC overlap with an injected gap are skipped when the injected
proposal has a box. A shared endpoint leaves two separate proposals.
Batching proposals remain available alongside either kind of gap.

The notebook opens the BPIC2012 v2 draft with the original 500 PNGs and the
two compatible reviews carried forward from v1. The migration added 242
gap proposals across 144 pending modified charts. A read-only ipympl smoke
check on a pending chart verified the batching option, natural gap hint,
and box position in original pixels.

- The 45 focused proposal, widget, and export tests passed, including the
  exact 30-minute threshold and UTC overlap and boundary cases.
- The full offline suite passed 603 tests. One CPU-DDP test skipped because
  the sandbox blocks loopback. Ruff lint, Ruff formatting, and
  `git diff --check` passed.
