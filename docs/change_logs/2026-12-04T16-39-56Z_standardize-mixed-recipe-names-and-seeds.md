# Standardize mixed recipe names and seeds

- Renamed the bundled `multiple_patterns.json` example to `mixed-00.json` and updated its documentation links and command.
- Recorded each injection seed in `mixed-01.json` and `mixed-02.json` using their previous command-line seeds. Documented that the command-line seed still controls case sampling and supplies defaults for entries without an explicit seed.
- Passed 22 injection CLI tests and `git diff --check`. In-memory BPIC2012 runs before and after the edit produced identical variant IDs, event rows, and change records for each recipe under its previous run settings.
- The archived mixed example used a batch setup without the current `min_events` parameter. The rename preserves the current recipe contents.
