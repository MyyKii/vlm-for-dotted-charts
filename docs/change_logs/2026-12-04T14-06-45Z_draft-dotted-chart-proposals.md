# Draft dotted chart annotation proposals

`draft_dataset(include_proposals=True)` checks the exported PNG and records stable proposals from the validated source variant. Temporal-gap boxes use the saved plot geometry and flag clipping or the absence of visible event context on either side. Batch boxes use the final positions and raster extent of target markers that pass the saved view filters. Baselines and controls get an empty proposal list.

Samples carrying the draft-only field stay pending with empty instances. The loader rejects a verified status on any draft sample, including an empty proposal list.

All 92 rendering and dataset tests passed. They cover complete and clipped gaps, missing context, exact-timestamp batches, filtered events, baseline and control exports, PNG and variant binding, and draft eligibility. Focused Ruff lint and whitespace checks passed.
