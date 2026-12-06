# Interactive chart review

The review notebook now shows the original chart in an ipympl editor. Reviewers
select a proposal, check its class and visibility, and draw, move, or resize
its box in original PNG pixels. Edits to existing boxes require the whole
box to be in view. The editor uses `save_review()` to publish verified
instances to the shared `dataset.json` and loads those instances on reopening.

The notebook dependency group adds ipympl and ipywidgets. The refactor removes
`training.review`, the static review overlay, and the overlay's review-specific
caption sizing. Both guides describe the new workflow. The integration test
now checks rejection of an unboxed visible proposal and round-trips the
coordinates after supplying its box.

The refactor changes the count from 287 to 314 physical Python lines across the
notebook code cells, `training/review.py`, and `rendering/overlays.py`. The count
includes blank lines and excludes notebook output and the backend magic.

- Agg confirmed that full-view and zoomed selections map to the same original
  pixels and reproduced the selector's viewport clipping.
- The ipympl backend smoke test used simulated mouse events and a temporary
  dataset. It checked the two same-class selections, zoomed resize, clipped
  edit rejection, moving, drawing, validation, an empty negative, and reopening.
- The isolated VS Code preflight displayed the widget canvas using the local
  widget assets. The final execution request for the full review cell was
  declined, leaving the live editing check open.
- All 40 focused tests passed. The full offline suite reported 553 passes,
  one DDP skip due to restricted loopback listeners, and the existing MLflow
  SQLAlchemy deprecation warning. Notebook validation, Ruff lint and format,
  and whitespace checks passed.
