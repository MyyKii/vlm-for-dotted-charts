# Edit review box corners at high zoom

- Updated `src/rendering/review_notebook.py` to constrain box coordinates to
  the original PNG and let the axes clip only the display. Reviewers can
  resize a box by dragging a visible corner while the opposite corner is
  outside the zoomed view. The editor resets the view when opening a chart.
- Updated the guidance in `notebooks/review_charts.ipynb` and
  `docs/dotted_chart_experiments.md`. Extended `tests/rendering/test_review_notebook.py`
  to resize opposite corners at separate zoom levels and verify the saved
  original-pixel coordinates.
- The regression reproduced the failure before the fix. All 109 rendering
  and chart-dataset tests passed, with one `ipympl` toolbar deprecation warning.
  Ruff lint and format checks, `git diff --check`, and notebook JSON validation
  passed. The widget was exercised through automated mouse events. A manual
  VS Code session and the full repository test suite were outside this check.
