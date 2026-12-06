# Keep the chart review editor open between saves

The review notebook now has two code cells for opening the cohort and starting
one editor. Rendering previews moved to the guide's Python example. The editor
reuses its canvas and selector as charts change. The instance menu shows the
class and review status, and the canvas uses original image pixels.

Saving confirms the whole chart and advances after successful validation. A
negative confirmation requires all instances to be rejected or the chart to
have no instances. Skipped charts stay pending, and previous verified charts
can be reopened with their saved coordinates. Storage and validation use the
existing review APIs.

- The focused widget and proposal tests passed (16 tests). The widget test
  exercised drawing in a zoomed view, save validation, skipping, and reopening.
- Both notebook cells ran in a local Jupyter kernel with the widget backend.
  Two fixture charts were reviewed and one reopened in the same editor.
- The computer-use approval denied access to VS Code, so its live frontend was
  unavailable. Human review time on the proposed 50–100-chart pilot remains
  to be measured.
