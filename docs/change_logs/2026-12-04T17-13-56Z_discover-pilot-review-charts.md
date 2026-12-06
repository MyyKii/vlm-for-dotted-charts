# Discover pilot review charts

- The review notebook now discovers chart exports recursively under a configurable chart root. Its defaults point to the twenty-chart BPIC2012 pilot, with automatic selection of the next pending chart.
- Updated the training guide to describe directory discovery and reopening a saved draft.
- Executed the updated notebook cells with all twenty local pilot exports and a temporary draft. The review opened the first pending chart. Passed seventeen annotation tests, Ruff lint, and `git diff --check`.
