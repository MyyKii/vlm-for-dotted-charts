# Make narrow chart review boxes easier to inspect

The review notebook uses a thin, translucent outline and smaller hollow
handles so the selector covers fewer dots on narrow batching patterns.
The notebook instructions and the rendering and experiment guides show how
to enter and exit rectangle zoom and how to restore the full view.

The notebook validated successfully. A headless ipympl smoke test used a
narrow batching proposal and verified the selector styling, toolbar zoom,
and Home. Navigation preserved the box and the saved dataset. All 12
annotation-proposal tests passed. Ruff lint and format checks and
`git diff --check` passed. The live appearance in VS Code was not checked.
