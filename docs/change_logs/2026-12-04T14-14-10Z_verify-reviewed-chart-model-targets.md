# Verify reviewed chart targets for both models

The offline experiment now publishes synthetic notebook-style reviews before training and scoring. It verifies that the DINOv3 head receives the corrected original-pixel box and the Qwen processor builds assistant labels from the same corrected box and reviewer evidence. Confirmed negatives remain eligible. The experiment guide and blueprint describe the notebook as the review workflow.

The focused checks reported 67 passes and one skip. The full offline suite reported 549 passes and one skip for the existing distributed test that requires a loopback listener. Repository-wide Ruff lint and format checks and whitespace checks passed. Drafting was also verified on four existing BPIC2012 exports. Both baselines received empty proposal lists, and the modified exports produced gap and batch proposals. The research pilot remains the place to assess annotation quality and reviewer effort.
