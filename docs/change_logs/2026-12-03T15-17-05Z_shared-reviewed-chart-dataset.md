# Shared reviewed chart dataset

- Added the dataset v1 loader, pending draft manifests, and pixel-space review
  overlays. Both models can consume the same verified positives and negatives.
- Added split checks against renderer groups, known source fingerprints and
  duplicate decoded images. Documented researcher-led review and neutral windows.
- Passed 16 focused tests and Ruff lint. Exported and validated two actual
  BPIC2012 time-window charts in a temporary directory as pending review.
  The local charts require annotation review before use in a model run.
