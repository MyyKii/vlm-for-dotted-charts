# DINOv3 and Qwen chart adapters

- Added a frozen pinned DINOv3 encoder, small spatial detection head and
  original-pixel decoding. Added the versioned Qwen user prompt, processor,
  response parser and manifest-derived JSONL targets.
- Added a common crop, resize and padding transform. Its original-pixel box
  conversions are used with both adapters. Recorded actual Qwen processor size
  from the image grid. Documented the input and grounding contract.
- Passed 31 focused tests and Ruff lint, covering a tiny local DINOv3 model,
  head-only gradients, the installed Qwen processor and box round trips. The
  pretrained weights and real Qwen grounding remain to be verified on a
  suitable run.
