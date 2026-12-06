# Separate chart review from dataset validation

`rendering.review` owns drafts, proposals, review status text, and atomic review
publication. The dataset loader remains the common integrity boundary. Drafting
reuses the sidecar it has already read. Later saves compare the ordered cohort
row by row while holding the existing publication lock.

The notebook, CLI, Qwen target builder, evaluator, and run metadata use the
updated interfaces. The unchanged BPIC2012 pilot selects 20 DINOv3 training
charts and 18 fully resolved charts. All 45 focused dataset, review, metrics,
and experiment tests passed. Ruff passed.
