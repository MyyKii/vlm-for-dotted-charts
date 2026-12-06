# Use verified chart reviews in training

The shared dataset reuses saved reviews. Confirmed visible and localized
partial instances provide positive targets. DINOv3 selects verified
training charts and masks unmatched classification targets for unresolved
instances. Boxed ambiguity masks the overlapping patches of its class.
Unboxed ambiguity and unboxed partial instances mask that class across
the chart. Confirmed matches retain classification and regression gradients.

QLoRA and evaluation select fully resolved reviews. Run identities record
`target_policy_version`, which requires fresh predictions for artifacts
created under the previous convention. The verified negative count uses
fully resolved reviews with empty targets. The notebook and validation CLI
show how a saved review can be used. The experiment guide documents model
selection, reporting training cohorts, and the annotation rules.

- Focused dataset and review checks passed all 35 tests. The adapter and
  final-training checks passed all 22 tests. Experiment, dataset, and
  evaluation checks passed all 39 tests in their focused run.
- The offline CLI smoke test trained a tiny DINOv3 model on mixed reviews
  and scored DINOv3 and fixture-backed Qwen zero-shot predictions on the same
  resolved selection IDs. It covered a fully masked training step and
  false positives on a confirmed hard negative.
- The ipympl backend smoke test saved and reopened a mixed review in a
  temporary dataset and checked the notebook's status message.
- The full offline suite reported 554 passes, one DDP skip due to restricted
  loopback listeners, and the existing MLflow SQLAlchemy deprecation warning.
  Notebook validation, Ruff lint and format, and whitespace checks passed.

Full batch coverage remains a separate change.
