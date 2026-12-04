# Bind reviewed chart images

Dataset schema v2 binds each sample to the PNG checksum in the renderer sidecar. The loader compares the same file digest with both references. Recreate v1 manifests with `draft_dataset()` and recheck annotations against the bound charts before verifying them. The experiment guide and manifest example describe the update.

The loader still decodes every PNG. Single-split manifests skip RGB conversion, pixel serialization, hashing and duplicate-image lookup. Multi-split manifests still detect identical pixels in re-encoded files. The 13 experiment source files grew from 1,660 to 1,678 physical lines for the identity and decode checks.

All 44 offline experiment tests passed. They cover changed bytes with a matching sidecar, stale prediction identities, truncated PNGs, and re-encoded duplicates across splits. Focused Ruff lint passed. The local MLflow test emitted the existing SQLAlchemy deprecation warning.
