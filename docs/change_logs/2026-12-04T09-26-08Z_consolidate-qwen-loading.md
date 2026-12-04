# Consolidate Qwen loading

The shared loader now passes one resolved Hub commit to the model, processor, PEFT adapter, and run metadata. A local checkpoint uses its directory. Restoring a Hub adapter checks its base model and commit, including explicitly supplied tags and branches. The code uses the already installed Hugging Face Hub library and declares the minimum version for its public revision API.

Removed `load_qwen()`, three reads of the model's private commit attribute, and a second read of the PEFT configuration. Scoped the DINOv3 adapter import to DINOv3 training. Removed `export-qwen`, `write_qwen_jsonl()`, and the export-only path-string branch in `user_messages()`. The CLI, guide, and implementation plan now use direct manifest-based training. The 13 experiment source files went from 1,678 to 1,663 physical lines after adding the revision checks.

All 46 offline experiment tests passed. They load a tiny local Qwen checkpoint and use a local Hub cache and real PEFT adapter files to check pinned SHA, matching ref, moved ref, and mismatched base handling. The CPU test substitutes the CUDA device and quantization operations. Focused Ruff lint and format checks passed.
