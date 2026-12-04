# Limit the Qwen training projection

Qwen generation and training move the original processor batch with `BatchFeature.to()`. Removed the dictionary conversion, two manual tensor-transfer comprehensions, and the full prompt-sized loss label tensor. The supervised forward pass keeps the full multimodal input and projects the answer plus the position that predicts its first token. The 13 experiment source files went from 1,670 to 1,673 physical lines with the updated type signatures.

All 48 offline experiment tests passed. The tiny checkpoint test compares the full-projection loss and every trainable adapter gradient with a training step through the regular entry point. It also checks the first supervised token, EOS, and the retained image inputs. The local checkpoint's byte-level tokenizer projected 118 of 496 positions on the two-instance sample. Focused Ruff lint and format checks passed.

The local runtime has no CUDA device. Peak GPU memory and latency measurements for QLoRA are pending a CUDA smoke run.
