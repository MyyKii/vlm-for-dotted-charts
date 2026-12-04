"""CUDA QLoRA using the Qwen inference processor and verified assistant targets."""

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from transformers import BatchFeature, ProcessorMixin

from training.dataset import Sample
from training.image_space import ImageTransform
from training.qwen import QwenConfig, answer_json, load_qwen_assets, prepare_qwen


@dataclass(frozen=True)
class QLoRAConfig(QwenConfig):
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_targets: tuple[str, ...] = ("q_proj", "v_proj")

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(type(n) is not int or n <= 0 for n in (self.lora_rank, self.lora_alpha)):
            raise ValueError("LoRA rank and alpha must be positive integers")
        targets = self.lora_targets
        if (
            not isinstance(targets, (tuple, list))
            or not targets
            or not all(isinstance(t, str) and t for t in targets)
        ):
            raise ValueError("lora_targets requires language projection names")
        object.__setattr__(self, "lora_targets", tuple(targets))


def supervised_inputs(
    processor: ProcessorMixin,
    image: Image.Image,
    sample: Sample,
    config: QwenConfig,
) -> tuple[BatchFeature, ImageTransform]:
    """Append the answer and label only the suffix used by the language-model head."""
    inputs, transform = prepare_qwen(processor, image, config)
    tokenizer = processor.tokenizer
    if tokenizer.eos_token_id is None:
        raise ValueError("The Qwen tokenizer needs an assistant end token")
    answer = tokenizer(
        answer_json(sample, config.explanations), add_special_tokens=False, return_tensors="pt"
    )["input_ids"]
    answer = torch.cat((answer, answer.new_tensor([[tokenizer.eos_token_id]])), dim=1)
    inputs["input_ids"] = torch.cat((inputs["input_ids"], answer), dim=1)
    # The final prompt logit predicts the first answer token after the causal shift.
    inputs["labels"] = torch.nn.functional.pad(answer, (1, 0), value=-100)
    inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(answer)), dim=1)
    if "mm_token_type_ids" in inputs:
        inputs["mm_token_type_ids"] = torch.cat(
            (inputs["mm_token_type_ids"], torch.zeros_like(answer)), dim=1
        )
    return inputs, transform


def load_qlora(config: QLoRAConfig, device: torch.device, adapter: Path | None = None):
    """Load an NF4 base and initialize or restore its language LoRA adapter."""
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.cuda is None:
        raise ValueError("Qwen QLoRA requires a CUDA device with bitsandbytes support")
    from peft import (
        LoraConfig,
        PeftConfig,
        PeftModel,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import BitsAndBytesConfig

    stored = PeftConfig.from_pretrained(adapter) if adapter is not None else None
    with torch.cuda.device(device):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model, processor, revision = load_qwen_assets(
        config,
        adapter_config=stored,
        dtype=dtype,
        quantization_config=quantization,
        device_map={"": device},
    )
    if adapter is None:
        targets = [
            name
            for name, _ in model.named_modules()
            if ".language_model." in name and name.rsplit(".", 1)[-1] in config.lora_targets
        ]
        if {name.rsplit(".", 1)[-1] for name in targets} != set(config.lora_targets):
            raise ValueError("The Qwen checkpoint lacks one or more requested language projections")
        model = prepare_model_for_kbit_training(
            model, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model = get_peft_model(
            model,
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                target_modules=targets,
                task_type="CAUSAL_LM",
                revision=revision,
            ),
        )
    else:
        model = PeftModel.from_pretrained(model, adapter, config=stored, is_trainable=False).eval()
    lora = model.peft_config["default"]
    effective = {
        "revision": revision,
        "quantization": "nf4-double",
        "compute_dtype": str(dtype),
        "lora_rank": lora.r,
        "lora_alpha": lora.lora_alpha,
        "lora_target_modules": sorted(lora.target_modules),
    }
    return model, processor, effective
