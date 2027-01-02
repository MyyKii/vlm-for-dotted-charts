"""Native Transformers image processing, PEFT adapters and CUDA generation."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from os import environ

from dotted_charts.data.samples import load_sample_image
from dotted_charts.models.image_space import ImageTransform
from dotted_charts.models.predictions import ChartPrediction
from dotted_charts.models.qwen import BASE_PROMPT, chart_message, json_target, parse_response

TURN_END = "<|im_end|>"


class UnsupportedChartAspectRatio(ValueError):
    """The native resize cannot process this chart geometry."""


def load_model(settings, *, offline):
    import torch
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        set_seed,
    )

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The Qwen CUDA route requires a CUDA device with native BF16")
    if (
        torch.cuda.device_count() != 1
        or torch.distributed.is_initialized()
        or int(environ.get("WORLD_SIZE", "1")) != 1
    ):
        raise ValueError("Expose one CUDA GPU to one process for a Qwen run")
    set_seed(settings["seed"])
    device = torch.cuda.current_device()
    torch.cuda.reset_peak_memory_stats(device)
    options = dict(revision=settings["revision"], local_files_only=offline, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(settings["model_id"], **options)
    if type(processor).__name__ != "Qwen3VLProcessor":
        raise ValueError("The CUDA route requires the native Qwen3VLProcessor")
    image_processor = processor.image_processor
    if settings["max_pixels"] < image_processor.size["shortest_edge"]:
        raise ValueError("Pixel budget is below the native processor minimum")
    image_processor.size = {**image_processor.size, "longest_edge": settings["max_pixels"]}

    quantization = None
    if settings["quantization"] == "nf4":
        from peft import prepare_model_for_kbit_training

        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForImageTextToText.from_pretrained(
        settings["model_id"],
        **options,
        dtype=torch.bfloat16,
        device_map={"": device},
        quantization_config=quantization,
    )
    if model.config.model_type not in {"qwen3_5", "qwen3_vl"}:
        raise ValueError(f"Unsupported CUDA Qwen architecture {model.config.model_type!r}")
    if bool(getattr(model, "is_quantized", False)) != (quantization is not None):
        raise ValueError("The loaded model does not match the requested quantization")
    if quantization is not None:
        effective = model.hf_quantizer.quantization_config
        if (
            not isinstance(effective, BitsAndBytesConfig)
            or not getattr(model, "is_loaded_in_4bit", False)
            or effective.bnb_4bit_quant_type != "nf4"
            or not effective.bnb_4bit_use_double_quant
            or effective.bnb_4bit_compute_dtype != torch.bfloat16
        ):
            raise ValueError(
                "The loaded model does not use BitsAndBytes NF4 double quantization with BF16"
            )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    precision = sorted({str(param.dtype) for param in model.parameters()})
    return model, processor, precision


def resolve_targets(module_names, targets):
    """Expand each selector in the language projections or explicit vision merger."""
    names = tuple(module_names)
    selected = set()
    for target in targets:
        matches = {
            name
            for name in names
            if (
                name.startswith("model.language_model.layers.")
                and any(part in name.split(".") for part in ("self_attn", "linear_attn", "mlp"))
                and (name == target or name.endswith("." + target))
            )
            or (name.startswith("model.visual.merger.") and name == target)
        }
        if not matches:
            raise ValueError(f"No supported Qwen LoRA projection matches {target!r}")
        selected.update(matches)
    return sorted(selected)


def attach_adapter(model, settings, path=None, *, training):
    from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
    from torch import nn

    targets = resolve_targets(
        (name for name, module in model.named_modules() if isinstance(module, nn.Linear)),
        settings["target_modules"],
    )
    expected = dict(
        r=settings["rank"],
        lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"],
        target_modules=set(targets),
        bias="none",
        revision=settings["revision"],
        base_model_name_or_path=settings["model_id"],
    )
    if path is None:
        model = get_peft_model(model, LoraConfig(**expected, task_type="CAUSAL_LM"))
    else:
        saved = PeftConfig.from_pretrained(path)
        if (
            not isinstance(saved, LoraConfig)
            or any(getattr(saved, key) != value for key, value in expected.items())
            or saved.modules_to_save
            or saved.task_type != "CAUSAL_LM"
        ):
            raise ValueError("PEFT adapter does not match the configured model and LoRA targets")
        model = PeftModel.from_pretrained(model, path, is_trainable=training)

    expected_names = {
        f"base_model.model.{target}.lora_{side}.default.weight"
        for target in targets
        for side in ("A", "B")
    }
    parameters = dict(model.named_parameters())
    adapter_names = {name for name in parameters if ".lora_" in name}
    trainable = {name for name, parameter in parameters.items() if parameter.requires_grad}
    if adapter_names != expected_names or trainable != (expected_names if training else set()):
        raise ValueError("Unexpected PEFT adapter or trainable parameter set")
    if training:
        # The vocabulary is fixed. Keep the Trainer's native PEFT save adapter-only
        # and bypass PEFT's automatic probe of the base repository on the Hub.
        model.save_pretrained = partial(model.save_pretrained, save_embedding_layers=False)
        # Trainer resume calls PEFT load_adapter again after TRL has selected
        # the training dtype. Preserve that dtype during the native reload.
        model.load_adapter = partial(model.load_adapter, autocast_adapter_dtype=False)
    return model, adapter_tensors(model)


def adapter_tensors(model, *, trainable_only=False):
    from peft import get_peft_model_state_dict

    parameters = {name: param for name, param in model.named_parameters() if ".lora_" in name}
    if (
        trainable_only
        and {name for name, param in model.named_parameters() if param.requires_grad}
        != parameters.keys()
    ):
        raise ValueError("The Trainer changed the set of trainable CUDA adapter tensors")
    state = get_peft_model_state_dict(model, state_dict=parameters, save_embedding_layers=False)
    return {
        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        for name, tensor in state.items()
    }


def image_transforms(images, grids, patch_size):
    transforms = []
    for image, (time, height, width) in zip(images, grids, strict=True):
        if time != 1 or min(height, width) <= 0:
            raise ValueError("Expected a positive spatial grid for a single chart image")
        raster = (int(width) * patch_size, int(height) * patch_size)
        transforms.append(ImageTransform(image.size, raster, raster))
    return transforms


def messages_for_chart():
    return [{"role": "system", "content": BASE_PROMPT}, chart_message()]


def assistant_span(ids, mask, target, end_id):
    """Keep the exact answer including the turn terminator within the native mask."""
    stops = [
        index
        for index, (token, keep) in enumerate(zip(ids, mask, strict=True))
        if keep and token == end_id
    ]
    if len(stops) != 1:
        raise ValueError("Native assistant mask must include exactly one turn terminator")
    stop = stops[0] + 1
    start = stop - len(target)
    if start < 1 or ids[start:stop] != target or not all(mask[start:stop]):
        raise ValueError("Native assistant mask does not cover the complete JSON answer")
    return start, stop


def resized_shape(size, processor, chart_id):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    width, height = size
    try:
        return smart_resize(
            height,
            width,
            factor=processor.patch_size * processor.merge_size,
            min_pixels=processor.size["shortest_edge"],
            max_pixels=processor.size["longest_edge"],
        )
    except ValueError as error:
        # Aspect ratio is the pinned smart_resize's only ValueError for valid dimensions.
        raise UnsupportedChartAspectRatio(f"Chart {chart_id}: {error}") from error


def _load_chart(sample):
    image = load_sample_image(sample)
    if image.size != (sample.width, sample.height):
        raise ValueError(f"CUDA chart {sample.chart_id}: image dimensions changed")
    return image


def training_collator(processor, limit, rasters):
    import torch
    from trl.chat_template_utils import get_training_chat_template

    template = get_training_chat_template(processor, require_prefix_preservation=False)
    image_processor = processor.image_processor
    tokenizer = processor.tokenizer
    end_id = tokenizer.convert_tokens_to_ids(TURN_END)
    if end_id is None or end_id == tokenizer.unk_token_id:
        raise ValueError("Qwen tokenizer has no assistant turn terminator")

    def collate(examples):
        messages, images, targets, planned = [], [], [], []
        for example in examples:
            sample = example["sample"]
            image = _load_chart(sample)
            height, width = resized_shape(image.size, image_processor, sample.chart_id)
            transform = ImageTransform(image.size, (width, height), (width, height))
            target = json_target(sample, transform)
            conversation = messages_for_chart()
            prefix = processor.apply_chat_template(
                conversation, enable_thinking=False, add_generation_prompt=True
            )
            conversation.append({"role": "assistant", "content": target})
            full = processor.apply_chat_template(
                conversation, chat_template=template, enable_thinking=False
            )
            if full.rstrip("\n") != prefix + target + TURN_END:
                raise ValueError(
                    f"Chart {sample.chart_id}: native training and generation prefixes differ"
                )
            messages.append(conversation)
            images.append(image)
            planned.append(transform)
            targets.append(tokenizer(target + TURN_END, add_special_tokens=False)["input_ids"])

        batch = processor.apply_chat_template(
            messages,
            chat_template=template,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            return_assistant_tokens_mask=True,
            enable_thinking=False,
            processor_kwargs={
                "images": [[image] for image in images],
                "padding": True,
                "padding_side": "right",
                "truncation": False,
                "add_special_tokens": False,
            },
        )
        actual = image_transforms(images, batch["image_grid_thw"], image_processor.patch_size)
        if actual != planned:
            raise ValueError("Native training raster differs from the JSON target raster")
        mask = batch.pop("assistant_masks")
        ids = batch["input_ids"]
        labels = torch.full_like(ids, -100)
        for row, (example, target) in enumerate(zip(examples, targets, strict=True)):
            chart = example["sample"].chart_id
            length = int(batch["attention_mask"][row].sum())
            if length > limit:
                raise ValueError(f"Chart {chart}: {length} tokens exceed sequence limit {limit}")
            try:
                start, stop = assistant_span(
                    ids[row, :length].tolist(), mask[row, :length].tolist(), target, end_id
                )
            except ValueError as error:
                raise ValueError(f"Chart {chart}: {error}") from error
            labels[row, start:stop] = ids[row, start:stop]
        rasters.update(actual)
        batch["labels"] = labels
        return dict(batch)

    return collate


def _generation_inputs(processor, messages, images):
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
        sanitize_control_tokens=False,
        processor_kwargs={"images": images, "truncation": False, "add_special_tokens": False},
    )
    transforms = image_transforms(
        images, inputs["image_grid_thw"], processor.image_processor.patch_size
    )
    return inputs, transforms


def predict(
    model, processor, samples, demonstrations, *, max_new_tokens, rasters, adapter_off=False
):
    import torch

    messages = messages_for_chart()[:1]
    images = []
    demo_rasters = []
    for sample in demonstrations:
        image = _load_chart(sample)
        turn = chart_message()
        visuals = processor.image_processor([image], return_tensors="pt")
        (transform,) = image_transforms(
            [image], visuals["image_grid_thw"], processor.image_processor.patch_size
        )
        messages.extend((turn, {"role": "assistant", "content": json_target(sample, transform)}))
        images.append(image)
        demo_rasters.append(transform)
    messages.append(chart_message())
    predictions = []
    end_id = processor.tokenizer.convert_tokens_to_ids(TURN_END)
    if end_id is None or end_id == processor.tokenizer.unk_token_id:
        raise ValueError("Qwen tokenizer has no assistant turn terminator")
    eos = model.generation_config.eos_token_id
    stop_ids = list(dict.fromkeys([*(eos if isinstance(eos, list) else [eos]), end_id]))
    stop_ids = [token for token in stop_ids if token is not None]
    was_training = model.training
    model.eval()
    try:
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16)
            if model.device.type == "cuda"
            else nullcontext(),
            model.disable_adapter() if adapter_off else nullcontext(),
        ):
            for sample in samples:
                image = _load_chart(sample)
                try:
                    resized_shape(image.size, processor.image_processor, sample.chart_id)
                except UnsupportedChartAspectRatio as error:
                    predictions.append(ChartPrediction(sample.chart_id, errors=(str(error),)))
                    continue
                inputs, transforms = _generation_inputs(processor, messages, [*images, image])
                if transforms[:-1] != demo_rasters:
                    raise ValueError(
                        f"CUDA chart {sample.chart_id}: processor changed a demonstration raster"
                    )
                rasters.update(transforms)
                try:
                    output = model.generate(
                        **inputs.to(model.device),
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=max_new_tokens,
                        eos_token_id=stop_ids,
                    )
                except torch.OutOfMemoryError as error:
                    raise RuntimeError(
                        f"CUDA inference failed for chart {sample.chart_id}: {error}"
                    ) from error
                tokens = output[0, inputs["input_ids"].shape[1] :].tolist()
                options = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
                raw = processor.tokenizer.decode(tokens, **options)
                text = (
                    processor.tokenizer.decode(tokens[:-1], **options)
                    if tokens and tokens[-1] in stop_ids
                    else raw
                )
                predictions.append(
                    replace(parse_response(sample.chart_id, text, transforms[-1]), raw_output=raw)
                )
    finally:
        model.train(was_training)
    return predictions
