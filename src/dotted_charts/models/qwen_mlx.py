"""Native MLX-VLM input, adapters and inference for Qwen."""

import platform
import re
from collections.abc import Sequence
from errno import EDQUOT, EMFILE, ENFILE, ENOBUFS, ENOMEM, ENOSPC
from pathlib import Path

from dotted_charts.data.samples import Sample, load_sample_image
from dotted_charts.models.image_space import ImageTransform
from dotted_charts.models.predictions import ChartPrediction
from dotted_charts.models.qwen import BASE_PROMPT, chart_message, json_target, parse_response

LANGUAGE_PROJECTIONS = frozenset(
    "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj "
    "in_proj_qkv in_proj_z in_proj_b in_proj_a out_proj".split()
)


def load_model(settings: dict, *, offline: bool):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("The MLX backend requires Apple Silicon")
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_vlm import load

    if not mx.metal.is_available():
        raise ValueError("The MLX backend requires a Metal device")
    mx.set_default_device(mx.gpu)
    mx.random.seed(settings["seed"])
    mx.reset_peak_memory()
    path = snapshot_download(
        settings["model_id"], revision=settings["revision"], local_files_only=offline
    )
    if Path(path).name != settings["revision"]:
        raise ValueError("Resolved snapshot does not match the pinned model revision")
    model, processor = load(path)
    config = vars(model.config)
    if not str(config["model_type"]).startswith("qwen") or not hasattr(model, "language_model"):
        raise ValueError("Expected a native multimodal Qwen model")
    from mlx.utils import tree_flatten

    floating = {
        parameter.dtype
        for name, parameter in tree_flatten(model.language_model.parameters())
        if name.endswith(".weight") and mx.issubdtype(parameter.dtype, mx.floating)
    }
    if floating != {mx.bfloat16}:
        raise ValueError(f"Expected BF16 language weights, found {floating}")
    from mlx import nn

    quantized = {
        (module.bits, module.group_size, module.mode)
        for _, module in model.language_model.named_modules()
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding))
    }
    expected = (
        {(4, settings["group_size"], "affine")} if settings["quantization"] == "4bit" else set()
    )
    if quantized != expected:
        raise ValueError(f"Expected language quantization {expected}, found {quantized}")
    processor.image_processor.max_pixels = settings["max_pixels"]
    base_dtypes = {
        component: sorted({str(parameter.dtype) for _, parameter in tree_flatten(parameters)})
        for component, parameters in (
            ("model", model.parameters()),
            ("language_model", model.language_model.parameters()),
            ("vision_tower", model.vision_tower.parameters()),
        )
    }
    embedding = model.language_model.model.embed_tokens
    vision_projection = model.vision_tower.patch_embed.proj
    precision = {
        "base_tensor_dtypes": base_dtypes,
        "language_embedding_dtype": str(
            (
                embedding.scales
                if isinstance(embedding, nn.QuantizedEmbedding)
                else embedding.weight
            ).dtype
        ),
        "vision_input_dtype": str(vision_projection.weight.dtype),
        "training_cross_entropy_dtype": str(mx.float32),
    }
    return model, processor, precision


def completion_mask(
    prefix: Sequence[int], tokens: Sequence[int], *, end_id: int, image_id: int, limit: int
) -> list[int]:
    if len(tokens) > limit:
        raise ValueError(f"Sequence has {len(tokens)} tokens and exceeds max_seq_length={limit}")
    start = len(prefix)
    if not prefix or list(tokens[:start]) != list(prefix):
        raise ValueError("Assistant target does not follow the native generation prefix")
    ends = [i for i in range(start, len(tokens)) if tokens[i] == end_id]
    if len(ends) != 1 or ends[0] == start or image_id in tokens[start:]:
        raise ValueError("Expected one nonempty assistant target ending in the native end token")
    return [int(start <= i <= ends[0]) for i in range(len(tokens))]


def _prepare(model, processor, messages, images, *, generation: bool):
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import prepare_inputs

    prompt = apply_chat_template(
        processor,
        model.config,
        messages,
        num_images=len(images),
        add_generation_prompt=generation,
        enable_thinking=False,
        preserve_thinking=False,
    )
    return prepare_inputs(
        processor,
        images=images,
        prompts=prompt,
        padding=False,
        truncation=False,
        image_token_index=model.config.image_token_index,
    )


def image_transforms(images, grids, *, patch_size: int, max_pixels: int) -> list[ImageTransform]:
    transforms = []
    for image, (frames, rows, columns) in zip(images, grids, strict=True):
        size = (columns * patch_size, rows * patch_size)
        if frames != 1 or size[0] * size[1] > max_pixels:
            raise ValueError(f"Unexpected image grid {(frames, rows, columns)} for {image.size}")
        transforms.append(ImageTransform(image.size, size, size))
    return transforms


def _transforms(processor, images, inputs) -> list[ImageTransform]:
    image_processor = processor.image_processor
    return image_transforms(
        images,
        inputs["image_grid_thw"].tolist(),
        patch_size=image_processor.patch_size,
        max_pixels=image_processor.max_pixels,
    )


def training_example(model, processor, sample: Sample, limit: int):
    import mlx.core as mx

    images = [load_sample_image(sample)]
    messages = [{"role": "system", "content": BASE_PROMPT}, chart_message()]
    prefix = _prepare(model, processor, messages, images, generation=True)
    (transform,) = _transforms(processor, images, prefix)
    messages.append({"role": "assistant", "content": json_target(sample, transform)})
    inputs = _prepare(model, processor, messages, images, generation=False)
    if [transform] != _transforms(processor, images, inputs):
        raise ValueError(f"Chart {sample.chart_id}: native training and generation rasters differ")
    try:
        mask = completion_mask(
            prefix["input_ids"][0].tolist(),
            inputs["input_ids"][0].tolist(),
            end_id=processor.tokenizer.convert_tokens_to_ids("<|im_end|>"),
            image_id=model.config.image_token_index,
            limit=limit,
        )
    except ValueError as error:
        raise ValueError(f"Chart {sample.chart_id}: {error}") from error
    inputs["completion_mask"] = mx.array([mask])
    return inputs, transform


def _resource_error(error: BaseException) -> BaseException | None:
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if (
            isinstance(current, MemoryError)
            or isinstance(current, OSError)
            and current.errno in {ENOMEM, ENOBUFS, ENOSPC, EMFILE, ENFILE, EDQUOT}
            or re.search(
                r"out\s*of\s*(gpu |device |system )?memory|allocat\w* failed"
                r"|(?:failed to|unable to|could not|cannot) allocat"
                r"|insufficient memory|memory limit|bad_alloc|resource exhausted",
                str(current),
                re.IGNORECASE,
            )
        ):
            return current
        pending.extend(cause for cause in (current.__context__, current.__cause__) if cause)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
    return None


def predict(model, processor, samples, demonstrations, *, max_new_tokens: int, rasters: set):
    from mlx_vlm import generate

    messages = [{"role": "system", "content": BASE_PROMPT}]
    demo_images = []
    demo_transforms = []
    for example in demonstrations:
        image = load_sample_image(example)
        turn = chart_message()
        inputs = _prepare(model, processor, [messages[0], turn], [image], generation=True)
        (transform,) = _transforms(processor, [image], inputs)
        demo_transforms.append(transform)
        rasters.add(transform)
        messages.extend((turn, {"role": "assistant", "content": json_target(example, transform)}))
        demo_images.append(image)
    model.eval()
    primary_messages = [*messages, chart_message()]
    predictions = []
    for sample in samples:
        try:
            images = [*demo_images, load_sample_image(sample)]
            inputs = _prepare(model, processor, primary_messages, images, generation=True)
            *effective_demos, transform = _transforms(processor, images, inputs)
            if effective_demos != demo_transforms:
                raise ValueError("Native processor changed a demonstration raster in the query")
            rasters.add(transform)
            inputs["mask"] = inputs.pop("attention_mask")
            result = generate(
                model, processor, prompt="", **inputs, temperature=0.0, max_tokens=max_new_tokens
            )
            predictions.append(parse_response(sample.chart_id, result.text, transform))
        except Exception as error:
            if resource := _resource_error(error):
                detail = str(resource) or type(resource).__name__
                raise RuntimeError(
                    f"Resource failure during MLX inference for chart {sample.chart_id}: {detail}"
                ) from error
            if not isinstance(error, (OSError, RuntimeError, ValueError)):
                raise
            predictions.append(ChartPrediction(sample.chart_id, errors=(str(error),)))
    return predictions


def attach_adapter(model, settings: dict, weights: Path | None = None) -> dict:
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_flatten
    from mlx_vlm.trainer.peft.utils import get_peft_model

    available = [
        name
        for name, module in model.named_modules()
        if isinstance(module, (nn.Linear, nn.QuantizedLinear))
        and (
            (name.startswith("language_model.") and name.rsplit(".", 1)[-1] in LANGUAGE_PROJECTIONS)
            or name.startswith("vision_tower.merger.")
        )
    ]
    targets = set()
    for target in settings["target_modules"]:
        resolved = [
            name
            for name in available
            if name == target
            or (name.startswith("language_model.") and name.endswith("." + target))
        ]
        if not resolved:
            raise ValueError(f"No allowed adapter projection matches {target!r}")
        targets.update(resolved)
    get_peft_model(
        model,
        sorted(targets),
        rank=settings["rank"],
        alpha=settings["alpha"],
        dropout=settings["dropout"],
        verbose=False,
    )
    parameters = dict(tree_flatten(model.trainable_parameters()))
    if set(parameters) != {f"{name}.lora_{suffix}" for name in targets for suffix in ("a", "b")}:
        raise ValueError("Trainable weights do not match the resolved LoRA targets")

    def tensor_specs(tensors):
        return {
            name: {"shape": list(parameter.shape), "dtype": str(parameter.dtype)}
            for name, parameter in tensors.items()
        }

    specs = tensor_specs(parameters)
    if weights is not None:
        saved = mx.load(str(weights))
        if tensor_specs(saved) != specs:
            raise ValueError(
                "Checkpoint tensors do not match the resolved LoRA names, shapes and dtypes"
            )
        model.load_weights(list(saved.items()), strict=False)
    return specs
