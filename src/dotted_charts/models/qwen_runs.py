"""Run Qwen training, inference and image-free evaluation locally."""

import argparse
import math
import platform
import re
import subprocess
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from dotted_charts.data.patterns import PATTERN_KINDS
from dotted_charts.data.samples import check_sample_splits, prepare_samples
from dotted_charts.models import qwen_cuda, qwen_cuda_training
from dotted_charts.models.predictions import (
    RunMetadata,
    read_predictions,
    read_run_metadata,
    write_predictions,
    write_run_metadata,
)
from dotted_charts.models.qwen import BASE_PROMPT, PROMPT_VERSION, few_shot_samples
from dotted_charts.models.qwen_mlx import attach_adapter, load_model, predict
from dotted_charts.models.qwen_mlx_training import checkpoint, train, training_budget
from dotted_charts.models.run_data import (
    _code_state,
    _data,
    _digest,
    _git,
    _new_run,
    _protocol,
    _raster_details,
    _read_config,
    _recorded_split,
    _require_predictions,
    evaluation_run,
)

MODEL_DEFAULTS = {
    "backend": "mlx",
    "device": "gpu",
    "precision": "bf16",
    "quantization": "4bit",
    "group_size": 64,
    "seed": 42,
    "max_pixels": 2880000,
    "max_new_tokens": 1024,
}
CUDA_DEFAULTS = {
    **{key: value for key, value in MODEL_DEFAULTS.items() if key != "group_size"},
    "backend": "cuda",
    "device": "cuda",
    "quantization": "nf4",
}
TRAIN_DEFAULTS = {
    "batch_size": 1,
    "gradient_accumulation": 4,
    "gradient_checkpointing": True,
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "epochs": 3,
    "step_limit": None,
    "patience": None,
    "learning_rate": 1e-4,
    "scheduler": "cosine",
    "warmup_steps": 0,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "max_seq_length": 8192,
}
LORA_KEYS = ("rank", "alpha", "dropout", "target_modules")


def _settings(raw: dict, *, training: bool) -> dict:
    backend = raw.get("backend", "mlx")
    if backend not in ("mlx", "cuda"):
        raise ValueError("Qwen backend must be mlx or cuda")
    defaults = CUDA_DEFAULTS if backend == "cuda" else MODEL_DEFAULTS
    settings = defaults | (
        TRAIN_DEFAULTS if training else {"mode": "zero_shot", "few_shot_ids": []}
    )
    settings.update((key, raw[key]) for key in settings if key in raw)
    for key in ("model_id", "revision"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string")
        settings[key] = value
    if not re.fullmatch(r"[a-f0-9]{40}", settings["revision"]):
        raise ValueError("revision must be a pinned Hugging Face model commit SHA")
    if settings["precision"] != "bf16":
        raise ValueError("The Qwen route requires precision=bf16")
    if backend == "cuda":
        if settings["device"] not in ("cuda", "auto") or settings["quantization"] not in (
            "nf4",
            "none",
        ):
            raise ValueError("CUDA requires device=cuda or auto and quantization=nf4 or none")
        if "group_size" in raw:
            raise ValueError("group_size is specific to MLX quantization")
    elif settings["device"] != "gpu" or settings["quantization"] not in ("4bit", "none"):
        raise ValueError("MLX requires device=gpu and quantization=4bit or none")
    for key in ("group_size", "max_pixels", "max_new_tokens", "seed"):
        if key not in settings:
            continue
        minimum = {"max_pixels": 1024, "seed": 0}.get(key, 1)
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if training:
        for key in (
            "batch_size",
            "gradient_accumulation",
            "rank",
            "epochs",
            "max_seq_length",
            "warmup_steps",
            "step_limit",
            "patience",
        ):
            value = settings[key]
            if key in ("step_limit", "patience") and value is None:
                continue
            minimum = {"max_seq_length": 2, "warmup_steps": 0}.get(key, 1)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        for key in ("alpha", "dropout", "learning_rate", "weight_decay", "grad_clip"):
            value = settings[key]
            if key == "grad_clip" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
            if key in ("alpha", "learning_rate", "grad_clip") and value == 0:
                raise ValueError(f"{key} must be positive")
        if (
            type(settings["gradient_checkpointing"]) is not bool
            or settings["scheduler"] not in ("constant", "cosine")
            or settings["dropout"] >= 1
        ):
            raise ValueError("Invalid gradient_checkpointing, scheduler or dropout")
        keys = settings["target_modules"]
        if (
            not isinstance(keys, list)
            or not keys
            or any(not isinstance(key, str) or not key for key in keys)
        ):
            raise ValueError("target_modules must be a nonempty list of projection names")
    else:
        mode = settings["mode"]
        if mode not in ("zero_shot", "few_shot", "adapter_on", "adapter_off"):
            raise ValueError("Expected mode zero_shot, few_shot, adapter_on or adapter_off")
        ids = settings["few_shot_ids"]
        if not isinstance(ids, list) or any(not isinstance(item, str) or not item for item in ids):
            raise ValueError("few_shot_ids must be an ordered list of chart IDs")
        if bool(ids) != (mode == "few_shot"):
            raise ValueError("Supply few_shot_ids exactly when running few_shot mode")
    return settings


def _model_contract(settings, model, processor, precision):
    return dict(
        model_id=settings["model_id"],
        revision=settings["revision"],
        architecture=model.config.model_type,
        processor=type(processor).__name__,
        processor_revision=settings["revision"],
        backend=settings["backend"],
        precision=settings["precision"],
        native_precision=precision,
        quantization=settings["quantization"],
        **({"group_size": settings["group_size"]} if settings["backend"] == "mlx" else {}),
        pattern_classes=list(PATTERN_KINDS),
    )


def _parent(path: Path, backend="mlx") -> RunMetadata:
    metadata = read_run_metadata(path / "run.json")
    if (
        metadata.effective_config.get("backend") != backend
        or metadata.effective_config.get("job") != "train"
    ):
        raise ValueError(f"{path} does not contain a {backend} training run")
    return metadata


def model_run(args: argparse.Namespace) -> Path:
    started = perf_counter()
    training = args.command == "train"
    specific = TRAIN_DEFAULTS if training else {"mode", "few_shot_ids"}
    raw = _read_config(
        args.config,
        set(MODEL_DEFAULTS) | set(specific) | {"model_id", "revision", "data", "protocol_ref"},
    )
    settings = _settings(raw, training=training)
    cuda = settings["backend"] == "cuda"
    resume = args.resume if training else None
    training_run = resume if training else args.training_run
    mode = settings.get("mode")
    if not training and bool(training_run) != (mode in ("adapter_on", "adapter_off")):
        raise ValueError("--training-run is required for adapter modes")
    split = "validation" if training else args.split
    required = (
        ("train", "validation")
        if training
        else (("train", split) if mode == "few_shot" and split != "train" else (split,))
    )
    data, local = _data(args, raw, required)
    code = _code_state(require_clean=local is None or resume is not None)
    protocol = _protocol(args, raw, local=local is not None)
    refs = {name: part.reference for name, part in data.items() if part.reference is not None}
    parent = _parent(training_run, settings["backend"]) if training_run is not None else None
    artifact = None
    if parent is not None:
        if parent.protocol_ref != protocol:
            raise ValueError("The training run used a different evaluation protocol")
        load_checkpoint = qwen_cuda_training.checkpoint if cuda else checkpoint
        artifact = load_checkpoint(training_run, "last" if training else "best")
        previous_config = parent.effective_config["config"]
        identity = (*(CUDA_DEFAULTS if cuda else MODEL_DEFAULTS), "model_id", "revision")
        if any(previous_config[key] != settings[key] for key in identity):
            raise ValueError("Model, prompt controls or decoding settings differ from training")
        if (
            parent.effective_config.get("prompt_version") != PROMPT_VERSION
            or parent.effective_config.get("prompt") != BASE_PROMPT
        ):
            raise ValueError("The training run used a different prompt")
        if training:
            if (
                previous_config != settings
                or parent.data_refs != refs
                or parent.effective_config.get("local_data") != local
                or parent.code_commit != code[0]
            ):
                raise ValueError("Resume requires unchanged settings, data and code")
        elif split == "test":
            previous = [
                _recorded_split(parent, used, checkout=args.checkout, offline=args.offline)
                for used in ("train", "validation")
            ]
            check_sample_splits(*previous, data[split])
        elif data[split].reference != parent.data_refs.get(split) or (
            not refs and parent.effective_config.get("local_data") != local
        ):
            raise ValueError(
                "Use the training run's frozen train or validation data for this split"
            )
    if mode == "few_shot":
        few_shot_samples(data["train"].samples, settings["few_shot_ids"])
        example_ids = set(settings["few_shot_ids"])
        if split == "train" and any(
            sample.chart_id in example_ids for sample in data[split].samples
        ):
            raise ValueError("Few-shot demonstrations cannot be used as inference targets")
        data["train"] = replace(
            data["train"],
            samples=tuple(
                sample for sample in data["train"].samples if sample.chart_id in example_ids
            ),
        )
    sample_ids = {name: [sample.chart_id for sample in part.samples] for name, part in data.items()}
    if not sample_ids[split] or (training and not sample_ids["train"]):
        raise ValueError("The selected split has no approved samples")
    if parent is not None and (training or split != "test"):
        previous_ids = parent.effective_config["samples"]
        compared_splits = required if training else (split,)
        if any(sorted(previous_ids[name]) != sorted(sample_ids[name]) for name in compared_splits):
            raise ValueError("The approved sample IDs differ from the training run")
    comparison = None
    if args.comparison_run is not None:
        comparison = read_run_metadata(args.comparison_run / "run.json")
        _require_predictions(args.comparison_run, comparison)
        if (
            comparison.effective_config.get("job") not in {"infer", "epoch_validation"}
            or comparison.split != split
            or comparison.protocol_ref != protocol
            or comparison.data_refs.get(split) != refs.get(split)
            or comparison.effective_config.get("local_data") != local
            or sorted(comparison.effective_config.get("samples", {}).get(split, ()))
            != sorted(sample_ids[split])
        ):
            raise ValueError(
                "Comparison requires the same split, protocol, frozen dataset and review, "
                "and expected sample IDs"
            )
        read_predictions(
            args.comparison_run / "predictions.jsonl", expected_samples=data[split].samples
        )
    samples = prepare_samples(*data.values())
    demonstrations = (
        few_shot_samples(samples["train"], settings["few_shot_ids"]) if mode == "few_shot" else ()
    )
    if training:
        budget = qwen_cuda_training.training_budget if cuda else training_budget
        _, _, updates = budget(len(samples["train"]), settings)
        if settings["warmup_steps"] >= updates:
            raise ValueError("warmup_steps must be less than the planned optimizer updates")

    run = _new_run(args.artifacts)
    config = dict(
        job=args.command,
        backend=settings["backend"],
        config=settings,
        config_sha256=_digest(args.config),
        prompt=BASE_PROMPT,
        prompt_version=PROMPT_VERSION,
        decoding={"temperature": 0.0, "max_new_tokens": settings["max_new_tokens"]},
        thinking=False,
        local_data=local,
        offline=args.offline,
        git_dirty=code[1],
        samples=sample_ids,
        parent_run=parent.run_id if parent else None,
        member=args.member or _git(args.checkout, "config", "--get", "user.name"),
        python=platform.python_version(),
    )
    if comparison is not None:
        config["comparison_run"] = comparison.run_id
    if artifact is not None:
        config["checkpoint"] = {"path": str(artifact[0].resolve()), **artifact[1]}
    if parent is not None and not training:
        refs = {**parent.data_refs, **refs}
    if training:
        config["training_method"] = (
            "qlora" if cuda and settings["quantization"] == "nf4" else "lora"
        )
        config["effective_batch_size"] = settings["batch_size"] * settings["gradient_accumulation"]
    metadata = RunMetadata(
        run.name,
        settings["model_id"],
        settings["revision"],
        code[0],
        config,
        split,
        protocol,
        refs,
    )
    write_run_metadata(run / "run.json", metadata)
    rasters = set()
    peak_memory = None
    try:
        loader = qwen_cuda.load_model if cuda else load_model
        model, processor, precision = loader(settings, offline=args.offline)
        model_info = _model_contract(settings, model, processor, precision)
        config["model"] = model_info
        if artifact is not None and artifact[1]["contract"]["model"] != model_info:
            raise ValueError("The checkpoint's model, processor or class contract is incompatible")
        contract = None
        if training or mode == "adapter_on" or (cuda and mode == "adapter_off"):
            lora = {key: (settings if training else previous_config)[key] for key in LORA_KEYS}
            if artifact is not None and artifact[1]["contract"]["lora"] != lora:
                raise ValueError("The checkpoint LoRA configuration is incompatible")
            if cuda:
                model, tensors = qwen_cuda.attach_adapter(
                    model,
                    {**settings, **lora},
                    artifact[0] if artifact is not None else None,
                    training=training,
                )
            else:
                weights = artifact[0] / "adapters.safetensors" if artifact is not None else None
                tensors = attach_adapter(model, lora, weights)
            contract = dict(model=model_info, lora=lora)
            if cuda:
                if artifact is not None:
                    config["loaded_adapter_tensors"] = tensors
                    stored = artifact[1]["serialized_tensors"]
                    if {key: value["shape"] for key, value in tensors.items()} != {
                        key: value["shape"] for key, value in stored.items()
                    }:
                        raise ValueError(
                            "The loaded PEFT adapter does not match the checkpoint tensor shapes"
                        )
                    if not training:
                        contract = artifact[1]["contract"]
            else:
                contract["tensors"] = tensors
                if artifact is not None and artifact[1]["contract"] != contract:
                    raise ValueError("The checkpoint's resolved LoRA contract is incompatible")
        config["adapter"] = contract
        config["hardware"] = {"platform": platform.platform(), "machine": platform.machine()}
        packages = ("transformers", "huggingface-hub", "Pillow", "scipy")
        if cuda:
            import torch

            device = torch.cuda.current_device()
            config["hardware"].update(
                device=torch.cuda.get_device_name(device),
                compute_capability=list(torch.cuda.get_device_capability(device)),
                cuda_runtime=torch.version.cuda,
            )
            peak_memory = torch.cuda.max_memory_allocated
            config["adapter_compute"] = {"autocast": "bfloat16", "base_dtypes": precision}
            if settings["quantization"] == "nf4":
                config["quantization"] = {
                    "type": "nf4",
                    "double_quant": True,
                    "compute": "bfloat16",
                }
                packages += ("bitsandbytes",)
            packages += ("torch", "torchvision", "peft", "trl", "accelerate")
        else:
            import mlx.core as mx

            config["hardware"]["device"] = mx.device_info()
            peak_memory = mx.get_peak_memory
            packages += ("mlx", "mlx-vlm")
            if contract is not None:
                config["adapter_compute"] = {
                    "matmul": "native MLX promotion of activation and adapter tensor dtypes",
                    "update": "input activation dtype",
                }
        config["software"] = {package: version(package) for package in packages}

        if training:
            train_backend = qwen_cuda_training.train if cuda else train
            train_backend(
                model,
                processor,
                samples["train"],
                samples[split],
                settings,
                run,
                metadata,
                contract,
                rasters,
                artifact,
            )
        else:
            predict_backend = qwen_cuda.predict if cuda else predict
            predictions = predict_backend(
                model,
                processor,
                samples[split],
                demonstrations,
                max_new_tokens=settings["max_new_tokens"],
                rasters=rasters,
                **({"adapter_off": mode == "adapter_off"} if cuda else {}),
            )
            write_predictions(
                run / "predictions.jsonl", predictions, expected_samples=samples[split]
            )
            config["predictions_sha256"] = _digest(run / "predictions.jsonl")
        if (refs or resume is not None) and _code_state(require_clean=True) != code:
            raise ValueError("The committed code revision changed during the run")
    except (Exception, KeyboardInterrupt) as error:
        config["failure"] = str(error) or type(error).__name__
        raise
    finally:
        config["wall_seconds"] = perf_counter() - started
        config["peak_memory_bytes"] = peak_memory() if peak_memory is not None else None
        config["rasters"] = _raster_details(rasters)
        write_run_metadata(run / "run.json", metadata)
    return run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_command = commands.add_parser("train")
    infer = commands.add_parser("infer")
    evaluation = commands.add_parser("evaluate")
    train_command.add_argument("--resume", type=Path)
    infer.add_argument("--training-run", type=Path)
    infer.add_argument("--split", choices=("train", "validation", "test"), required=True)
    evaluation.add_argument("--inference-run", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--artifacts", type=Path, default=Path("outputs/runs"))
        command.add_argument("--checkout", type=Path, default=Path.cwd())
        command.add_argument("--offline", action="store_true")
        command.add_argument("--protocol-ref", required=command is evaluation)
        command.add_argument("--member")
    for command in (train_command, infer):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--repo")
        command.add_argument("--local-dataset", type=Path)
        command.add_argument("--reviews", type=Path)
        command.add_argument("--comparison-run", type=Path)
    args = parser.parse_args(argv)
    try:
        run = evaluation_run(args) if args.command == "evaluate" else model_run(args)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        ImportError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"{args.command}: {error}\n")
    print(run)


if __name__ == "__main__":
    main()
