"""CUDA SFT, generative epoch validation and native PEFT checkpoints."""

import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from dotted_charts.evaluation import PRIMARY_IOU, evaluate
from dotted_charts.models.qwen_cuda import (
    UnsupportedChartAspectRatio,
    adapter_tensors,
    predict,
    resized_shape,
    training_collator,
)
from dotted_charts.models.run_data import _digest, _raster_details, write_epoch_report

ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_FILES = {"adapter_config.json", ADAPTER_WEIGHTS}
TRAINER_FILES = {"trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"}


def training_budget(samples, config):
    batches = math.ceil(samples / config["batch_size"])
    per_epoch = math.ceil(batches / config["gradient_accumulation"])
    updates = per_epoch * config["epochs"]
    if config["step_limit"] is not None:
        updates = min(updates, config["step_limit"])
    return batches, per_epoch, updates


def checkpoint(run, name):
    pointers = json.loads((run / "checkpoints.json").read_text())
    step = pointers[name]
    if type(step) is not int or step < 1:
        raise ValueError(f"{run}: invalid {name} checkpoint pointer")
    directory = run / (f"checkpoint-{step}" if name == "last" else f"best-{step}")
    info = json.loads((directory / "checkpoint.json").read_text())
    required = ADAPTER_FILES | (TRAINER_FILES if name == "last" else set())
    if (
        info["optimizer_step"] != step
        or set(info["sha256"]) != required
        or any(_digest(directory / file) != info["sha256"][file] for file in required)
    ):
        raise ValueError(f"{directory}: CUDA checkpoint does not match the recorded contract")
    if info["serialized_tensors"] != info["contract"]["tensors"]:
        raise ValueError(f"{directory}: saved adapter contract differs from the training contract")
    _check_serialized_tensors(directory, info["serialized_tensors"])
    return directory, info


def _check_serialized_tensors(directory, expected):
    from safetensors import safe_open

    with safe_open(directory / ADAPTER_WEIGHTS, framework="pt", device="cpu") as state:
        if set(state.keys()) != expected.keys():
            raise ValueError(
                f"{directory}: serialized adapter tensor names differ from the contract"
            )
        actual = {}
        for name in state.keys():
            tensor = state.get_tensor(name)
            actual[name] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            if actual[name] != expected[name]:
                raise ValueError(
                    f"{directory}: serialized adapter tensor {name} has {actual[name]}, "
                    f"expected {expected[name]}"
                )
    return actual


def _write_checkpoint_info(directory, info, files):
    hashes = {file: _digest(directory / file) for file in sorted(files)}
    (directory / "checkpoint.json").write_text(
        json.dumps({**info, "sha256": hashes}, allow_nan=False)
    )


def _publish(run, pointers):
    staged = run / ".checkpoints.tmp"
    staged.write_text(json.dumps(pointers))
    staged.replace(run / "checkpoints.json")


def _better(score, best):
    return score is not None and (best is None or score > best)


def train(
    model,
    processor,
    train_samples,
    validation,
    config,
    run,
    metadata,
    contract,
    rasters,
    resume=None,
):
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    from datasets import Dataset

    _, per_epoch, updates = training_budget(len(train_samples), config)
    best_score = best_step = None
    stale = 0
    pointers = {}
    if resume is not None:
        source, last = resume
        best_score, stale = last["best_score"], last["stale"]
        native_state = json.loads((source / "trainer_state.json").read_text())
        if (
            native_state["global_step"] != last["optimizer_step"]
            or native_state["max_steps"] != updates
        ):
            raise ValueError("Native trainer state does not match the CUDA checkpoint progress")
        if last["optimizer_step"] >= updates or (
            config["patience"] is not None and stale >= config["patience"]
        ):
            raise ValueError("The training run already reached its stopping criterion")
        if best_score is not None:
            best, info = checkpoint(source.parent, "best")
            best_step = info["optimizer_step"]
            if (
                info["contract"] != last["contract"]
                or best_step > last["optimizer_step"]
                or info["score"] != best_score
            ):
                raise ValueError("Best checkpoint does not match the CUDA resume state")
            shutil.copytree(best, run / best.name)
            pointers["best"] = best_step

    batch_sizes = []
    pending = None
    loss_unavailable = None
    for sample in validation:
        try:
            resized_shape((sample.width, sample.height), processor.image_processor, sample.chart_id)
        except UnsupportedChartAspectRatio as error:
            loss_unavailable = str(error)
            break

    class EpochTrainer(SFTTrainer):
        def get_batch_samples(self, epoch_iterator, num_batches, device):
            batches, tokens = super().get_batch_samples(epoch_iterator, num_batches, device)
            if tokens is None or int(tokens) <= 0:
                raise ValueError("TRL did not count the effective batch's shifted assistant tokens")
            batch_sizes.append(sum(batch["labels"].shape[0] for batch in batches))
            return batches, tokens

        def evaluate(self, *args, **kwargs):
            nonlocal pending
            metrics = super().evaluate(*args, **kwargs) if loss_unavailable is None else {}
            validation_loss = metrics.get("eval_loss")
            if validation_loss is not None and not math.isfinite(validation_loss):
                raise ValueError("Non-finite CUDA validation loss")
            step = self.state.global_step
            epoch_rasters = set()
            predictions = predict(
                model,
                processor,
                validation,
                (),
                max_new_tokens=config["max_new_tokens"],
                rasters=epoch_rasters,
            )
            rasters.update(epoch_rasters)
            result = evaluate(validation, predictions, split="validation")
            score = result.instance_level[PRIMARY_IOU].macro.f1
            write_epoch_report(
                run,
                metadata,
                step,
                validation,
                predictions,
                result,
                optimizer_step=step,
                rasters=_raster_details(epoch_rasters),
            )
            pending = dict(
                optimizer_step=step,
                epoch=self.state.epoch,
                completed_epoch=step % per_epoch == 0,
                optimizer_batch_sizes=batch_sizes.copy(),
                validation_loss=validation_loss,
                validation_macro_f1=score,
            )
            if loss_unavailable is not None:
                pending["validation_loss_unavailable"] = loss_unavailable
            batch_sizes.clear()
            return metrics

    class PublishEpoch(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if adapter_tensors(model, trainable_only=True) != contract["tensors"]:
                raise ValueError(
                    "Native Trainer resume changed the effective adapter tensor contract"
                )

        def on_log(self, args, state, control, logs=None, **kwargs):
            if "loss" in logs:
                if not math.isfinite(logs["loss"]):
                    raise ValueError("Non-finite CUDA training loss")
                with (run / "training_metrics.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps({"optimizer_step": state.global_step, **logs}, allow_nan=False)
                        + "\n"
                    )

        def on_save(self, args, state, control, **kwargs):
            nonlocal best_score, best_step, stale
            step = state.global_step
            if pending is None or pending["optimizer_step"] != step:
                raise RuntimeError("CUDA checkpoint has no matching complete epoch evaluation")
            score = pending["validation_macro_f1"]
            last_directory = run / f"checkpoint-{step}"
            info = dict(
                contract=contract,
                optimizer_step=step,
                serialized_tensors=_check_serialized_tensors(last_directory, contract["tensors"]),
            )
            if _better(score, best_score):
                best_score, best_step, stale = score, step, 0
                with TemporaryDirectory(dir=run) as staging:
                    best = Path(staging) / "adapter"
                    best.mkdir()
                    for file in ADAPTER_FILES:
                        shutil.copyfile(last_directory / file, best / file)
                    _write_checkpoint_info(
                        best,
                        {**info, "score": score},
                        ADAPTER_FILES,
                    )
                    best.replace(run / f"best-{step}")
            elif best_score is not None:
                stale += 1

            _write_checkpoint_info(
                last_directory,
                {**info, "best_score": best_score, "stale": stale},
                ADAPTER_FILES | TRAINER_FILES,
            )
            with (run / "training_metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(pending, allow_nan=False) + "\n")
            previous = pointers.copy()
            pointers["last"] = step
            if best_step is not None:
                pointers["best"] = best_step
            _publish(run, pointers)
            for name, old_step in previous.items():
                if old_step != pointers[name]:
                    prefix = "checkpoint" if name == "last" else name
                    shutil.rmtree(run / f"{prefix}-{old_step}")
            if config["patience"] is not None and stale >= config["patience"]:
                control.should_training_stop = True
            return control

    cpu = model.device.type == "cpu"
    args = SFTConfig(
        output_dir=str(run),
        use_cpu=cpu,
        seed=config["seed"],
        data_seed=config["seed"],
        bf16=not cpu,
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation"],
        activation_checkpointing=config["gradient_checkpointing"],
        activation_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        lr_scheduler_type=(
            "constant_with_warmup"
            if config["scheduler"] == "constant" and config["warmup_steps"]
            else config["scheduler"]
        ),
        learning_rate=config["learning_rate"],
        warmup_steps=config["warmup_steps"],
        weight_decay=config["weight_decay"],
        max_grad_norm=config["grad_clip"] or 0.0,
        num_train_epochs=config["epochs"],
        max_steps=updates,
        max_length=None,
        remove_unused_columns=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=1,
        logging_nan_inf_filter=False,
        prediction_loss_only=True,
        report_to="none",
        dataloader_num_workers=0,
        dataloader_drop_last=False,
    )
    samples = {sample.chart_id: sample for sample in (*train_samples, *validation)}
    prepare_batch = training_collator(processor, config["max_seq_length"], rasters)

    def collate(examples):
        return prepare_batch([{"sample": samples[row["chart_id"]]} for row in examples])

    trainer = EpochTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(
            [
                {"chart_id": sample.chart_id, "image": str(sample.image_path)}
                for sample in train_samples
            ]
        ),
        eval_dataset=Dataset.from_list(
            [
                {"chart_id": sample.chart_id, "image": str(sample.image_path)}
                for sample in validation
            ]
        ),
        processing_class=processor,
        data_collator=collate,
        callbacks=[PublishEpoch()],
    )
    # Qwen disables loss kwargs for its own forward loss. TRL instead reduces
    # fused per-token log probabilities and accepts the native window count.
    trainer.model_accepts_loss_kwargs = True
    if trainer.args.world_size != 1 or trainer.args.n_gpu > 1:
        raise RuntimeError("Qwen training requires one device and one trainer process")
    if trainer.args.device.type != model.device.type:
        raise RuntimeError("Trainer placement differs from the Qwen model device")
    contract["tensors"] = adapter_tensors(model, trainable_only=True)
    if resume is not None and last["contract"] != contract:
        raise ValueError("The resumed Trainer differs from the checkpoint adapter contract")
    trainer.train(resume_from_checkpoint=str(resume[0]) if resume else None)
    if best_score is None:
        raise ValueError("Validation has no defined Instance Macro-F1@0.50 for a Best checkpoint")
