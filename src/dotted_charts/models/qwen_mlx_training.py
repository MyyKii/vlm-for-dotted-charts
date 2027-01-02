"""Train Qwen adapters with native MLX-VLM SFT and project checkpoint selection."""

import json
import math
import os
import shutil
from dataclasses import replace
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from dotted_charts.evaluation import PRIMARY_IOU, evaluate, write_evaluation
from dotted_charts.models.predictions import write_predictions, write_run_metadata
from dotted_charts.models.qwen_mlx import predict, training_example
from dotted_charts.models.run_data import _digest


def training_budget(samples: int, config: dict) -> tuple[int, int, int]:
    batches = math.ceil(samples / config["batch_size"])
    accumulation = config["gradient_accumulation"]
    updates_per_epoch = math.ceil(batches / accumulation)
    updates = min(config["step_limit"] or math.inf, updates_per_epoch * config["epochs"])
    epochs, remaining = divmod(updates, updates_per_epoch)
    return batches, epochs * batches + remaining * accumulation, updates


def checkpoint(run: Path, name: str) -> tuple[Path, dict]:
    pointers = json.loads((run / "checkpoints.json").read_text(encoding="utf-8"))
    step = pointers[name]
    if type(step) is not int or step < 1:
        raise ValueError(f"{run}: invalid {name} checkpoint pointer")
    path = run / f"{name}-{step}"
    info = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    files = ("adapters.safetensors", "adapter_config.json")
    if name == "last":
        files += ("trainer_state.safetensors",)
    if (
        info["iteration"] != step
        or set(info["sha256"]) != set(files)
        or any(_digest(path / file) != info["sha256"][file] for file in files)
    ):
        raise ValueError(f"{path}: checkpoint files do not match the recorded contract")
    return path, info


def _publish_checkpoints(run: Path, updates: dict[str, int]) -> None:
    manifest = run / "checkpoints.json"
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    staged = run / ".checkpoints.tmp"
    staged.write_text(json.dumps(previous | updates) + "\n", encoding="utf-8")
    staged.replace(manifest)
    for name in updates.keys() & previous.keys():
        shutil.rmtree(run / f"{name}-{previous[name]}")


def _save_checkpoint(trainer, run: Path, name: str, info: dict) -> None:
    from mlx_vlm.train import save_trainer_state

    step = info["iteration"]
    with TemporaryDirectory(dir=run) as staging:
        path = Path(staging) / "checkpoint"
        path.mkdir()
        adapter = path / "adapters.safetensors"
        trainer.save_adapter(adapter)
        if name == "last":
            original = trainer.args.adapter_file
            try:
                trainer.args.adapter_file = str(adapter)
                save_trainer_state(trainer, step, info["optimizer_step"])
            finally:
                trainer.args.adapter_file = original
        hashes = {file.name: _digest(file) for file in path.iterdir()}
        (path / "checkpoint.json").write_text(
            json.dumps({**info, "sha256": hashes}, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(path, run / f"{name}-{step}")


def _token_weighted_batches(batches, accumulation):
    for window in batched(batches, accumulation):
        counts = [
            int((batch["attention_mask"][:, 1:] & batch["completion_mask"][:, 1:]).sum().item())
            for batch in window
        ]
        if not all(counts):
            raise ValueError("Every training microbatch must contain shifted assistant tokens")
        total = sum(counts)
        # Native MLX averages over the microsteps actually taken, including a partial flush.
        for batch, count in zip(window, counts, strict=True):
            yield {**batch, "gradient_scale": len(window) * count / total}


def _weight_training_objective(task):
    from mlx import nn

    def factory(model, _compile):
        def scaled_loss(model, batch, scale):
            loss, metrics = task.loss(model, batch)
            return loss * scale, (loss, metrics)

        differentiate = nn.value_and_grad(model, scaled_loss)

        def value_and_grad(model, batch, scale):
            (_, report), gradients = differentiate(model, batch, scale)
            return report, gradients

        return value_and_grad

    task.value_and_grad_factory = factory
    # Validation batches use the native objective with no scaling argument.
    task.loss_args = lambda batch: (
        (batch.pop("gradient_scale"),) if "gradient_scale" in batch else ()
    )


def _write_epoch_report(run, metadata, iteration, validation, predictions, result):
    report = run / f"validation-{iteration}"
    report.mkdir()
    predictions_path = report / "predictions.jsonl"
    write_predictions(predictions_path, predictions, expected_samples=validation)
    validation_run = replace(
        metadata,
        run_id=f"{metadata.run_id}-validation-{iteration}",
        effective_config={
            **metadata.effective_config,
            "job": "epoch_validation",
            "parent_run": metadata.run_id,
            "iteration": iteration,
            "predictions_sha256": _digest(predictions_path),
        },
    )
    write_evaluation(report, validation_run, result)
    write_run_metadata(report / "run.json", validation_run)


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
    from mlx import optimizers
    from mlx_vlm.train import STATE_FILE, restore_trainer_state
    from mlx_vlm.trainer import SFTTrainConfig, Trainer
    from mlx_vlm.trainer.common.callbacks import TrainingCallback
    from mlx_vlm.trainer.vlm.cross_entropy.runtime import collate_vlm_batch, make_task

    batches_per_epoch, total, updates = training_budget(len(train_samples), config)
    warmup = config["warmup_steps"]
    if warmup >= updates:
        raise ValueError("warmup_steps must be less than the planned optimizer updates")
    lr = config["learning_rate"]
    schedule = (
        optimizers.cosine_decay(lr, updates - warmup)
        if config["scheduler"] == "cosine"
        else optimizers.linear_schedule(lr, lr, 1)
    )
    if warmup:
        schedule = optimizers.join_schedules(
            [optimizers.linear_schedule(0, lr, warmup), schedule], [warmup]
        )
    optimizer = optimizers.AdamW(learning_rate=schedule, weight_decay=config["weight_decay"])
    start = previous_updates = stale = 0
    best_score = None
    batch_index = 0
    report_batch_sizes = []

    def batches(dataset, *, train=False, seed=None, batch_size, **options):
        nonlocal batch_index

        def epoch(order):
            for offset in range(0, len(order), batch_size):
                rows = []
                for index in order[offset : offset + batch_size]:
                    row, transform = training_example(
                        model, processor, dataset[index], config["max_seq_length"]
                    )
                    rasters.add(transform)
                    rows.append(row)
                yield collate_vlm_batch(rows, **options)

        if not train:
            yield from epoch(range(len(dataset)))
            return
        rng = np.random.default_rng(seed)
        while True:
            for batch in _token_weighted_batches(
                epoch(rng.permutation(len(dataset))), config["gradient_accumulation"]
            ):
                batch_index += 1
                if batch_index > start:
                    report_batch_sizes.append(batch["input_ids"].shape[0])
                yield batch

    class EarlyStop(Exception):
        pass

    class EpochReport(TrainingCallback):
        def on_train_loss_report(self, info):
            nonlocal best_score, stale
            iteration = info["iteration"] + start
            optimizer_step = info["optimizer_step"] + previous_updates
            if not math.isfinite(info["train_loss"]):
                raise ValueError("Native MLX training reported a non-finite loss")
            loss = trainer.evaluate()
            predictions = predict(
                model,
                processor,
                validation,
                (),
                max_new_tokens=config["max_new_tokens"],
                rasters=rasters,
            )
            model.train()
            result = evaluate(validation, predictions, split="validation")
            score = result.instance_level[PRIMARY_IOU].macro.f1
            improved = score is not None and (best_score is None or score > best_score)
            if improved:
                best_score = score
            stale = (stale + 1) if best_score is not None and not improved else 0
            _write_epoch_report(run, metadata, iteration, validation, predictions, result)
            info.update(
                loss,
                validation_macro_f1=score,
                iteration=iteration,
                optimizer_step=optimizer_step,
                epoch=math.ceil(iteration / batches_per_epoch),
                completed_epoch=iteration % batches_per_epoch == 0,
                optimizer_batch_sizes=[
                    sum(group)
                    for group in batched(report_batch_sizes, config["gradient_accumulation"])
                ],
            )
            report_batch_sizes.clear()
            state = dict(
                contract=contract,
                iteration=iteration,
                optimizer_step=optimizer_step,
            )
            pointers = {"last": iteration}
            if improved:
                _save_checkpoint(trainer, run, "best", state)
                pointers["best"] = iteration
            _save_checkpoint(trainer, run, "last", dict(state, best_score=best_score, stale=stale))
            _publish_checkpoints(run, pointers)
            with (run / "training_metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(info, allow_nan=False) + "\n")
            if config["patience"] is not None and stale >= config["patience"]:
                raise EarlyStop

    with TemporaryDirectory(dir=run) as scratch:
        args = SFTTrainConfig(
            batch_size=config["batch_size"],
            iters=total,
            train_on_completions=True,
            gradient_accumulation_steps=config["gradient_accumulation"],
            grad_checkpoint=config["gradient_checkpointing"],
            grad_clip=config["grad_clip"],
            max_seq_length=config["max_seq_length"],
            val_batches=-1,
            steps_per_report=batches_per_epoch,
            steps_per_eval=None,
            steps_per_save=total + 1,
            pad_token_id=processor.tokenizer.pad_token_id,
            adapter_file=str(Path(scratch) / "adapters.safetensors"),
        )
        task = make_task(model, args, iterate_batches=batches)
        _weight_training_objective(task)
        task.flush_gradients = lambda _: batch_index % batches_per_epoch == 0
        trainer = Trainer(
            model,
            args,
            task=task,
            prepared=True,
            optimizer=optimizer,
            seed=config["seed"],
            train_dataset=train_samples,
            eval_dataset=validation,
            training_callback=EpochReport(),
        )
        if resume is not None:
            resume_dir, last = resume
            progress = SimpleNamespace()
            start, _ = restore_trainer_state(trainer, resume_dir / STATE_FILE, progress)
            previous_updates = progress.updates_done
            if start % batches_per_epoch or (start, previous_updates) != (
                last["iteration"],
                last["optimizer_step"],
            ):
                raise ValueError("Native trainer state does not match checkpoint progress")
            best_score, stale = last["best_score"], last["stale"]
            if config["patience"] is not None and stale >= config["patience"]:
                raise ValueError("The training run already reached early stopping")
            if best_score is not None:
                source, best = checkpoint(resume_dir.parent, "best")
                if best["contract"] != contract or best["iteration"] > start:
                    raise ValueError("Best checkpoint does not match the resumed training state")
                shutil.copytree(source, run / source.name)
                _publish_checkpoints(run, {"best": best["iteration"]})
        try:
            trainer.train()
        except EarlyStop:
            pass
        if best_score is None:
            raise ValueError(
                "Validation has no defined Instance Macro-F1@0.50 for a Best checkpoint"
            )
