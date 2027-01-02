"""Small native MLX contract tests using synthetic CPU arrays."""

import pytest

from dotted_charts.models.qwen_mlx import attach_adapter
from dotted_charts.models.qwen_mlx_training import (
    _token_weighted_batches,
    _weight_training_objective,
)


@pytest.fixture
def mlx_cpu():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    pytest.importorskip("mlx_vlm", exc_type=ImportError)
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield mx
    mx.set_default_device(previous)


@pytest.mark.parametrize("accumulation", [3, 5], ids=["full-window", "partial-flush"])
def test_one_native_update_matches_joint_token_normalized_batch(mlx_cpu, accumulation):
    from mlx import nn
    from mlx.optimizers import SGD
    from mlx_vlm.trainer import SFTTrainConfig
    from mlx_vlm.trainer.common.engine import train
    from mlx_vlm.trainer.vlm.cross_entropy.runtime import collate_vlm_batch, make_task

    mx = mlx_cpu

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = mx.array([0.0, 0.1, -0.2, 0.3])

        def __call__(self, input_ids, *_):
            return mx.broadcast_to(self.logits, (*input_ids.shape, 4))

    rows = [
        {
            "input_ids": mx.array([[0, *target]]),
            "attention_mask": mx.ones((1, len(target) + 1), dtype=mx.int32),
            "completion_mask": mx.array([[0, *([1] * len(target))]]),
        }
        for target in ([1], [2, 2, 2, 2], [3, 3])
    ]

    def update(batch_size, steps, weighted):
        model = TinyModel()
        args = SFTTrainConfig(
            batch_size=batch_size,
            iters=3 if weighted else 1,
            train_on_completions=True,
            gradient_accumulation_steps=steps,
            grad_clip=0.25,
            steps_per_eval=None,
            steps_per_report=3,
            steps_per_save=10,
        )

        def batches(dataset, batch_size, *, train=False, seed=None, **options):
            microbatches = (
                collate_vlm_batch(dataset[i : i + batch_size], **options)
                for i in range(0, len(dataset), batch_size)
            )
            yield from _token_weighted_batches(microbatches, steps) if weighted else microbatches

        task = make_task(model, args, iterate_batches=batches)
        if weighted:
            _weight_training_objective(task)
        metrics = train(model, SGD(learning_rate=0.3), rows, None, args, task)
        assert metrics["optimizer_step"] == 1
        return model.logits.tolist(), metrics["train_loss"]

    reference_update, reference_loss = update(3, 1, weighted=False)
    accumulated_update, accumulated_loss = update(1, accumulation, weighted=True)
    assert accumulated_update == pytest.approx(reference_update, abs=1e-7)
    assert accumulated_loss == pytest.approx(reference_loss, abs=1e-7)


def test_native_adapter_rejects_saved_weights_with_wrong_dtype(mlx_cpu, tmp_path):
    from mlx import nn
    from mlx.utils import tree_flatten

    mx = mlx_cpu

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.q_proj = nn.Linear(4, 4)

    settings = dict(target_modules=["q_proj"], rank=2, alpha=4, dropout=0.0)
    model = TinyModel()
    specs = attach_adapter(model, settings)
    parameters = dict(tree_flatten(model.trainable_parameters()))
    assert {spec["dtype"] for spec in specs.values()} == {str(mx.float32)}
    path = tmp_path / "adapters.safetensors"
    mx.save_safetensors(str(path), parameters)
    assert attach_adapter(TinyModel(), settings, path) == specs

    name, parameter = next(iter(parameters.items()))
    parameters[name] = parameter.astype(mx.float16)
    mx.save_safetensors(str(path), parameters)
    with pytest.raises(ValueError, match="dtypes"):
        attach_adapter(TinyModel(), settings, path)
