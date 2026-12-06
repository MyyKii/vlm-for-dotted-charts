"""Validate charts and run one DINOv3 or Qwen training or evaluation step."""

import argparse
import sys
from pathlib import Path

from rendering.review import review_summary
from training.runs import RunConfig, evaluate_run, predict, train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "train", "predict", "evaluate"))
    parser.add_argument("--config", required=True, type=Path, help="Experiment JSON configuration")
    parser.add_argument("--output", type=Path, help="New run directory")
    parser.add_argument("--predictions", type=Path, help="Completed predictions.json for evaluate")
    args = parser.parse_args(argv)
    if args.action != "validate" and args.output is None:
        parser.error("--output is required for this action")
    if args.action == "evaluate" and args.predictions is None:
        parser.error("--predictions is required for evaluate")
    try:
        config = RunConfig.read(args.config)
        if args.action == "validate":
            dataset = config.load()
            resolved = sum(sample.is_resolved for sample in dataset.samples)
            print(
                f"{dataset.dataset_version} — {len(dataset.samples)} charts, "
                f"{resolved} fully resolved"
            )
            for sample in dataset.samples:
                print(f"{sample.sample_id} ({sample.split}) · {review_summary(sample)}")
            return 0
        if args.action == "train":
            if train(config, args.output) is None:
                return 0
        elif args.action == "predict":
            predict(config, args.output)
        else:
            evaluate_run(config, args.predictions, args.output)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
