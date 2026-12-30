"""Append locally generated charts to the private Hugging Face dataset."""

import argparse
from pathlib import Path

from huggingface_hub.errors import HfHubHTTPError

from dotted_charts.data.dataset import dataset_repo_id, upload_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repo", help="Override the repository in configs/huggingface.json")
    args = parser.parse_args()
    try:
        print(upload_dataset(args.dataset, dataset_repo_id(args.repo)))
    except (OSError, ValueError, HfHubHTTPError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
