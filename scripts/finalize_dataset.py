"""Finalize a local release or publish reviews against a Hugging Face candidate."""

import argparse
from pathlib import Path

from dotted_charts.data.dataset import finalize_dataset, publish_reviews


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset", type=Path)
    mode.add_argument("--publish-repo")
    parser.add_argument("--reviews-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--base-revision", help="Review basis, or full HF commit SHA for publication"
    )
    parser.add_argument(
        "--expected-parent", help="Current Hugging Face commit for a follow-up release"
    )
    args = parser.parse_args()
    try:
        if args.dataset is not None:
            if args.output is None or args.expected_parent is not None:
                parser.error("--dataset requires --output and does not take --expected-parent")
            release = finalize_dataset(
                args.dataset, args.reviews_dir, args.output, base_revision=args.base_revision
            )
            print(f"{release.root} ({release.review_base_revision})")
        else:
            if not args.base_revision or args.output is not None:
                parser.error("--publish-repo requires --base-revision and produces a Hub release")
            print(
                publish_reviews(
                    args.publish_repo,
                    args.reviews_dir,
                    expected_parent=args.expected_parent or args.base_revision,
                    base_revision=args.base_revision,
                )
            )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
