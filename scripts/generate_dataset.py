"""Generate a local candidate or publish an existing candidate to Hugging Face."""

import argparse
import subprocess
import sys
from pathlib import Path

from dotted_charts.data.dataset import publish_candidate
from dotted_charts.data.generate import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument("--dataset", type=Path, help="Existing candidate to publish")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--publish-repo")
    parser.add_argument("--expected-parent", help="Current Hugging Face repository commit SHA")
    args = parser.parse_args()
    try:
        if args.config is not None:
            if (
                args.output is None
                or args.publish_repo is not None
                or args.expected_parent is not None
            ):
                parser.error("--config requires --output and is local")
            checkout = Path(__file__).resolve().parents[1]
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
            ).strip()
            dirty = bool(
                subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout, text=True)
            )
            if dirty:
                print("Warning: the Git working tree has uncommitted changes.", file=sys.stderr)
            generate_dataset(args.config, args.output, git_commit=commit, git_dirty=dirty)
            print(args.output)
        else:
            if not args.publish_repo or not args.expected_parent or args.output is not None:
                parser.error("--dataset requires --publish-repo and --expected-parent")
            print(
                publish_candidate(
                    args.dataset, args.publish_repo, expected_parent=args.expected_parent
                )
            )
    except (OSError, ValueError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
