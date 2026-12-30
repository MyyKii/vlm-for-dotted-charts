"""Generate charts and metadata in a new local directory."""

import argparse
import subprocess
import sys
from pathlib import Path

from dotted_charts.data.generate import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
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
    except (OSError, ValueError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
