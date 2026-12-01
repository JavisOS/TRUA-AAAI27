#!/usr/bin/env python3
"""Create a CLUTRR view with training and test files from different releases."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--test-dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--name", default="clutrr_train24_public_test")
    return parser


def one_file(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {pattern!r} file in {directory}, "
            f"found {len(matches)}"
        )
    return matches[0]


def main() -> None:
    args = build_parser().parse_args()
    if not args.train_dataset.is_dir():
        raise FileNotFoundError(args.train_dataset)
    if not args.test_dataset.is_dir():
        raise FileNotFoundError(args.test_dataset)

    destination = args.output_root / args.name
    destination.mkdir(parents=True, exist_ok=True)
    train_file = one_file(args.train_dataset, "*_train.csv")
    shutil.copy2(train_file, destination / train_file.name)

    copied_tests = []
    for length in range(2, 11):
        filename = f"1.{length}_test.csv"
        source = args.test_dataset / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, destination / filename)
        copied_tests.append(filename)

    config = args.train_dataset / "config.json"
    if config.is_file():
        shutil.copy2(config, destination / config.name)

    manifest = {
        "name": args.name,
        "training_source": str(args.train_dataset.resolve()),
        "training_file": train_file.name,
        "test_source": str(args.test_dataset.resolve()),
        "test_files": copied_tests,
    }
    (destination / "view_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(destination)


if __name__ == "__main__":
    main()
