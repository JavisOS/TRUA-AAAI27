#!/usr/bin/env python3
"""Check that the paper datasets follow TRUA's expected directory layout."""

from __future__ import annotations

import argparse
from pathlib import Path


DATASET_LINKS = {
    "clutrr": (
        "https://drive.google.com/file/d/"
        "1SEq_e1IVCDDzsBIBhoUQ5pOVH5kxRoZF/view"
    ),
    "proofwriter": (
        "https://aristo-data-public.s3.amazonaws.com/proofwriter/"
        "proofwriter-dataset-V2020.12.3.zip"
    ),
    "ruletaker": (
        "https://aristo-data-public.s3-us-west-2.amazonaws.com/ruletaker/"
        "rule-reasoning-dataset-V2020.2.5.zip"
    ),
}


def check_clutrr(data_root: Path) -> list[str]:
    errors = []
    for name in ("data_089907f8", "data_db9b8f04"):
        root = data_root / name
        if not root.is_dir():
            errors.append(f"missing directory: {root}")
            continue
        training_files = list(root.glob("*_train.csv"))
        if len(training_files) != 1:
            errors.append(
                f"expected one *_train.csv in {root}, found "
                f"{len(training_files)}"
            )
        for length in range(2, 11):
            path = root / f"1.{length}_test.csv"
            if not path.is_file():
                errors.append(f"missing file: {path}")
    return errors


def check_proofwriter(data_root: Path) -> list[str]:
    root = (
        data_root
        / "proofwriter"
        / "raw"
        / "proofwriter-dataset-V2020.12.3"
        / "OWA"
    )
    if not root.is_dir():
        return [f"missing directory: {root}"]
    required_depths = (0, 1, 2, 3, 5)
    errors = []
    for depth in required_depths:
        candidates = (
            root / f"depth-{depth}",
            root / f"depth-{depth}ext-NatLang",
        )
        if not any(path.is_dir() for path in candidates):
            errors.append(
                f"missing ProofWriter depth {depth} below {root}"
            )
    return errors


def check_ruletaker(data_root: Path) -> list[str]:
    root = (
        data_root
        / "rule-reasoning-dataset-V2020.2.5.0"
        / "original"
    )
    if not root.is_dir():
        return [f"missing directory: {root}"]
    required_depths = (1, 2, 3, 5)
    errors = []
    for depth in required_depths:
        candidates = (
            root / f"depth-{depth}",
            root / f"depth-{depth}ext",
            root / f"depth-{depth}ext-NatLang",
        )
        if not any(path.is_dir() for path in candidates):
            errors.append(f"missing RuleTaker depth {depth} below {root}")
    return errors


CHECKS = {
    "clutrr": check_clutrr,
    "proofwriter": check_proofwriter,
    "ruletaker": check_ruletaker,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(CHECKS),
        default=list(CHECKS),
        help="Datasets to check; defaults to all paper benchmarks.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    failed = False
    for dataset in args.datasets:
        errors = CHECKS[dataset](args.data_root)
        if errors:
            failed = True
            print(f"[missing] {dataset}")
            for error in errors:
                print(f"  - {error}")
            print(f"  Official source: {DATASET_LINKS[dataset]}")
        else:
            print(f"[ok] {dataset}")
    if failed:
        print(
            "Dataset check failed. See docs/DATA.md for download and "
            "extraction instructions."
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
