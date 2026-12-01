#!/usr/bin/env python3
"""Check independence of the formal CLUTRR test and an external dev split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trua.datasets.clutrr.protocol import audit_clutrr_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", required=True)
    parser.add_argument("--development", required=True)
    parser.add_argument(
        "--expected-formal-train-rows",
        type=int,
        default=10094,
        help="Expected formal training rows (10094 for lengths 2--3).",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = audit_clutrr_splits(
        args.formal,
        args.development,
        expected_formal_train_rows=args.expected_formal_train_rows,
    )
    Path(args.output).write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
