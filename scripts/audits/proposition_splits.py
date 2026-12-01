#!/usr/bin/env python3
"""Audit proposition split identities, overlap, labels, and evidence coverage."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

from trua.datasets.proofwriter import load_proofwriter
from trua.datasets.ruletaker import load_ruletaker_raw


def load_splits(proofwriter_root, ruletaker_root):
    return {
        "proofwriter": {
            "train": load_proofwriter(proofwriter_root, [0, 1, 2], "train"),
            "validation": load_proofwriter(proofwriter_root, [0, 1, 2], "dev"),
            "test:depth-3": load_proofwriter(proofwriter_root, [3], "test"),
            "test:depth-5": load_proofwriter(proofwriter_root, [5], "test"),
        },
        "ruletaker": {
            "train": load_ruletaker_raw(
                ruletaker_root, [1, 2], "train", qdeps=[1, 2]
            ),
            "validation": load_ruletaker_raw(
                ruletaker_root, [1, 2], "dev", qdeps=[1, 2]
            ),
            "test": load_ruletaker_raw(
                ruletaker_root, [1, 2, 3, 5], "test", qdeps=[1, 2, 3, 4, 5]
            ),
        },
    }


def split_statistics(samples):
    ids = [str(sample.get("id", "")) for sample in samples]
    evidence_examples = sum(
        bool(sum(sample.get("evidence_labels") or []))
        for sample in samples
    )
    return {
        "examples": len(samples),
        "unique_ids": len(set(ids)),
        "duplicate_ids": len(ids) - len(set(ids)),
        "label_counts": {
            str(label): sum(int(sample.get("label", 0)) == label for sample in samples)
            for label in sorted({int(sample.get("label", 0)) for sample in samples})
        },
        "evidence_fraction": evidence_examples / max(len(samples), 1),
        "max_sentences": max((len(sample.get("sentences") or []) for sample in samples), default=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--proofwriter-root",
        default=None,
    )
    parser.add_argument(
        "--ruletaker-root",
        default=None,
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    proofwriter_root = Path(args.proofwriter_root) if args.proofwriter_root else (
        data_root / "proofwriter" / "raw" / "proofwriter-dataset-V2020.12.3"
    )
    ruletaker_root = Path(args.ruletaker_root) if args.ruletaker_root else (
        data_root / "rule-reasoning-dataset-V2020.2.5.0" / "original"
    )
    splits = load_splits(proofwriter_root, ruletaker_root)
    report = {"datasets": {}, "sentence_limit": 32}
    failures = []
    for dataset, dataset_splits in splits.items():
        report["datasets"][dataset] = {
            "splits": {
                name: split_statistics(samples)
                for name, samples in dataset_splits.items()
            },
            "id_overlaps": {},
        }
        id_sets = {
            name: {str(sample.get("id", "")) for sample in samples}
            for name, samples in dataset_splits.items()
        }
        for left, right in combinations(dataset_splits, 2):
            overlap = len(id_sets[left] & id_sets[right])
            report["datasets"][dataset]["id_overlaps"][f"{left}|{right}"] = overlap
            if overlap:
                failures.append(f"{dataset}: {left}/{right} overlap={overlap}")
        for split_name, stats in report["datasets"][dataset]["splits"].items():
            if stats["duplicate_ids"]:
                failures.append(
                    f"{dataset}/{split_name}: duplicate_ids={stats['duplicate_ids']}"
                )
            if stats["max_sentences"] > 32:
                failures.append(
                    f"{dataset}/{split_name}: max_sentences={stats['max_sentences']}"
                )

    report["failures"] = failures
    report["pass"] = not failures
    Path(args.output).write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
