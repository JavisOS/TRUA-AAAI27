"""CLUTRR split fingerprints and protocol-integrity checks."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

from torch.utils.data import Subset


def _csv_row_key(row: list[str]) -> str:
    selected = [row[index] for index in (2, 3, 5, 13) if index < len(row)]
    return hashlib.sha256(
        json.dumps(selected, ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read_csv_group(paths: Iterable[Path]) -> list[str]:
    keys: list[str] = []
    for path in sorted(paths):
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            for index, row in enumerate(reader):
                if index == 0 and any(
                    value.lower() in {"id", "index", "story"}
                    for value in row[:3]
                ):
                    continue
                if len(row) > 13:
                    keys.append(_csv_row_key(row))
    return keys


def _sequence_fingerprint(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_clutrr_splits(
    formal_root: str | Path,
    development_root: str | Path,
    *,
    expected_formal_train_rows: int = 10094,
    expected_formal_test_rows: int = 1146,
    expected_development_test_rows: int = 1048,
) -> dict:
    """Audit exact duplicates, cross-split overlap, and source fingerprints."""
    formal = Path(formal_root)
    development = Path(development_root)
    groups = {
        "formal_train": _read_csv_group(formal.glob("*_train.csv")),
        "formal_test": _read_csv_group(formal.glob("*_test.csv")),
        "development_test": _read_csv_group(development.glob("*_test.csv")),
    }
    expected_rows = {
        "formal_train": expected_formal_train_rows,
        "formal_test": expected_formal_test_rows,
        "development_test": expected_development_test_rows,
    }
    overlaps = {}
    for left, right in (
        ("formal_train", "formal_test"),
        ("formal_train", "development_test"),
        ("formal_test", "development_test"),
    ):
        overlaps[f"{left}|{right}"] = len(set(groups[left]) & set(groups[right]))

    report = {
        "groups": {
            name: {
                "rows": len(keys),
                "expected_rows": expected_rows[name],
                "unique_rows": len(set(keys)),
                "duplicates": len(keys) - len(set(keys)),
                "sha256": _sequence_fingerprint(keys),
            }
            for name, keys in groups.items()
        },
        "overlaps": overlaps,
        "config_sha256": {
            "formal": _file_fingerprint(formal / "config.json"),
            "development": _file_fingerprint(development / "config.json"),
        },
    }
    report["pass"] = (
        not any(overlaps.values())
        and all(
            record["rows"] == record["expected_rows"]
            for record in report["groups"].values()
        )
    )
    return report


def _dataset_items(dataset) -> list[dict]:
    if isinstance(dataset, Subset):
        return [dataset.dataset[index] for index in dataset.indices]
    if hasattr(dataset, "data"):
        return list(dataset.data)
    return [dataset[index] for index in range(len(dataset))]


def entity_split_record(dataset) -> dict:
    """Fingerprint the ordered, parsed CLUTRR examples used by one run."""
    items = _dataset_items(dataset)
    digest = hashlib.sha256()
    hop_counts: dict[str, int] = {}
    for item in items:
        record = {
            "story": item["story"],
            "query": list(item["query"]),
            "target_id": int(item["target_id"]),
            "path_indices": list(item["path_indices"]),
            "path_rel_labels": list(item["path_rel_labels"]),
            "hops": int(item["hops"]),
        }
        digest.update(
            json.dumps(record, sort_keys=True, ensure_ascii=True).encode("utf-8")
        )
        digest.update(b"\n")
        hop = str(record["hops"])
        hop_counts[hop] = hop_counts.get(hop, 0) + 1
    return {
        "examples": len(items),
        "sha256": digest.hexdigest(),
        "hop_counts": dict(sorted(hop_counts.items(), key=lambda item: int(item[0]))),
    }
