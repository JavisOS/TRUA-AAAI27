#!/usr/bin/env python3
"""Aggregate the audited backbone/core matrix into paper-ready artifacts."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


SEEDS = (0, 1, 42)
DEFAULT_BACKBONES = ("bert", "roberta", "deberta-v3", "modernbert")
DEFAULT_CORES = ("encoder", "trua")
SUPPORTED_CORES = ("encoder", "dual_attention", "self_attention", "trua")
CORE_ALIASES = {"self_attention_matched": "self_attention"}
METHOD_LABELS = {
    "encoder": "Encoder",
    "dual_attention": "DAT (adapted)",
    "self_attention": "Content-only unit attention",
    "trua": "TRUA",
}
PROPOSITION_SPLIT_SIZES = {
    "proofwriter": {
        "train": 209598,
        "validation": 30352,
        "tests": {"depth-3": 20346, "depth-5": 20030},
    },
    "ruletaker": {
        "train": 63796,
        "validation": 9091,
        "tests": {"test": 44091},
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clutrr-root", required=True)
    parser.add_argument(
        "--proposition-root",
        action="append",
        required=True,
        help="Repeat for separately scheduled proposition waves.",
    )
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-markdown", required=True)
    parser.add_argument("--output-tex", required=True)
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=list(DEFAULT_BACKBONES),
    )
    parser.add_argument(
        "--cores",
        nargs="+",
        choices=SUPPORTED_CORES,
        default=list(DEFAULT_CORES),
    )
    return parser


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read result: {path}") from error


def summary(values: list[float]) -> dict:
    if len(values) != len(SEEDS):
        raise ValueError(f"Expected {len(SEEDS)} values, found {len(values)}")
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "values": values,
    }


def optional_summary(values: list[float | None]) -> dict | None:
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError(f"Partially missing metric: {values}")
    return summary([float(value) for value in values if value is not None])


def pooled_hop_accuracy(run: dict, first_hop: int, last_hop: int) -> float:
    selected = [
        run["test"]["per_hop"][str(hop)]
        for hop in range(first_hop, last_hop + 1)
    ]
    correct = sum(int(item["correct"]) for item in selected)
    total = sum(int(item["total"]) for item in selected)
    if not total:
        raise ValueError(f"No CLUTRR examples for H{first_hop}--{last_hop}")
    return correct / total


def collect_clutrr(
    root: Path,
    backbones: list[str],
    cores: list[str],
) -> dict:
    expected_test_hops = {
        "2": 38,
        "3": 105,
        "4": 190,
        "5": 174,
        "6": 107,
        "7": 144,
        "8": 150,
        "9": 119,
        "10": 119,
    }
    fingerprint_sets = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }
    runs = {}
    for path in root.glob("*/*/seed_*/metrics.json"):
        relative = path.relative_to(root)
        backbone, raw_core, seed_dir, _ = relative.parts
        core = CORE_ALIASES.get(raw_core, raw_core)
        seed = int(seed_dir.removeprefix("seed_"))
        key = (backbone, core, seed)
        if key in runs:
            raise ValueError(f"Duplicate CLUTRR result: {key}")
        runs[key] = load_json(path)

    aggregated = {}
    for backbone in backbones:
        aggregated[backbone] = {}
        for core in cores:
            selected = []
            for seed in SEEDS:
                key = (backbone, core, seed)
                if key not in runs:
                    raise ValueError(f"Missing CLUTRR result: {key}")
                selected.append(runs[key])
            for run in selected:
                if run.get("checkpoint_selection") != "validation":
                    raise ValueError(
                        f"CLUTRR run did not use validation selection: {backbone}/{core}"
                    )
                validation_source = run.get("validation_source") or {}
                if (
                    run.get("train_size") != 10094
                    or run.get("validation_size") != 1045
                    or run.get("test_size") != 1146
                    or not 1 <= run.get("selected_epoch", 0) <= 10
                    or validation_source.get("dataset") != "data_db9b8f04"
                    or run.get("validation_selection_metric") != "unseen_4_10"
                ):
                    raise ValueError(
                        f"CLUTRR run violates the independent-validation protocol: {backbone}/{core}"
                    )
                records = run.get("split_records") or {}
                expected_records = {
                    "train": 10094,
                    "validation": 1045,
                    "test": 1146,
                }
                if any(
                    records.get(name, {}).get("examples") != count
                    or not records.get(name, {}).get("sha256")
                    for name, count in expected_records.items()
                ):
                    raise ValueError(
                        f"Missing or invalid CLUTRR split records: {backbone}/{core}"
                    )
                for name in fingerprint_sets:
                    fingerprint_sets[name].add(records[name]["sha256"])
                observed_hops = {
                    hop: int(item["total"])
                    for hop, item in run["test"].get("per_hop", {}).items()
                }
                if observed_hops != expected_test_hops:
                    raise ValueError(
                        f"Unexpected CLUTRR per-hop totals: {backbone}/{core}"
                    )
            test_sizes = {run["test_size"] for run in selected}
            if len(test_sizes) != 1:
                raise ValueError(
                    f"CLUTRR test-size mismatch for {backbone}/{core}: {test_sizes}"
                )
            per_hop = {}
            for hop in map(str, range(2, 11)):
                per_hop[hop] = summary(
                    [float(run["test"]["per_hop"][hop]["accuracy"]) for run in selected]
                )
            aggregated[backbone][core] = {
                "seeds": list(SEEDS),
                "code_revisions": sorted({run["code_revision"] for run in selected}),
                "test_size": test_sizes.pop(),
                "overall": summary([float(run["test"]["overall"]) for run in selected]),
                "held_out_4_10": summary(
                    [pooled_hop_accuracy(run, 4, 10) for run in selected]
                ),
                "transition_at_1": None
                if core == "encoder"
                else optional_summary(
                    [
                        run["test"].get("transition_at_1")
                        if run["test"].get("transition_total", 0) > 0
                        else None
                        for run in selected
                    ]
                ),
                "per_hop": per_hop,
            }
    inconsistent = {
        name: sorted(values)
        for name, values in fingerprint_sets.items()
        if len(values) != 1
    }
    if inconsistent:
        raise ValueError(f"CLUTRR split-fingerprint mismatch: {inconsistent}")
    aggregated["_data_audit"] = {
        name: next(iter(values))
        for name, values in fingerprint_sets.items()
    }
    return aggregated


def collect_proposition(
    roots: list[Path],
    backbones: list[str],
    cores: list[str],
) -> dict:
    runs = {}
    for root in roots:
        for path in root.glob("*/*/*/seed_*/metrics.json"):
            relative = path.relative_to(root)
            dataset, backbone, core, seed_dir, _ = relative.parts
            seed = int(seed_dir.removeprefix("seed_"))
            key = (dataset, backbone, core, seed)
            result = load_json(path)
            if key in runs and runs[key] != result:
                raise ValueError(f"Conflicting proposition result: {key}")
            runs[key] = result

    aggregated = {}
    fingerprint_sets = {}
    split_names = {
        "proofwriter": ("depth-3", "depth-5"),
        "ruletaker": ("test",),
    }
    primary_splits = {"proofwriter": "depth-5", "ruletaker": "test"}
    for dataset, dataset_splits in split_names.items():
        aggregated[dataset] = {}
        for backbone in backbones:
            aggregated[dataset][backbone] = {}
            for core in cores:
                selected = []
                for seed in SEEDS:
                    key = (dataset, backbone, core, seed)
                    if key not in runs:
                        raise ValueError(f"Missing proposition result: {key}")
                    selected.append(runs[key])
                for run in selected:
                    if run.get("epochs") != 10:
                        raise ValueError(
                            f"Proposition run is not 10 epochs: {dataset}/{backbone}/{core}"
                        )
                    if run.get("selection_rule") != "validation accuracy; Evidence@1 breaks exact ties":
                        raise ValueError(
                            f"Unexpected selection rule: {dataset}/{backbone}/{core}"
                        )
                    if (
                        run.get("input_truncation_allowed") is not False
                        or run.get("input_policy", {}).get(
                            "tokenizer_truncation"
                        )
                        is not False
                        or run.get("input_policy", {}).get(
                            "sentence_overflow"
                        )
                        != "raise"
                    ):
                        raise ValueError(
                            f"Input policy mismatch: {dataset}/{backbone}/{core}"
                        )
                    records = run.get("split_records")
                    if not records:
                        raise ValueError(
                            f"Missing split fingerprints: {dataset}/{backbone}/{core}"
                        )
                    expected_sizes = PROPOSITION_SPLIT_SIZES[dataset]
                    if (
                        records["train"].get("examples")
                        != expected_sizes["train"]
                        or records["validation"].get("examples")
                        != expected_sizes["validation"]
                        or any(
                            records["tests"].get(name, {}).get("examples") != size
                            for name, size in expected_sizes["tests"].items()
                        )
                    ):
                        raise ValueError(
                            f"Unexpected proposition split sizes: {dataset}/{backbone}/{core}"
                        )
                    for split_name, record in (
                        ("train", records["train"]),
                        ("validation", records["validation"]),
                    ):
                        fingerprint_sets.setdefault((dataset, split_name), set()).add(
                            record["sha256"]
                        )
                    for split_name, record in records["tests"].items():
                        fingerprint_sets.setdefault(
                            (dataset, f"test:{split_name}"), set()
                        ).add(record["sha256"])
                split_summaries = {}
                for split_name in dataset_splits:
                    splits = [run["results"][split_name] for run in selected]
                    test_sizes = {split["total"] for split in splits}
                    if len(test_sizes) != 1:
                        raise ValueError(
                            "Test-size mismatch for "
                            f"{dataset}/{backbone}/{core}/{split_name}: {test_sizes}"
                        )
                    depth_keys = sorted(
                        set.intersection(
                            *(set(split["by_depth"]) for split in splits)
                        ),
                        key=int,
                    )
                    by_depth = {}
                    for depth in depth_keys:
                        totals = {
                            split["by_depth_counts"][depth]["total"]
                            for split in splits
                        }
                        if len(totals) != 1:
                            raise ValueError(
                                "Depth-count mismatch for "
                                f"{dataset}/{backbone}/{core}/{split_name}/D{depth}: "
                                f"{totals}"
                            )
                        by_depth[depth] = {
                            "accuracy": summary(
                                [float(split["by_depth"][depth]) for split in splits]
                            ),
                            "total": totals.pop(),
                        }
                    split_summaries[split_name] = {
                        "test_size": test_sizes.pop(),
                        "accuracy": summary(
                            [float(split["accuracy"]) for split in splits]
                        ),
                        "evidence_at_1": optional_summary(
                            [split.get("evidence_at_1") for split in splits]
                        ),
                        "by_depth": by_depth,
                    }

                primary = split_summaries[primary_splits[dataset]]
                aggregated[dataset][backbone][core] = {
                    "seeds": list(SEEDS),
                    "code_revisions": sorted(
                        {run["code_revision"] for run in selected}
                    ),
                    "split": primary_splits[dataset],
                    "test_size": primary["test_size"],
                    "accuracy": primary["accuracy"],
                    "evidence_at_1": primary["evidence_at_1"],
                    "by_depth": primary["by_depth"],
                    "splits": split_summaries,
                }
    inconsistent = {
        key: sorted(values)
        for key, values in fingerprint_sets.items()
        if len(values) != 1
    }
    if inconsistent:
        raise ValueError(f"Proposition split-fingerprint mismatch: {inconsistent}")
    aggregated["_data_audit"] = {
        f"{dataset}/{split_name}": next(iter(values))
        for (dataset, split_name), values in sorted(fingerprint_sets.items())
    }
    return aggregated


def metric_text(metric: dict | None, digits: int = 3) -> str:
    if metric is None:
        return "--"
    return f"{metric['mean']:.{digits}f} +/- {metric['std']:.{digits}f}"


def latex_metric(metric: dict | None, digits: int = 3) -> str:
    if metric is None:
        return "--"
    mean = f"{metric['mean']:.{digits}f}".lstrip("0")
    std = f"{metric['std']:.{digits}f}".lstrip("0")
    return f"${mean}{{\\pm}}{std}$"


def table_rows(
    clutrr: dict,
    proposition: dict,
    backbones: list[str],
    cores: list[str],
) -> list[dict]:
    rows = []
    for backbone in backbones:
        for core in cores:
            rows.append(
                {
                    "backbone": backbone,
                    "core": core,
                    "method": METHOD_LABELS[core],
                    "clutrr_overall": clutrr[backbone][core]["overall"],
                    "clutrr_held_out_4_10": clutrr[backbone][core]["held_out_4_10"],
                    "clutrr_transition_at_1": clutrr[backbone][core]["transition_at_1"],
                    "proofwriter_accuracy": proposition["proofwriter"][backbone][core]["accuracy"],
                    "proofwriter_evidence_at_1": proposition["proofwriter"][backbone][core]["evidence_at_1"],
                    "ruletaker_accuracy": proposition["ruletaker"][backbone][core]["accuracy"],
                    "ruletaker_evidence_at_1": proposition["ruletaker"][backbone][core]["evidence_at_1"],
                }
            )
    return rows


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "# Backbone/core matrix",
        "",
        "Values are mean +/- sample standard deviation over seeds 0/1/42.",
        "ProofWriter uses the held-out depth-5 configuration; RuleTaker uses the full QDep1--5 test view.",
        "",
        "| Backbone | Method | CLUTRR Overall | CLUTRR H4--10 | T@1 | ProofWriter Acc. | E@1 | RuleTaker Acc. | E@1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {backbone} | {method} | {co} | {ch} | {ct} | {pa} | {pe} | {ra} | {re} |".format(
                backbone=row["backbone"],
                method=row["method"],
                co=metric_text(row["clutrr_overall"]),
                ch=metric_text(row["clutrr_held_out_4_10"]),
                ct=metric_text(row["clutrr_transition_at_1"]),
                pa=metric_text(row["proofwriter_accuracy"]),
                pe=metric_text(row["proofwriter_evidence_at_1"]),
                ra=metric_text(row["ruletaker_accuracy"]),
                re=metric_text(row["ruletaker_evidence_at_1"]),
            )
        )
    lines.extend(
        [
            "",
            "Encoder rows use answer labels only and do not expose a unit-selection score. Transition@1 and Evidence@1 are reported only for methods that expose the corresponding unit-level distribution.",
            "",
        ]
    )
    return "\n".join(lines)


def render_tex(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        lines.append(
            "{backbone} & {method} & {co} & {ch} & {ct} & {pa} & {pe} & {ra} & {re} \\\\".format(
                backbone=row["backbone"],
                method=row["method"],
                co=latex_metric(row["clutrr_overall"]),
                ch=latex_metric(row["clutrr_held_out_4_10"]),
                ct=latex_metric(row["clutrr_transition_at_1"]),
                pa=latex_metric(row["proofwriter_accuracy"]),
                pe=latex_metric(row["proofwriter_evidence_at_1"]),
                ra=latex_metric(row["ruletaker_accuracy"]),
                re=latex_metric(row["ruletaker_evidence_at_1"]),
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = build_parser().parse_args()
    clutrr = collect_clutrr(
        Path(args.clutrr_root),
        args.backbones,
        args.cores,
    )
    proposition = collect_proposition(
        [Path(root) for root in args.proposition_root],
        args.backbones,
        args.cores,
    )
    revisions = {
        revision
        for backbone in args.backbones
        for core in args.cores
        for revision in clutrr[backbone][core]["code_revisions"]
    }
    revisions.update(
        revision
        for dataset in ("proofwriter", "ruletaker")
        for backbone in args.backbones
        for core in args.cores
        for revision in proposition[dataset][backbone][core]["code_revisions"]
    )
    if len(revisions) != 1:
        raise ValueError(f"Expected one experiment revision, found {sorted(revisions)}")
    rows = table_rows(
        clutrr,
        proposition,
        args.backbones,
        args.cores,
    )
    payload = {
        "protocol": {
            "code_revision": next(iter(revisions)),
            "seeds": list(SEEDS),
            "backbones": args.backbones,
            "cores": args.cores,
            "main_table_proofwriter_split": "depth-5",
            "main_table_ruletaker_split": "test",
        },
        "clutrr": clutrr,
        "proposition": proposition,
        "table_rows": rows,
    }
    Path(args.output_json).write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    Path(args.output_markdown).write_text(
        render_markdown(rows), encoding="utf-8"
    )
    Path(args.output_tex).write_text(render_tex(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
