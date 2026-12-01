import importlib.util
import json
from pathlib import Path

import pytest


def _load_aggregator():
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "matrices"
        / "aggregate_results.py"
    )
    specification = importlib.util.spec_from_file_location(
        "aggregate_results",
        path,
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _load_clutrr_runner():
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "matrices"
        / "clutrr_backbone_core.py"
    )
    specification = importlib.util.spec_from_file_location(
        "clutrr_backbone_core",
        path,
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_clutrr_h4_10_is_pooled_over_examples():
    aggregator = _load_aggregator()
    per_hop = {}
    for hop in range(2, 11):
        if hop == 4:
            per_hop[str(hop)] = {"correct": 1, "total": 1, "accuracy": 1.0}
        elif hop == 5:
            per_hop[str(hop)] = {"correct": 0, "total": 9, "accuracy": 0.0}
        else:
            per_hop[str(hop)] = {"correct": 0, "total": 1, "accuracy": 0.0}

    accuracy = aggregator.pooled_hop_accuracy(
        {"test": {"per_hop": per_hop}},
        4,
        10,
    )

    assert accuracy == pytest.approx(1 / 15)


def test_paper_table_exposes_overall_and_h4_10_columns():
    aggregator = _load_aggregator()
    metric = {"mean": 0.5, "std": 0.1, "values": [0.4, 0.5, 0.6]}
    row = {
        "backbone": "bert",
        "method": "TRUA",
        "clutrr_overall": metric,
        "clutrr_held_out_4_10": metric,
        "clutrr_transition_at_1": metric,
        "proofwriter_accuracy": metric,
        "proofwriter_evidence_at_1": metric,
        "ruletaker_accuracy": metric,
        "ruletaker_evidence_at_1": metric,
    }

    markdown = aggregator.render_markdown([row])

    assert "CLUTRR Overall" in markdown
    assert "CLUTRR H4--10" in markdown


def test_matrix_does_not_reuse_result_from_another_revision(tmp_path):
    runner = _load_clutrr_runner()
    path = tmp_path / "metrics.json"
    per_hop = {
        str(hop): {"accuracy": 0.5, "correct": 1, "total": 2}
        for hop in range(2, 11)
    }
    result = {
        "code_revision": "old-revision",
        "dataset": "data_089907f8",
        "core_type": "trua",
        "model_type": "bert",
        "model_name_or_path": "bert-base-uncased",
        "seed": 0,
        "epochs": 10,
        "train_size": 10094,
        "validation_size": 1045,
        "test_size": 1146,
        "checkpoint_selection": "validation",
        "validation_selection_metric": "unseen_4_10",
        "validation_source": {"dataset": "data_db9b8f04"},
        "selected_epoch": 3,
        "split_records": {
            "train": {"examples": 10094, "sha256": "train"},
            "validation": {"examples": 1045, "sha256": "validation"},
            "test": {"examples": 1146, "sha256": "test"},
        },
        "test": {"per_hop": per_hop},
    }
    path.write_text(json.dumps(result), encoding="utf-8")
    expected = {
        "code_revision": "new-revision",
        "dataset": "data_089907f8",
        "validation_dataset": "data_db9b8f04",
        "train_size": 10094,
        "core": "trua",
        "model_type": "bert",
        "model_path": "bert-base-uncased",
        "seed": 0,
        "epochs": 10,
    }

    assert runner.valid_result(path, expected) is False

    result["code_revision"] = "new-revision"
    path.write_text(json.dumps(result), encoding="utf-8")
    assert runner.valid_result(path, expected) is True
