from tempfile import TemporaryDirectory
from pathlib import Path

import pytest
import torch
from torch import nn

from trua.cli.train_entity_path import build_arg_parser
from trua.experiments.train_entity_baseline import parse_training_args
from trua.adapters.entity_path.collator import EntityPathCollator
from trua.adapters.entity_path import model as entity_model_module
from trua import baselines as baseline_module
from trua.core.unit_attention import TRUAUnitAttention
from trua.core.common import ENTITY_PATH_ADAPTER, PROPOSITION_EVIDENCE_ADAPTER
from trua.training.model_selection import stratified_train_validation_split
from trua.training.robustness import _count_reference_transition_hits

from trua.adapters.proposition_evidence.pipeline import (
    complete_input_limits,
    select_query_anchor,
    validation_selection_key,
)
from trua.datasets._proposition_benchmarks import _first_existing


def _dense_hop_scores(edges, unit_count):
    dense = edges["selection_logits"].new_full(
        edges["selection_logits"].shape[:2] + (unit_count,), -1e4
    )
    return dense.scatter(2, edges["edge_index"], edges["selection_logits"])


class _MockEncoding(dict):
    def __getattr__(self, key):
        return self[key]


class _RecordingTokenizer:
    def __init__(self, width=6):
        self.calls = []
        self.width = width

    def __call__(self, texts, text_pair=None, **kwargs):
        texts = list(texts)
        paired = list(text_pair) if text_pair is not None else None
        self.calls.append(
            (
                texts,
                paired,
                kwargs.get("max_length"),
                kwargs.get("truncation"),
            )
        )
        return _MockEncoding(
            input_ids=torch.ones(len(texts), self.width, dtype=torch.long),
            attention_mask=torch.ones(len(texts), self.width, dtype=torch.long),
        )


class _DummyBackbone(nn.Module):
    def __init__(self, hidden_size=12):
        super().__init__()
        self.config = type("Config", (), {"hidden_size": hidden_size})()
        self.embedding = nn.Embedding(64, hidden_size)

    def forward(self, input_ids, attention_mask):
        del attention_mask
        return type(
            "Output",
            (),
            {"last_hidden_state": self.embedding(input_ids)},
        )()


def _collator_example():
    return {
        "story": "Alice is Bob's mother.",
        "query": ("Alice", "Bob"),
        "target_id": 0,
        "hops": 2,
        "query_indices": (0, 1),
        "path_indices": [0, 1],
        "path_rel_labels": [],
        "num_nodes": 2,
        "node_spans": [(1, 2), (4, 5)],
    }


def test_separate_unit_encoding_keeps_query_out_of_unit_sequence():
    tokenizer = _RecordingTokenizer()
    collator = EntityPathCollator(
        tokenizer,
        model_type="bert",
        unit_encoding_mode="separate",
    )

    output = collator([_collator_example()])

    assert tokenizer.calls == [
        (["Alice is Bob's mother."], None, None, False),
        (["Alice and Bob"], None, None, False),
    ]
    assert output["query_input_ids"] is not None
    assert output["query_attention_mask"] is not None


def test_joint_unit_encoding_preserves_native_sequence_pair_input():
    tokenizer = _RecordingTokenizer()
    collator = EntityPathCollator(
        tokenizer,
        model_type="bert",
        unit_encoding_mode="joint",
    )

    output = collator([_collator_example()])

    assert tokenizer.calls == [
        (["Alice is Bob's mother."], ["Alice and Bob"], None, False),
    ]
    assert output["query_input_ids"] is None
    assert output["query_attention_mask"] is None


def test_entity_collator_rejects_overlength_input_without_truncating():
    tokenizer = _RecordingTokenizer(width=513)
    collator = EntityPathCollator(
        tokenizer,
        model_type="bert",
        unit_encoding_mode="joint",
    )

    with pytest.raises(ValueError, match="inputs are never truncated"):
        collator([_collator_example()])


def test_unit_encoding_mode_is_exposed_by_training_cli():
    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.unit_encoding_mode == "joint"
    assert defaults.sparse_top_k == 0
    assert defaults.force_reference_edges is False
    assert defaults.use_goal_guidance is True
    separate = parser.parse_args(["--unit_encoding_mode", "separate"])
    assert separate.unit_encoding_mode == "separate"


def test_entity_baseline_yaml_is_loaded_and_cli_overrides_it(tmp_path):
    config = tmp_path / "encoder.yaml"
    config.write_text(
        "\n".join(
            [
                "core_type: encoder",
                "model_type: bert",
                "epochs: 10",
                "seed: 42",
                "metrics_out: outputs/from_config.json",
            ]
        ),
        encoding="utf-8",
    )

    args = parse_training_args(
        [
            "--config",
            str(config),
            "--epochs",
            "2",
            "--metrics_out",
            "outputs/from_cli.json",
        ]
    )

    assert args.core_type == "encoder"
    assert args.model_type == "bert"
    assert args.epochs == 2
    assert args.seed == 42
    assert args.metrics_out == "outputs/from_cli.json"


def test_supported_entity_models_use_first_token_pooling(monkeypatch):
    monkeypatch.setattr(
        entity_model_module,
        "build_backbone_model",
        lambda *args, **kwargs: _DummyBackbone(),
    )
    monkeypatch.setattr(
        baseline_module,
        "build_backbone_model",
        lambda *args, **kwargs: _DummyBackbone(),
    )
    trua = entity_model_module.EntityPathTRUA(
        torch.device("cpu"),
        tokenizer=None,
        model_type="bert",
    )
    baseline = baseline_module.ControlledEntityPathBaseline(
        torch.device("cpu"),
        tokenizer=None,
        core_type="encoder",
        model_type="bert",
    )
    states = torch.randn(2, 4, 12)
    mask = torch.ones(2, 4, dtype=torch.long)

    assert torch.equal(trua._pool_sequence(states, mask), states[:, 0])
    assert torch.equal(baseline._pool_sequence(states, mask), states[:, 0])


def test_entity_trua_forward_uses_current_selection_contract(monkeypatch):
    monkeypatch.setattr(
        entity_model_module,
        "build_backbone_model",
        lambda *args, **kwargs: _DummyBackbone(),
    )
    model = entity_model_module.EntityPathTRUA(
        torch.device("cpu"),
        tokenizer=None,
        model_type="bert",
    )
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
        "attention_mask": torch.ones(1, 6, dtype=torch.long),
        "labels": torch.tensor([0]),
        "entity_spans": torch.tensor([[[1, 2], [3, 4]]]),
        "path_node_ids": torch.tensor([[0, 1]]),
        "path_rel_ids": torch.tensor([[0]]),
        "query_indices": torch.tensor([[0, 1]]),
    }

    output = model(batch, lambda_transition=1.0, lambda_edge=1.0)

    assert output["logits"].shape == (1, 21)
    assert torch.isfinite(output["loss"])
    assert output["losses"]["transition"] >= 0.0


def test_goal_embedding_changes_step_scores_only_when_enabled():
    torch.manual_seed(7)
    units = torch.randn(2, 5, 12)
    mask = torch.ones(2, 5, dtype=torch.bool)
    goal_a = torch.randn(2, 12)
    goal_b = torch.randn(2, 12)
    layer = TRUAUnitAttention(
        hidden_size=12,
        num_relations=4,
        dropout=0.0,
        top_k=None,
    ).eval()

    _, edges_a = layer(units, mask, goal_embedding=goal_a)
    _, edges_b = layer(units, mask, goal_embedding=goal_b)
    assert not torch.allclose(_dense_hop_scores(edges_a, 5), _dense_hop_scores(edges_b, 5))

    layer.use_goal_guidance = False
    _, edges_a = layer(units, mask, goal_embedding=goal_a)
    _, edges_b = layer(units, mask, goal_embedding=goal_b)
    assert torch.allclose(_dense_hop_scores(edges_a, 5), _dense_hop_scores(edges_b, 5))


def test_validation_split_is_fixed_and_stratified():
    dataset = list(range(40))
    strata = [(index % 2, index % 4) for index in dataset]
    train_a, validation_a = stratified_train_validation_split(dataset, strata, 0.2, 2027)
    train_b, validation_b = stratified_train_validation_split(dataset, strata, 0.2, 2027)

    assert train_a.indices == train_b.indices
    assert validation_a.indices == validation_b.indices
    assert set(train_a.indices).isdisjoint(validation_a.indices)
    assert sorted(train_a.indices + validation_a.indices) == dataset


def test_proposition_query_anchor_can_be_controlled_independently():
    query = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    shared_anchor = torch.tensor([7.0, 8.0])

    guided = select_query_anchor(query, shared_anchor, use_query_anchor=True)
    unguided = select_query_anchor(query, shared_anchor, use_query_anchor=False)

    assert guided is query
    assert torch.equal(unguided, torch.tensor([[7.0, 8.0], [7.0, 8.0]]))
    assert not torch.equal(unguided[0], query[0])
    assert not torch.equal(unguided[1], query[1])


def test_proposition_selection_uses_evidence_only_as_an_accuracy_tiebreaker():
    higher_accuracy = {"accuracy": 0.9, "evidence_at_1": 0.1}
    lower_accuracy = {"accuracy": 0.8, "evidence_at_1": 1.0}
    same_accuracy_better_evidence = {"accuracy": 0.9, "evidence_at_1": 0.7}

    assert validation_selection_key(higher_accuracy) > validation_selection_key(lower_accuracy)
    assert validation_selection_key(same_accuracy_better_evidence) > validation_selection_key(higher_accuracy)


def test_transition_at_one_counts_each_reference_path_edge():
    edge_index = torch.tensor(
        [
            [[0, 1, 2], [0, 1, 2], [0, 1, 2]],
            [[0, 1, 2], [0, 1, 2], [0, 1, 2]],
        ]
    )
    selection_logits = torch.tensor(
        [
            [[0.0, 4.0, 1.0], [5.0, 0.0, 1.0], [0.0, 1.0, 2.0]],
            [[1.0, 0.0, 2.0], [0.0, 2.0, 1.0], [3.0, 0.0, 1.0]],
        ]
    )
    sparse_edges = {
        "edge_index": edge_index,
        "selection_logits": selection_logits,
        "edge_valid": torch.ones_like(edge_index, dtype=torch.bool),
    }
    paths = torch.tensor([[0, 1, 2, -1], [2, 0, -1, -1]])

    hits, total = _count_reference_transition_hits(sparse_edges, paths)

    assert hits == 2
    assert total == 3


def test_adapter_specs_distinguish_paths_from_evidence_sets():
    assert ENTITY_PATH_ADAPTER.supervision_type == "ordered_path"
    assert PROPOSITION_EVIDENCE_ADAPTER.supervision_type == "evidence_set"


def test_proposition_defaults_preserve_complete_paper_inputs():
    assert complete_input_limits("proofwriter", 16, 192) == (32, 512)
    assert complete_input_limits("ruletaker_raw", 24, 192) == (32, 512)
    assert complete_input_limits("proofwriter", 16, 192, allow_truncation=True) == (16, 192)


def test_dataset_variant_resolution_does_not_mix_existing_directories():
    with TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        standard = root / "depth-3"
        extended = root / "depth-3ext-NatLang"
        standard.mkdir()
        extended.mkdir()

        assert _first_existing([standard, extended]) == standard
