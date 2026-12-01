"""Controlled unit-level baselines using the same text adapters as TRUA."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

from trua.encoders import build_backbone_model
from trua.core.common import TransitionRegularizedUnitAttentionCore


def _official_dual_attention_class():
    """Load the pinned third-party DAT implementation without vendoring it."""
    try:
        from dual_attention.dual_attention import DualAttention

        return DualAttention
    except ImportError:
        candidates = [
            os.environ.get("TRUA_DUAL_ATTENTION_ROOT"),
            str(Path(__file__).resolve().parents[2] / "third_party" / "dual-attention"),
        ]
        for candidate in candidates:
            if not candidate or not Path(candidate).is_dir():
                continue
            sys.path.insert(0, candidate)
            try:
                from dual_attention.dual_attention import DualAttention

                return DualAttention
            except ImportError:
                continue
    raise ImportError(
        "Dual Attention is unavailable. See the DAT setup in README.md or set "
        "TRUA_DUAL_ATTENTION_ROOT to the official repository."
    )


class ContentSelfAttentionCore(nn.Module):
    """Content-only self-attention over grounded units."""

    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)

    def forward_with_scores(
        self,
        units: torch.Tensor,
        valid_mask: torch.Tensor,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del query
        attended, weights = self.attention(
            units,
            units,
            units,
            key_padding_mask=~valid_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        updated = self.attn_norm(units + attended)
        updated = self.ffn_norm(updated + self.ffn(updated))
        updated = updated * valid_mask.unsqueeze(-1).to(updated.dtype)

        pair_mask = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        logits = torch.log(weights.clamp_min(1e-8)).masked_fill(~pair_mask, -1e4)
        return updated, logits

    def forward(self, units: torch.Tensor, valid_mask: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        updated, _ = self.forward_with_scores(units, valid_mask, query)
        return updated


class OfficialDualAttentionCore(nn.Module):
    """Task-adapted wrapper around the official Dual Attention module."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int = 2,
        sensory_heads: int = 4,
        relational_heads: int = 4,
        relations: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        dual_attention = _official_dual_attention_class()
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "dual": dual_attention(
                            d_model=hidden_size,
                            n_heads_sa=sensory_heads,
                            n_heads_ra=relational_heads,
                            dropout=dropout,
                            ra_kwargs={"n_relations": relations},
                            ra_type="relational_attention",
                        ),
                        "attn_norm": nn.LayerNorm(hidden_size),
                        "ffn": nn.Sequential(
                            nn.Linear(hidden_size, hidden_size * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_size * 2, hidden_size),
                            nn.Dropout(dropout),
                        ),
                        "ffn_norm": nn.LayerNorm(hidden_size),
                    }
                )
                for _ in range(num_layers)
            ]
        )

    @staticmethod
    def _mean_attention_logits(self_scores, relation_scores, pair_mask):
        score_groups = []
        if self_scores is not None:
            score_groups.append(self_scores.mean(dim=1))
        if relation_scores:
            score_groups.append(relation_scores[0].mean(dim=1))
        if not score_groups:
            raise RuntimeError("Official Dual Attention returned no attention scores")
        probabilities = torch.stack(score_groups, dim=0).mean(dim=0)
        return torch.log(probabilities.clamp_min(1e-8)).masked_fill(
            ~pair_mask, -1e4
        )

    def forward_with_scores(
        self,
        units: torch.Tensor,
        valid_mask: torch.Tensor,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        states = units + self.query_proj(query).unsqueeze(1)
        symbols = units
        key_mask = valid_mask[:, None, None, :]
        pair_mask = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        logits = None
        for layer in self.layers:
            attended, self_scores, relation_scores = layer["dual"](
                states,
                symbols,
                attn_mask=key_mask,
                need_weights=True,
            )
            states = layer["attn_norm"](states + attended)
            states = layer["ffn_norm"](states + layer["ffn"](states))
            states = states * valid_mask.unsqueeze(-1).to(states.dtype)
            logits = self._mean_attention_logits(
                self_scores,
                relation_scores,
                pair_mask,
            )
        return states, logits

    def forward(
        self,
        units: torch.Tensor,
        valid_mask: torch.Tensor,
        query: torch.Tensor,
    ) -> torch.Tensor:
        updated, _ = self.forward_with_scores(units, valid_mask, query)
        return updated


class ControlledEntityPathBaseline(TransitionRegularizedUnitAttentionCore):
    """Shared wrapper for controlled encoder and unit-reasoning baselines."""

    SUPPORTED_CORES = {
        "encoder",
        "self_attention",
        "self_attention_matched",
        "dual_attention",
    }

    def __init__(
        self,
        device: torch.device,
        tokenizer,
        *,
        core_type: str,
        model_type: str = "deberta-v3",
        model_name_or_path: str | None = None,
        pair_feature_mode: str = "product",
        lambda_transition: float = 0.0,
        lambda_edge: float = 0.0,
        allow_matched_dat: bool = False,
    ):
        super().__init__()
        if core_type not in self.SUPPORTED_CORES:
            raise ValueError(f"Unsupported controlled core: {core_type}")
        if pair_feature_mode not in {"product", "product_diff"}:
            raise ValueError(f"Unsupported pair features: {pair_feature_mode}")

        self.device = device
        self.tokenizer = tokenizer
        self.core_type = core_type
        self.model_type = model_type.lower()
        self.pooling = "cls"
        self.pair_feature_mode = pair_feature_mode
        self.lambda_transition = lambda_transition
        self.lambda_edge = lambda_edge
        self.matched_objective = core_type == "self_attention_matched" or (
            core_type == "dual_attention" and allow_matched_dat
        )

        if not self.matched_objective and (lambda_transition != 0.0 or lambda_edge != 0.0):
            raise ValueError("Matched path objectives are supported only by self_attention_matched")

        self.encoder = build_backbone_model(
            self.model_type,
            model_name_or_path=model_name_or_path,
        )
        self.hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(self.hidden_size, 21)

        if core_type != "encoder":
            self.query_ctx_proj = nn.Sequential(
                nn.Linear(self.hidden_size * 3, self.hidden_size),
                nn.Tanh(),
            )
            pair_feature_dim = self.hidden_size * (4 if pair_feature_mode == "product_diff" else 3)
            self.pair_classifier = nn.Sequential(
                nn.Linear(pair_feature_dim, self.hidden_size),
                nn.ReLU(),
                nn.Linear(self.hidden_size, 21),
            )

        if core_type in {"self_attention", "self_attention_matched"}:
            self.unit_core = ContentSelfAttentionCore(self.hidden_size)
        elif core_type == "dual_attention":
            self.unit_core = OfficialDualAttentionCore(self.hidden_size)
        else:
            self.unit_core = None

        if self.matched_objective:
            self.edge_classifier = nn.Sequential(
                nn.Linear(pair_feature_dim, self.hidden_size),
                nn.ReLU(),
                nn.Linear(self.hidden_size, 21),
            )

    def _matched_path_losses(self, attention_logits, units, path_node_ids, path_rel_ids):
        transition_sum = attention_logits.new_tensor(0.0)
        edge_sum = attention_logits.new_tensor(0.0)
        transition_count = 0
        edge_count = 0

        for batch_index in range(path_node_ids.size(0)):
            path = path_node_ids[batch_index]
            path = path[path >= 0]
            if path.numel() < 2:
                continue

            source = path[:-1]
            destination = path[1:]
            transition_sum = transition_sum + nn.functional.cross_entropy(
                attention_logits[batch_index, source],
                destination,
                reduction="sum",
            )
            transition_count += int(source.numel())

            if path_rel_ids is None:
                continue
            relations = path_rel_ids[batch_index]
            relations = relations[relations >= 0]
            edge_total = min(source.numel(), relations.numel())
            if edge_total == 0:
                continue
            source = source[:edge_total]
            destination = destination[:edge_total]
            pair = self._pair_features(
                units[batch_index, source],
                units[batch_index, destination],
            )
            edge_sum = edge_sum + nn.functional.cross_entropy(
                self.edge_classifier(pair),
                relations[:edge_total],
                reduction="sum",
            )
            edge_count += int(edge_total)

        return (
            transition_sum / max(transition_count, 1),
            edge_sum / max(edge_count, 1),
        )

    def compute_logits(
        self,
        input_ids,
        attention_mask,
        entity_spans,
        query_indices,
        path_node_ids=None,
    ):
        del path_node_ids
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence = output.last_hidden_state.to(self.classifier.weight.dtype)
        pooled = self._pool_sequence(sequence, attention_mask)
        logits_cls = self.classifier(pooled)

        if self.unit_core is None:
            return logits_cls, None, None

        units = self._pool_unit_spans(sequence, entity_spans)
        valid_mask = entity_spans[:, :, 0] != -1
        query = self._build_query_context(units, query_indices)
        if self.core_type in {"self_attention_matched", "dual_attention"}:
            updated_units, attention_logits = self.unit_core.forward_with_scores(
                units,
                valid_mask,
                query,
            )
            unit_count = units.size(1)
            edge_index = torch.arange(unit_count, device=units.device)
            edge_index = edge_index.view(1, 1, unit_count).expand(units.size(0), unit_count, -1)
            edge_valid = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
            sparse_edges = {
                "edge_index": edge_index,
                "edge_valid": edge_valid,
                "selection_logits": attention_logits,
            }
        else:
            updated_units = self.unit_core(units, valid_mask, query)
            sparse_edges = None

        subject = query_indices[:, 0].clamp(min=0, max=updated_units.size(1) - 1)
        object_ = query_indices[:, 1].clamp(min=0, max=updated_units.size(1) - 1)
        batch_index = torch.arange(updated_units.size(0), device=updated_units.device)
        pair = self._pair_features(
            updated_units[batch_index, subject],
            updated_units[batch_index, object_],
        )
        logits = logits_cls + self.pair_classifier(pair)
        return logits, updated_units, sparse_edges

    def forward(self, batch_data):
        logits, updated_units, sparse_edges = self.compute_logits(
            input_ids=batch_data["input_ids"],
            attention_mask=batch_data["attention_mask"],
            entity_spans=batch_data["entity_spans"],
            query_indices=batch_data["query_indices"],
        )
        loss = nn.functional.cross_entropy(logits, batch_data["labels"])

        if batch_data.get("aug_input_ids") is not None:
            augmented_logits, _, _ = self.compute_logits(
                input_ids=batch_data["aug_input_ids"],
                attention_mask=batch_data["aug_attention_mask"],
                entity_spans=batch_data["aug_entity_spans"],
                query_indices=batch_data["query_indices"],
            )
            augmented_loss = nn.functional.cross_entropy(augmented_logits, batch_data["labels"])
            loss = 0.5 * (loss + augmented_loss)

        transition_loss = loss.new_tensor(0.0)
        edge_loss = loss.new_tensor(0.0)
        if self.matched_objective:
            transition_loss, edge_loss = self._matched_path_losses(
                sparse_edges["selection_logits"],
                updated_units,
                batch_data["path_node_ids"],
                batch_data.get("path_rel_ids"),
            )
            loss = loss + self.lambda_transition * transition_loss + self.lambda_edge * edge_loss

        return {
            "loss": loss,
            "logits": logits,
            "losses": {
                "main": float((loss - self.lambda_transition * transition_loss - self.lambda_edge * edge_loss).item()),
                "transition": float(transition_loss.item()),
                "edge": float(edge_loss.item()),
            },
        }
