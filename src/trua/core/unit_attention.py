import math

import torch
import torch.nn as nn


class TRUAUnitAttention(nn.Module):
    """Shared TRUA layer over task-defined reasoning units.

    One branch aggregates messages conditioned on latent pair types. A second
    branch scores goal-guided source-to-destination transitions whose
    distribution can be regularized by an adapter-specific selection
    objective.
    """

    def __init__(
        self,
        hidden_size: int,
        num_relations: int,
        dropout: float = 0.1,
        top_k: int | None = 8,
        use_relation_conditioning: bool = True,
        use_goal_guidance: bool = True,
        use_aggregation_branch: bool = True,
        use_step_branch: bool = True,
        relation_score_mode: str = "mlp",
        relation_rank: int = 64,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_relations = num_relations
        self.top_k = top_k
        self.use_relation_conditioning = use_relation_conditioning
        self.use_goal_guidance = use_goal_guidance
        self.use_aggregation_branch = use_aggregation_branch
        self.use_step_branch = use_step_branch
        if relation_score_mode not in {"mlp", "bilinear"}:
            raise ValueError(f"Unsupported relation_score_mode: {relation_score_mode}")
        self.relation_score_mode = relation_score_mode
        self.relation_rank = relation_rank

        self.q_aggregation = nn.Linear(hidden_size, hidden_size)
        self.k_aggregation = nn.Linear(hidden_size, hidden_size)
        self.v_aggregation = nn.Linear(hidden_size, hidden_size)

        self.q_selection = nn.Linear(hidden_size, hidden_size)
        self.k_selection = nn.Linear(hidden_size, hidden_size)
        self.v_selection = nn.Linear(hidden_size, hidden_size)
        self.q_goal = nn.Linear(hidden_size, hidden_size, bias=False)

        self.rel_mlp = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_relations),
        )
        self.rel_left = nn.Linear(hidden_size, num_relations * relation_rank, bias=False)
        self.rel_right = nn.Linear(hidden_size, num_relations * relation_rank, bias=False)
        self.rel_score_bias = nn.Parameter(torch.zeros(num_relations))

        self.rel_gamma = nn.Embedding(num_relations, hidden_size)
        self.rel_beta = nn.Embedding(num_relations, hidden_size)

        self.rel_bias_aggregation = nn.Parameter(torch.zeros(num_relations))
        self.rel_bias_selection = nn.Parameter(torch.zeros(num_relations))

        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden_size)

    def pair_rel_logits(self, e_i: torch.Tensor, e_j: torch.Tensor) -> torch.Tensor:
        if self.relation_score_mode == "bilinear":
            left = self.rel_left(e_i).view(*e_i.shape[:-1], self.num_relations, self.relation_rank)
            right = self.rel_right(e_j).view(*e_j.shape[:-1], self.num_relations, self.relation_rank)
            logits = (left * right).sum(dim=-1) / math.sqrt(self.relation_rank)
            return logits + self.rel_score_bias

        feats = torch.cat([e_i, e_j, e_i * e_j], dim=-1)
        return self.rel_mlp(feats)

    def _select_sparse_edges(
        self,
        base_scores: torch.Tensor,
        unit_mask: torch.Tensor,
        forced_edge_index: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, max_units, _ = base_scores.shape
        dense_mode = self.top_k is None or self.top_k <= 0
        k = max_units if dense_mode else min(self.top_k, max_units)

        dst_valid = unit_mask.unsqueeze(1).expand(-1, max_units, -1)
        candidate_scores = base_scores.masked_fill(~dst_valid, -1e4)
        if not dense_mode and max_units > 1:
            eye = torch.eye(max_units, device=base_scores.device, dtype=torch.bool).unsqueeze(0)
            candidate_scores = candidate_scores.masked_fill(eye, -1e4)

        _, edge_index = torch.topk(candidate_scores, k=k, dim=-1)
        if forced_edge_index is None or dense_mode:
            return edge_index

        forced = forced_edge_index.to(device=base_scores.device, dtype=torch.long)
        forced_clamped = forced.clamp(min=0, max=max_units - 1)
        forced_dst_valid = torch.gather(unit_mask, 1, forced_clamped)
        forced_valid = (forced >= 0) & unit_mask & forced_dst_valid
        has_forced = (edge_index == forced_clamped.unsqueeze(-1)).any(dim=-1)
        replace = forced_valid & ~has_forced

        edge_index = edge_index.clone()
        edge_index[:, :, -1] = torch.where(replace, forced_clamped, edge_index[:, :, -1])
        return edge_index

    def forward(
        self,
        unit_embeddings: torch.Tensor,
        unit_mask: torch.Tensor,
        goal_indices: torch.Tensor | None = None,
        goal_embedding: torch.Tensor | None = None,
        forced_edge_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz, max_units, hidden_size = unit_embeddings.shape
        unit_mask = unit_mask.bool()

        q_selection = self.q_selection(unit_embeddings)
        if goal_embedding is None and goal_indices is not None:
            goal_idx = goal_indices.clamp(min=0, max=max_units - 1)
            b_idx = torch.arange(bsz, device=unit_embeddings.device)
            goal_embedding = unit_embeddings[b_idx, goal_idx]
            goal_valid = torch.gather(unit_mask, 1, goal_idx.unsqueeze(1)).squeeze(1)
        else:
            goal_valid = torch.ones(bsz, device=unit_embeddings.device, dtype=torch.bool)
        if self.use_goal_guidance and goal_embedding is not None:
            q_selection = (
                q_selection
                + self.q_goal(goal_embedding).unsqueeze(1)
                * goal_valid[:, None, None].to(q_selection.dtype)
            )

        k_selection = self.k_selection(unit_embeddings)
        base_scores_selection = (
            torch.matmul(q_selection, k_selection.transpose(1, 2))
            / math.sqrt(hidden_size)
        )
        edge_index = self._select_sparse_edges(
            base_scores_selection,
            unit_mask,
            forced_edge_index,
        )

        q_aggregation = self.q_aggregation(unit_embeddings)
        k_aggregation = self.k_aggregation(unit_embeddings)
        v_aggregation = self.v_aggregation(unit_embeddings)
        v_selection = self.v_selection(unit_embeddings)
        base_scores_aggregation = (
            torch.matmul(q_aggregation, k_aggregation.transpose(1, 2))
            / math.sqrt(hidden_size)
        )

        src_embs = unit_embeddings.unsqueeze(2).expand(-1, -1, edge_index.size(-1), -1)
        gather_index = edge_index.unsqueeze(-1).expand(-1, -1, -1, hidden_size)
        expanded_units = unit_embeddings.unsqueeze(1).expand(-1, max_units, -1, -1)
        dst_embs = torch.gather(expanded_units, 2, gather_index)

        rel_logits = self.pair_rel_logits(src_embs, dst_embs)
        rel_probs = torch.softmax(rel_logits, dim=-1)
        if self.use_relation_conditioning:
            gamma = torch.matmul(rel_probs, self.rel_gamma.weight)
            beta = torch.matmul(rel_probs, self.rel_beta.weight)
        else:
            gamma = torch.zeros_like(src_embs)
            beta = torch.zeros_like(src_embs)

        expanded_valid = unit_mask.unsqueeze(1).expand(-1, max_units, -1)
        dst_edge_valid = torch.gather(expanded_valid, 2, edge_index)
        edge_valid = unit_mask.unsqueeze(-1) & dst_edge_valid

        aggregation_scores = torch.gather(
            base_scores_aggregation,
            2,
            edge_index,
        )
        selection_scores = torch.gather(
            base_scores_selection,
            2,
            edge_index,
        )
        if self.use_relation_conditioning:
            aggregation_scores = aggregation_scores + torch.matmul(
                rel_probs,
                self.rel_bias_aggregation,
            )
            selection_scores = selection_scores + torch.matmul(
                rel_probs,
                self.rel_bias_selection,
            )
        aggregation_scores = aggregation_scores.masked_fill(~edge_valid, -1e4)
        selection_scores = selection_scores.masked_fill(~edge_valid, -1e4)

        aggregation_weights = self.dropout(
            torch.softmax(aggregation_scores, dim=-1)
        )
        selection_weights = self.dropout(
            torch.softmax(selection_scores, dim=-1)
        )

        expanded_v_aggregation = v_aggregation.unsqueeze(1).expand(
            -1,
            max_units,
            -1,
            -1,
        )
        expanded_v_selection = v_selection.unsqueeze(1).expand(
            -1,
            max_units,
            -1,
            -1,
        )
        destination_v_aggregation = torch.gather(
            expanded_v_aggregation,
            2,
            gather_index,
        )
        destination_v_selection = torch.gather(
            expanded_v_selection,
            2,
            gather_index,
        )

        conditioned_v_aggregation = (
            destination_v_aggregation * (1.0 + gamma) + beta
        )
        conditioned_v_selection = (
            destination_v_selection * (1.0 + gamma) + beta
        )
        message_aggregation = torch.sum(
            aggregation_weights.unsqueeze(-1) * conditioned_v_aggregation,
            dim=2,
        )
        message_selection = torch.sum(
            selection_weights.unsqueeze(-1) * conditioned_v_selection,
            dim=2,
        )
        if not self.use_aggregation_branch:
            message_aggregation = torch.zeros_like(message_aggregation)
        if not self.use_step_branch:
            message_selection = torch.zeros_like(message_selection)

        updated = self.ln(
            unit_embeddings
            + self.dropout(message_aggregation + message_selection)
        )
        out = torch.where(unit_mask.unsqueeze(-1), updated, torch.zeros_like(updated))

        sparse_edges = {
            "edge_index": edge_index,
            "edge_valid": edge_valid,
            "selection_logits": selection_scores,
            "rel_logits": rel_logits,
        }
        return out, sparse_edges
