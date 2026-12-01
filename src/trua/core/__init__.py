"""Dataset-independent TRUA layers, objectives, and controlled baselines."""

from trua.core.common import (
    ENTITY_PATH_ADAPTER,
    PROPOSITION_EVIDENCE_ADAPTER,
    ReasoningAdapterSpec,
    TransitionRegularizedUnitAttentionCore,
    masked_evidence_distribution_loss,
)
from trua.core.unit_attention import TRUAUnitAttention

__all__ = [
    "ENTITY_PATH_ADAPTER",
    "PROPOSITION_EVIDENCE_ADAPTER",
    "ReasoningAdapterSpec",
    "TRUAUnitAttention",
    "TransitionRegularizedUnitAttentionCore",
    "masked_evidence_distribution_loss",
]
