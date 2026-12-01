"""Entity-path adapter used by relation-reasoning benchmarks."""

from trua.adapters.entity_path.collator import EntityPathCollator
from trua.adapters.entity_path.model import EntityPathTRUA

__all__ = ["EntityPathCollator", "EntityPathTRUA"]
