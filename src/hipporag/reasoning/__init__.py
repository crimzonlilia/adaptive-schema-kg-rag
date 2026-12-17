"""Reasoning-aware context selection strategies for HippoRAG.

Each selector implements the same interface:
    selector.select_context(query: str, candidate_passages: List[str]) -> List[str]

Use ``create_selector(hipporag)`` to instantiate the selector configured in
``hipporag.global_config.selector_type``.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..HippoRAG import HippoRAG

from .base_selector import BaseSelector
from .rrf_selector import RRFSelector
from .mmr_selector import MMRSelector
from .bridging_selector import BridgingSelector
from .graph_path_selector import GraphPathSelector


def create_selector(hipporag: "HippoRAG"):
    """Factory: return the selector matching ``hipporag.global_config.selector_type``."""
    selector_type = getattr(hipporag.global_config, "selector_type", "base")
    _registry = {
        "base": BaseSelector,
        "rrf": RRFSelector,
        "mmr": MMRSelector,
        "bridging": BridgingSelector,
        "graph_path": GraphPathSelector,
    }
    cls = _registry.get(selector_type)
    if cls is None:
        raise ValueError(
            f"Unknown selector_type={selector_type!r}. "
            f"Choose from: {list(_registry.keys())}"
        )
    return cls(hipporag)


__all__ = [
    "create_selector",
    "BaseSelector",
    "RRFSelector",
    "MMRSelector",
    "BridgingSelector",
    "GraphPathSelector",
]
