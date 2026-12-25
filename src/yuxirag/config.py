"""Explicit immutable configuration; no implicit environment or model loading."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GraphConfig:
    index_chunk_entity: bool = True
    index_entity: bool = True
    index_event: bool = True
    enable_chunk_connectivity: bool = True
    connectivity_min_shared: int = 1
    connectivity_max_neighbors: int = 5


@dataclass(frozen=True)
class SeedConfig:
    topk_nodes: int = 10
    topk_edges: int = 10
    entity_node_weight: float = 1.0
    event_node_weight: float = 1.0
    chunk_node_weight: float = 1.0
    relation_edge_weight: float = 1.0
    relation_index_mode: str = "all"
    entity_neighbor_triples: bool = True

    def __post_init__(self):
        import math

        if self.topk_nodes <= 0 or self.topk_edges <= 0:
            raise ValueError("Seed top-k values must be positive")
        if self.relation_index_mode not in {"all", "semantic", "mention"}:
            raise ValueError("Unknown relation_index_mode")
        for key in ("entity_node_weight", "event_node_weight", "chunk_node_weight", "relation_edge_weight"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
