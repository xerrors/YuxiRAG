"""GraphRetriever personalization without intent, feedback, or implicit models."""

from __future__ import annotations
import numpy as np
from .config import SeedConfig
from .graph import write_json


class SeedBuilder:
    def __init__(self, graph, node_ids, indices, embedder, *, ner=None, config=SeedConfig()):
        self.graph, self.node_ids, self.indices = graph, list(node_ids), indices
        self.embedder, self.ner, self.config = embedder, ner, config
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("Duplicate node IDs")

    def __call__(self, query):
        return self.build(query)[0]

    def build(self, query, *, receipt_path=None):
        embedding = np.asarray(self.embedder.encode([query]))
        if embedding.ndim != 2 or len(embedding) != 1 or not np.isfinite(embedding).all():
            raise ValueError("Invalid query embedding")
        embedding = embedding[0]
        relevant, matches = {}, {}
        names = []
        if self.ner is not None:
            # An enabled entity recognizer must not silently fail.
            extract = getattr(self.ner, "question_ner", None)
            if extract is None:
                extract = self.ner.entities
            names = extract(query)
            for node, entity in self.graph.entities.items():
                if entity.name.lower() in names:
                    relevant[node] = 1.0
        ner_nodes = list(relevant)
        for kind, weight in (
            ("entity", self.config.entity_node_weight),
            ("event", self.config.event_node_weight),
            ("chunk", self.config.chunk_node_weight),
        ):
            if weight > 0:
                result = getattr(self.indices, kind).similarities(embedding)[: self.config.topk_nodes]
                matches[kind] = result
                for node, score in result:
                    if kind != "entity" or node not in relevant:
                        relevant[node] = score * weight
        if self.config.relation_edge_weight > 0:
            result = self.indices.relation.similarities(embedding)[: self.config.topk_edges]
            matches["relation"] = result
            for idx, score in result:
                if score > 0.1:
                    relation = self.graph.relations[idx]
                    for node in (relation.head, relation.tail):
                        relevant[node] = relevant.get(node, 0.0) + score * self.config.relation_edge_weight
        fallback = None
        if not relevant:
            fallback = "empty_matches"
            relevant = dict(self.indices.chunk.similarities(embedding, self.config.topk_nodes))
        nodes = set(self.node_ids)
        relevant = {node: score for node, score in relevant.items() if node in nodes and score > 0}
        total = sum(relevant.values())
        if total <= 0:
            fallback = "no_positive_graph_seeds"
            relevant = {
                node: score
                for node, score in self.indices.chunk.similarities(embedding, self.config.topk_nodes)
                if node in nodes and score > 0
            }
            total = sum(relevant.values())
        if total <= 0 or not np.isfinite(total):
            raise ValueError("No positive graph personalization seeds")
        vector = np.asarray([relevant.get(node, 0.0) / total for node in self.node_ids], dtype=np.float64)
        receipt = {
            "query": query,
            "ner_nodes": ner_nodes,
            "ner": sorted(names),
            "matches": matches,
            "fallback": fallback,
            "positive_weights": relevant,
            "normalizer": float(total),
            "normalized_seeds": {node: weight / total for node, weight in relevant.items()},
            "node_count": len(self.node_ids),
            "index_provenance": self.indices.provenance,
        }
        if receipt_path is not None:
            write_json(receipt_path, receipt)
        return vector, receipt


def build_seed(
    query, *, graph, node_ids, indices, embedder, ner=None, config=SeedConfig(), receipt_path=None
):
    return SeedBuilder(graph, node_ids, indices, embedder, ner=ner, config=config).build(
        query, receipt_path=receipt_path
    )
