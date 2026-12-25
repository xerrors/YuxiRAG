"""Four explicit embedding arrays; preserve legacy dot product and tie ordering."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import SeedConfig
from .graph import reject_labels, sha256, write_json

DEFAULT_CONFIG = SeedConfig()


@dataclass
class EmbeddingIndex:
    ids: list
    vectors: np.ndarray
    texts: list[str]

    def similarities(self, query_embedding, k=None):
        if not len(self.ids):
            return []
        query = np.asarray(query_embedding)
        if query.shape != (self.vectors.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Query embedding has incorrect dimension or nonfinite values")
        sims = np.dot(self.vectors, query)
        indices = np.argsort(sims)[::-1]
        if k:
            indices = indices[:k]
        return [(self.ids[i], float(sims[i])) for i in indices]


@dataclass
class IndexBundle:
    chunk: EmbeddingIndex
    entity: EmbeddingIndex
    event: EmbeddingIndex
    relation: EmbeddingIndex
    provenance: dict

    def validate_graph(self, graph, node_ids, config=DEFAULT_CONFIG):
        expected = index_texts(graph, node_ids, config)
        for name, (ids, texts) in expected.items():
            index = getattr(self, name)
            if index.ids != ids or index.texts != texts:
                raise ValueError(f"Embedding index is incompatible with graph/config: {name}")
        if self.provenance.get("seed_config") != asdict(config):
            raise ValueError("Embedding index seed configuration mismatch")

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        reject_labels(self.provenance)
        metadata = {"schema_version": 1, "provenance": self.provenance, "indices": {}}
        for name in ("chunk", "entity", "event", "relation"):
            index = getattr(self, name)
            np.save(directory / f"{name}.npy", index.vectors, allow_pickle=False)
            metadata["indices"][name] = {
                "ids": index.ids,
                "texts": index.texts,
                "array_sha256": sha256(directory / f"{name}.npy"),
            }
        write_json(directory / "index.json", metadata)

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        metadata = json.loads((directory / "index.json").read_text())
        reject_labels(metadata)
        result = {}
        dimensions = set()
        for name in ("chunk", "entity", "event", "relation"):
            item = metadata["indices"][name]
            path = directory / f"{name}.npy"
            if sha256(path) != item["array_sha256"]:
                raise ValueError(f"Index hash mismatch: {name}")
            vectors = np.load(path, allow_pickle=False)
            if (
                vectors.ndim != 2
                or len(vectors) != len(item["ids"])
                or len(item["texts"]) != len(item["ids"])
                or not np.isfinite(vectors).all()
            ):
                raise ValueError(f"Invalid index: {name}")
            if len(set(item["ids"])) != len(item["ids"]):
                raise ValueError("Duplicate index IDs")
            if len(vectors):
                dimensions.add(vectors.shape[1])
            result[name] = EmbeddingIndex(item["ids"], vectors, item["texts"])
        if len(dimensions) > 1:
            raise ValueError("Embedding dimensions differ")
        return cls(**result, provenance=metadata["provenance"])


def index_texts(graph, node_ids, config=DEFAULT_CONFIG):
    """Keep the source graph's insertion order, including relation list positions."""
    entity_names = {node: entity.name for node, entity in graph.entities.items()}
    triples = {node: [] for node in entity_names}
    if config.entity_neighbor_triples:
        for relation in graph.relations:
            if relation.head in entity_names and relation.tail in entity_names:
                head, tail = entity_names[relation.head], entity_names[relation.tail]
                triples[relation.head].append(f"{head} {relation.relation} {tail}")
                triples[relation.tail].append(f"{tail} {relation.relation} {head}")
    entity_texts = [
        " ".join(sorted(set(triples[node]))) if triples[node] else entity_names[node] for node in entity_names
    ]

    def name(node):
        if node in graph.entities:
            return graph.entities[node].name
        if node in graph.events:
            return graph.events[node].description
        return graph.chunks[node].text[:50] if node in graph.chunks else node

    semantic = {"entity_relation", "event_relation", "event_participant"}
    mention = {"entity_mention_edge", "event_mention_edge"}
    nodes = set(node_ids)
    relations = [
        (i, relation)
        for i, relation in enumerate(graph.relations)
        if relation.head in nodes
        and relation.tail in nodes
        and (
            config.relation_index_mode == "all"
            or relation.relation_type in (semantic if config.relation_index_mode == "semantic" else mention)
        )
    ]
    return {
        "chunk": (list(graph.chunks), [item.text for item in graph.chunks.values()]),
        "entity": (list(entity_names), entity_texts),
        "event": (list(graph.events), [item.description for item in graph.events.values()]),
        "relation": (
            [i for i, _ in relations],
            [f"{name(r.head)} {r.relation} {name(r.tail)}" for _, r in relations],
        ),
    }


def entity_prefix(text, tokenizer, limit=4096):
    """Select an original-character prefix using the HotpotQA tokenizer budget."""
    def count(value):
        return len(tokenizer.encode(value, add_special_tokens=True, truncation=False))

    if count(text) <= limit:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if count(text[:middle]) <= limit:
            low = middle
        else:
            high = middle - 1
    if not low or count(text[:low]) > limit:
        raise ValueError('Invalid embedding prefix')
    return text[:low]


def build_embedding_index(graph, node_ids, embedder, *, provenance, config=DEFAULT_CONFIG, entity_tokenizer=None):
    """embedder.encode(texts) is externally owned; no normalization is added here.

    Dot products reproduce cosine only when the external model supplied unit
    vectors, as in the frozen normalized model. Persist that identity explicitly.
    """
    reject_labels(provenance)
    if not provenance.get("graph_sha256") or not provenance.get("embedding_model"):
        raise ValueError("Index provenance requires graph_sha256 and embedding_model")
    result = {}
    for kind, (ids, texts) in index_texts(graph, node_ids, config).items():
        # Preserve original strings for graph validation. Only the service input is truncated.
        inputs = ([entity_prefix(t, entity_tokenizer) for t in texts]
                  if kind == "entity" and entity_tokenizer is not None else texts)
        vectors = np.asarray(embedder.encode(inputs)) if texts else np.empty((0, 0), dtype=np.float64)
        if vectors.ndim != 2 or len(vectors) != len(ids) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid external embeddings: {kind}")
        result[kind] = EmbeddingIndex(ids, vectors, texts)
    dimensions = {item.vectors.shape[1] for item in result.values() if len(item.ids)}
    if len(dimensions) > 1:
        raise ValueError("Embedding dimensions differ")
    return IndexBundle(
        **result,
        provenance={
            **provenance,
            "entity_token_limit": 4096 if entity_tokenizer is not None else None,
            "text_sha256": {
                kind: hashlib.sha256(json.dumps(item.texts, ensure_ascii=False).encode()).hexdigest()
                for kind, item in result.items()
            },
            "similarity": "dot; external model normalization preserved",
            "seed_config": asdict(config),
        },
    )
