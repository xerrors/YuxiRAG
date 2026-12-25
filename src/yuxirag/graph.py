"""Portable JSON graph and explicit frozen CSR assets (never pickle)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from .config import GraphConfig


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


DEFAULT_CONFIG = GraphConfig()


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str = ""
    source: str = ""


@dataclass
class Entity:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    source_chunks: list[str] = field(default_factory=list)


@dataclass
class Event:
    id: str
    description: str
    source_chunks: list[str] = field(default_factory=list)


@dataclass
class Relation:
    id: str
    head: str
    tail: str
    relation: str
    relation_type: str
    confidence: float = 1.0
    source_chunk: str | None = None


_FORBIDDEN = {
    "queries",
    "feedback_episodes",
    "gold_answers",
    "answers",
    "supporting_facts",
    "supporting_passages",
    "decomposition",
    "evaluation_labels",
    "gold_chunk_ids",
}


def reject_labels(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _FORBIDDEN and item:
                raise ValueError(f"Evaluation or persistent-state field forbidden in graph assets: {key}")
            reject_labels(item)
    elif isinstance(value, list):
        for item in value:
            reject_labels(item)


@dataclass
class Graph:
    chunks: dict[str, Chunk]
    entities: dict[str, Entity] = field(default_factory=dict)
    events: dict[str, Event] = field(default_factory=dict)
    relations: list[Relation] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data):
        reject_labels(data)

        def nodes(key, kind):
            raw = data.get(key, {})
            if not isinstance(raw, dict):
                raise TypeError(f"{key} must be an ordered JSON object")
            result = {}
            for node_id, row in raw.items():
                if row.get("id", node_id) != node_id:
                    raise ValueError("Node key/id mismatch")
                result[node_id] = kind(
                    **{name: row[name] for name in kind.__dataclass_fields__ if name in row} | {"id": node_id}
                )
            return result

        graph = cls(
            nodes("chunks", Chunk),
            nodes("entities", Entity),
            nodes("events", Event),
            [
                Relation(**{name: row[name] for name in Relation.__dataclass_fields__ if name in row})
                for row in data.get("relations", [])
            ],
        )
        all_ids = list(graph.chunks) + list(graph.entities) + list(graph.events)
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Node IDs must be globally unique")
        for relation in graph.relations:
            if not np.isfinite(relation.confidence) or relation.confidence < 0:
                raise ValueError("Relation confidence must be finite and nonnegative")
        return graph

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path):
        write_json(path, asdict(self))


def build_transition(graph, config=DEFAULT_CONFIG):
    """Match GraphRetriever's undirected graph, overwrite order, and node order."""
    import networkx as nx

    network = nx.Graph()
    for enabled, collection in (
        (config.index_chunk_entity, graph.chunks),
        (config.index_entity, graph.entities),
        (config.index_event, graph.events),
    ):
        if enabled:
            network.add_nodes_from(collection)
    for relation in graph.relations:
        if relation.head in network and relation.tail in network:
            network.add_edge(relation.head, relation.tail, weight=relation.confidence)
    if config.enable_chunk_connectivity:
        # Count shared sources through an inverted index. The later-only rule
        # and corpus-position tie break preserve the original undirected edges.
        chunks = list(graph.chunks)
        positions = {node: i for i, node in enumerate(chunks)}
        postings = [[] for _ in chunks]
        for collection in (graph.entities, graph.events):
            for item in collection.values():
                sources = sorted({positions[c] for c in item.source_chunks})
                for i in sources:
                    postings[i].append(sources)
        for i, first in enumerate(chunks):
            shared = Counter(j for group in postings[i] for j in group if j > i)
            neighbors = sorted((j for j in shared if shared[j] >= config.connectivity_min_shared),
                               key=lambda j: (-shared[j], j))
            for j in neighbors[:config.connectivity_max_neighbors]:
                network.add_edge(first, chunks[j], weight=min(shared[j] * 0.5, 2.0))
    node_ids = list(network)
    if not node_ids:
        raise ValueError("Empty graph")
    matrix = sparse.csr_matrix(
        nx.to_scipy_sparse_array(network, nodelist=node_ids, weight="weight", dtype=np.float64)
    )
    mass = np.asarray(matrix.sum(axis=1)).ravel()
    matrix = sparse.diags(np.divide(1.0, mass, out=np.zeros_like(mass), where=mass != 0)) @ matrix
    return sparse.csr_matrix(matrix), node_ids


def validate_transition(matrix, node_ids):
    matrix = sparse.csr_matrix(matrix, dtype=np.float64)
    if matrix.shape != (len(node_ids), len(node_ids)) or not node_ids or len(set(node_ids)) != len(node_ids):
        raise ValueError("Transition/node order mismatch")
    mass = np.asarray(matrix.sum(axis=1)).ravel()
    if (
        not np.isfinite(matrix.data).all()
        or np.any(matrix.data < 0)
        or np.any((mass != 0) & (np.abs(mass - 1.0) > 1e-12))
    ):
        raise ValueError("Invalid row-stochastic transition")
    return matrix


def save_assets(directory, graph, transition, node_ids, *, provenance):
    """Create an asset directory; refuse to overwrite existing assets."""
    reject_labels(provenance)
    known = set(graph.chunks) | set(graph.entities) | set(graph.events)
    if not set(node_ids) <= known:
        raise ValueError("Frozen node order contains unknown nodes")
    if not set(graph.chunks) <= set(node_ids):
        raise ValueError("Frozen operator must include every graph chunk")
    matrix = validate_transition(transition, node_ids)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    graph.save(directory / "graph.json")
    write_json(directory / "node_ids.json", node_ids)
    sparse.save_npz(directory / "transition.npz", matrix)
    manifest = {
        "schema_version": 1,
        "provenance": provenance,
        "files": {
            name: sha256(directory / name) for name in ("graph.json", "node_ids.json", "transition.npz")
        },
    }
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_assets(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    reject_labels(manifest)
    for name in ("graph.json", "node_ids.json", "transition.npz"):
        if manifest["files"].get(name) != sha256(directory / name):
            raise ValueError(f"Asset hash mismatch: {name}")
    graph = Graph.load(directory / "graph.json")
    nodes = json.loads((directory / "node_ids.json").read_text())
    known = set(graph.chunks) | set(graph.entities) | set(graph.events)
    if not set(nodes) <= known:
        raise ValueError("Frozen node order contains unknown nodes")
    if not set(graph.chunks) <= set(nodes):
        raise ValueError("Frozen operator must include every graph chunk")
    matrix = validate_transition(sparse.load_npz(directory / "transition.npz"), nodes)
    return graph, matrix, nodes, manifest
