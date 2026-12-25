"""Run a synthetic two-hop query with local, deterministic model substitutes."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from yuxirag.evaluation import answer_metrics, retrieval_metrics
from yuxirag.extraction import build_graph
from yuxirag.graph import build_transition, save_assets
from yuxirag.index import build_embedding_index
from yuxirag.retrieval import retrieve
from yuxirag.seeds import SeedBuilder


# Each triple stands in for the output of a corpus extraction model.
FACTS = [
    ("Mira Vale", "designed", "Saffron Station"),
    ("Saffron Station", "is in", "Port Azure"),
    ("Mira Vale", "founded", "Coral Studio"),
    ("Coral Studio", "is in", "Lakehaven"),
    ("Pearl Station", "is in", "Emberton"),
    ("Mira Vale", "restored", "Dawn Clock"),
    ("Saffron Station", "opened in", "1964"),
    ("Dawn Clock", "is in", "Riverton"),
]
QUESTION = "Which city is home to the station designed by Mira Vale?"


def corpus():
    for head, relation, tail in FACTS:
        triple = {"Head": head, "Relation": relation, "Tail": tail}
        yield {
            "text": f"{head} {relation} {tail}.",
            "extractions": {"entity_relation": [triple]},
        }
    # Keep the fractional budget unchanged. At 5,000 passages D is at least five.
    for number in range(5000 - len(FACTS)):
        yield {"text": f"Weather bulletin {number}.", "extractions": {}}


def terms(text):
    return set(re.findall(r"[a-z]+", text.lower())) - {"in", "to", "by", "is", "the"}


class WordEncoder:
    """A binary bag-of-words encoder built from the toy corpus only."""

    def __init__(self, graph):
        self.vocabulary = sorted({word for chunk in graph.chunks.values() for word in terms(chunk.text)})

    def encode(self, texts):
        rows = []
        for text in texts:
            words = terms(text)
            rows.append([token in words for token in self.vocabulary])
        return np.asarray(rows, dtype=np.float64)


def score(query, ids, texts):
    words = terms(query)
    return {node: len(words & terms(text)) for node, text in zip(ids, texts, strict=True)}


def station_in(text):
    match = re.search(r"Mira Vale designed (\w+ Station)\.", text)
    return match.group(1) if match else None


def plan(messages):
    # Read the bridge entity from the passages in the actual Explore prompt.
    station = station_in(messages[-1]["content"])
    if not station:
        return json.dumps({"subqueries": []})
    return json.dumps({"subqueries": [
        "Which station did Mira Vale design?",
        f"Which city is {station} in?",
    ]})


def read_answer(passages):
    context = "\n".join(passages)
    station = station_in(context)
    if station:
        city = re.search(rf"^{re.escape(station)} is in ([^.]+)\.", context, re.MULTILINE)
        if city:
            return city.group(1)
    return "INSUFFICIENT_EVIDENCE"


def run():
    graph = build_graph(corpus())
    transition, nodes = build_transition(graph)
    encoder = WordEncoder(graph)
    with TemporaryDirectory() as tmp:
        manifest = save_assets(Path(tmp) / "graph", graph, transition, nodes, provenance={"synthetic": True})
    index = build_embedding_index(graph, nodes, encoder, provenance={
        "graph_sha256": manifest["files"]["graph.json"],
        "embedding_model": "synthetic-word-presence",
    })
    result = retrieve(
        QUESTION, graph=graph, node_ids=nodes, transition=transition,
        seed=SeedBuilder(graph, nodes, index, encoder), score=score, planner=plan,
    )
    trace = result.metadata
    passages = [graph.chunks[node].text for node in result.ids[:5]]
    answer = read_answer(passages)

    # Evaluation labels enter only after retrieval and reading have finished.
    supports = ["Mira Vale designed Saffron Station.", "Saffron Station is in Port Azure."]
    return {
        "synthetic": True,
        "question": QUESTION,
        "passages": len(graph.chunks),
        "method": trace["method_version"],
        "ppr_passes": trace["PPR_passes"],
        "candidate_budget": trace["D"],
        "planning_evidence": [graph.chunks[node].text for node in trace["planning_evidence_ids"]],
        "subqueries": trace["needs"],
        "top_five": passages,
        "answer": answer,
        "retrieval_at_five": retrieval_metrics(passages, supports),
        "qa": answer_metrics(answer, ["Port Azure"]),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
