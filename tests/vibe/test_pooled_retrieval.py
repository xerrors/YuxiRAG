"""Small synthetic graph checks that require neither datasets nor model services."""
import numpy as np
import pytest
from scipy import sparse

from yuxirag import retrieval
from yuxirag.graph import Chunk, Graph


def zero_score(query, ids, texts):
    assert ids == sorted(ids)
    assert texts == ["passage " + node for node in ids]
    return dict.fromkeys(ids, 0.0)


@pytest.fixture
def passages():
    ids = [f"c{i:04d}" for i in reversed(range(5000))]
    return Graph({node: Chunk(node, "passage " + node) for node in ids}), ids


def test_pool_restarts_before_one_solve_and_score_complete_packets(passages, monkeypatch):
    graph, ids = passages
    nodes = ids + ["entity", "dangling"]
    # The entity reaches a passage outside the initial pool. The last node
    # has no outgoing edge, so averaging independently solved states is wrong.
    operator = sparse.eye(len(nodes), format="lil")
    operator[-2:, :] = 0
    operator[-2, ids.index("c0456")] = 1
    operator = operator.tocsr()
    positions = {"question": ids.index("c0100"), "A": -2, "B": -1}
    seed_queries = []

    def seed(q):
        seed_queries.append(q)
        p = np.zeros(len(nodes))
        if q == "question":
            p[positions[q]] = 0.6
            p[:4] = 0.1
        else:
            p[positions[q]] = 1
        return p

    solves = []
    strict = retrieval._strict_pagerank

    def solve(matrix, restart, **settings):
        assert matrix is operator
        solves.append(restart)
        return strict(matrix, restart, **settings)

    monkeypatch.setattr(retrieval, "_strict_pagerank", solve)
    packets = []

    def final_score(query, candidates, texts):
        packets.append((query, candidates))
        result = zero_score(query, candidates, texts)
        if query == "A":
            result["c0456"] = 0.9
        if query == "question":
            result["c0100"] = 0.6
        return result

    result = retrieval.retrieve(
        "question", graph=graph, transition=operator, node_ids=nodes, seed=seed,
        score=zero_score, selection_score=final_score, planner=lambda _: '{"subqueries":["A","B"]}',
    )
    meta = result.metadata
    assert seed_queries == ["question", "A", "B"]
    assert len(solves) == meta["PPR_passes"] == 2
    assert solves[1][[positions["question"], -2, -1]].tolist() == pytest.approx([0.3, 0.25, 0.25])
    assert "c0456" not in meta["initial_pool_ids"]
    assert meta["candidate_ids"][:2] == ["c0100", "c0456"]
    assert meta["candidate_scores"][:2] == pytest.approx([0.3 / 0.7875, 0.85 * 0.25 / 0.7875])
    assert meta["D"] == len(meta["candidate_ids"]) == len(meta["initial_pool_ids"]) == 5
    assert len(meta["score_requests"][0]["ids"]) == 60
    assert packets == [(q, sorted(meta["candidate_ids"])) for q in ("question", "A", "B")]
    # Max need relevance puts c0456 first. Averaging the needs would keep c0100 first.
    assert result.ids[:2] == ["c0456", "c0100"]
    assert result.scores[:2] == [0.75, 0.75]


@pytest.mark.parametrize("dataset", ["musique", "2wikimultihopqa", "hotpotqa", "nq_rear", "popqa"])
def test_ties_and_repeated_fallback_needs(passages, dataset):
    graph, ids = passages
    queries = []

    def seed(q):
        queries.append(q)
        return np.full(len(ids), 1 / len(ids))

    result = retrieval.retrieve(
        "q", graph=graph, node_ids=ids, transition=sparse.eye(len(ids), format="csr"),
        dataset=dataset, seed=seed, score=zero_score, planner=lambda _: "invalid",
    )
    meta = result.metadata
    assert queries == ["q", "q", "q"]
    assert meta["needs"] == ["q", "q"]
    assert [r["phase"] for r in meta["score_requests"]] == ["explore", "final_question"]
    assert meta["planning_evidence_ids"] == (ids if dataset == "hotpotqa" else sorted(ids))[:5]
    assert meta["candidate_ids"] == sorted(ids)[:meta["D"]]
    assert meta["final_ids"] == sorted(ids)[:5]


@pytest.mark.parametrize("bad", [None, np.nan, np.inf])
def test_reject_partial_or_nonfinite_final_scores(passages, bad):
    graph, ids = passages

    def invalid(query, candidates, texts):
        result = zero_score(query, candidates, texts)
        if bad is None:
            del result[candidates[-1]]
        else:
            result[candidates[-1]] = bad
        return result

    with pytest.raises(ValueError, match="every requested score"):
        retrieval.retrieve(
            "q", graph=graph, node_ids=ids, transition=sparse.eye(len(ids), format="csr"),
            seed=lambda q: np.full(len(ids), 1 / len(ids)), score=zero_score,
            selection_score=invalid, planner=lambda _: '{"subqueries":["A","B"]}',
        )
