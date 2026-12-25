"""Explore then rank passages with one pooled restart and graph/text RRF."""
from dataclasses import dataclass

import numpy as np

from .budget import shared_maxppr_budget_details
from .planning import planning_messages, parse_plan
from .ppr import _strict_pagerank
from .ranking import fuse_graph_relevance_ranks

SOLVER = dict(alpha=0.85, max_iter=1000, residual_tol=1e-12)


@dataclass
class RetrievalResult:
    ids: list[str]
    scores: list[float]
    metadata: dict


def _restart(values, size, *, normalize):
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (size,) or np.any(vector < 0):
        raise ValueError("Expected one nonnegative restart weight per graph node")
    mass = vector.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Restart weights need finite positive mass")
    if normalize:
        return vector / mass
    if abs(mass - 1) > 1e-10:
        raise ValueError("Native need restarts must already be normalized")
    return vector


def initial_state(question, transition, seed):
    """Solve the original question alone, also used by Fast."""
    restart = _restart(seed(question), transition.shape[0], normalize=True)
    return _strict_pagerank(transition, restart, **SOLVER)


def retrieve(question, *, graph, node_ids, transition, seed, score, planner,
             dataset=None, selection_score=None, x0=None):
    """Run Full. Both scoring callbacks receive (query, sorted ids, full texts).

    The seed callback returns a normalized vector in graph order. An optional
    cached x0 must be the initial PPR state for this same question and graph.
    """
    positions = {node: i for i, node in enumerate(node_ids)}
    chunks = [node for node in node_ids if node in graph.chunks]
    if set(chunks) != set(graph.chunks) or len(positions) != len(node_ids) or not chunks:
        raise ValueError("The operator must contain every passage exactly once")

    p0 = _restart(seed(question), len(node_ids), normalize=True)
    initial_reused = x0 is not None
    if x0 is None:
        x0, _ = _strict_pagerank(transition, p0, **SOLVER)
    x0 = np.asarray(x0, dtype=np.float64)
    if (x0.shape != (len(node_ids),) or not np.isfinite(x0).all()
            or np.any(x0 < 0) or abs(x0.sum() - 1) > 1e-10):
        raise ValueError("Invalid initial PPR state")
    original = {node: float(x0[positions[node]]) for node in chunks}
    details = shared_maxppr_budget_details(max(original.values()), len(chunks))
    budget = details["D"]
    if not 5 <= budget <= len(chunks):
        raise ValueError("The paper's fractional budget must yield at least five passages")
    hotpot = dataset == "hotpotqa"
    if hotpot:
        initial_order = sorted(chunks, key=lambda node: -original[node])
    else:
        initial_order = sorted(chunks, key=lambda node: (-original[node], node))
    requests = []

    def scoring(scorer, query, candidates, phase):
        ids = sorted(candidates)
        values = scorer(query, ids, [graph.chunks[node].text for node in ids])
        if set(values) != set(ids) or not np.isfinite(list(values.values())).all():
            raise ValueError("The relevance scorer must return every requested score")
        values = {node: float(values[node]) for node in ids}
        requests.append({"phase": phase, "query": query, "ids": ids, "scores": values})
        return values

    initial_scores = scoring(score, question, initial_order[:max(60, budget)], "explore")
    initial_pool = initial_order[:budget]
    evidence = sorted(initial_pool, key=lambda node: -initial_scores[node])[:5]
    messages = planning_messages(question, [{"text": graph.chunks[n].text} for n in evidence])
    response = planner(messages)
    needs = parse_plan(response, question)

    # Pool across all nodes before the second solve. A repeated fallback need
    # still contributes its share. Dangling mass returns to this pooled vector.
    restarts = (_restart(seed(q), len(node_ids), normalize=hotpot) for q in needs)
    pooled = 0.5 * p0 + 0.5 * (sum(restarts) / len(needs))
    state, _ = _strict_pagerank(transition, pooled, **SOLVER)
    graph_scores = {node: float(state[positions[node]]) for node in chunks}
    candidates = sorted(chunks, key=lambda node: (-graph_scores[node], node))[:budget]

    # Score a complete packet for each distinct query on the same final pool.
    final_scorer = score if selection_score is None else selection_score
    by_query = {
        q: scoring(final_scorer, q, candidates, "final_question" if q == question else "final_need")
        for q in dict.fromkeys([question, *needs])
    }
    relevance = {
        node: 0.5 * by_query[question][node] + 0.5 * max(by_query[q][node] for q in needs)
        for node in candidates
    }
    ordered, credits = fuse_graph_relevance_ranks(candidates, relevance)
    return RetrievalResult(ordered, credits, {
        "method_version": "FULL_POOLED_D_RRF0",
        "method_tag": "full-pooled-ppr-shared-d-bge-max-rrf0-v1",
        "PPR_passes": 2, "initial_state_reused": initial_reused,
        "initial_PPR_ties": "native" if hotpot else "id",
        "need_restart_normalization": "numpy_l1" if hotpot else "native",
        "D": budget, "budget": details, "initial_pool_ids": initial_pool,
        "planning_evidence_ids": evidence, "needs": needs, "planning_response": response,
        "candidate_ids": candidates, "candidate_scores": [graph_scores[n] for n in candidates],
        "final_ids": ordered[:5], "final_scores": credits[:5], "score_requests": requests,
    })
