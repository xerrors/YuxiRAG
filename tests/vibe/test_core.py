import numpy as np
import pytest
from scipy import sparse

from yuxirag.budget import shared_maxppr_budget
from yuxirag.extraction import build_graph, identifier
from yuxirag.graph import Graph, Chunk, Entity, build_transition, save_assets, load_assets
from yuxirag.ppr import _strict_pagerank
from yuxirag.planning import parse_plan
from yuxirag.retrieval import retrieve
from yuxirag.fast import retrieve_fast_shared_clue
from yuxirag.ranking import fuse_graph_relevance_ranks
from yuxirag.evaluation import answer_metrics


def test_budget_fraction_and_half_up():
    assert shared_maxppr_budget(0.05, 10000) == 20
    assert shared_maxppr_budget(0.075, 10000) == 15
    assert shared_maxppr_budget(0.1, 10000) == 10
    assert shared_maxppr_budget(0, 5250) == 11
    with pytest.raises(ValueError):
        shared_maxppr_budget(float('nan'), 10000)


def test_graph_merge_order_and_roundtrip(tmp_path):
    records = [
        {'text': 'First body', 'extractions': {'entity_relation': [{'Head': 'Alice', 'Relation': 'knows', 'Tail': 'Bob'}]}},
        {'text': 'Second body', 'extractions': {'entity_relation': [{'Head': 'ALICE', 'Relation': 'knows', 'Tail': 'Bob'}]}},
        {'text': 'First body', 'extractions': {}},
    ]
    graph = build_graph(records)
    assert [c.text for c in graph.chunks.values()] == ['First body', 'Second body']
    assert len(graph.entities) == 2
    assert len(graph.entities[identifier('Alice', 'ent_')].source_chunks) == 2
    assert sum(r.relation_type == 'entity_relation' for r in graph.relations) == 1
    transition, nodes = build_transition(graph)
    save_assets(tmp_path / 'assets', graph, transition, nodes, provenance={})
    loaded, matrix, order, _ = load_assets(tmp_path / 'assets')
    assert list(loaded.chunks) == list(graph.chunks) and order == nodes
    assert np.array_equal(matrix.toarray(), transition.toarray())


def test_dangling_ppr_fixed_point():
    transition = sparse.csr_matrix([[0.0, 1.0], [0.0, 0.0]])
    state, report = _strict_pagerank(transition, np.array([1.0, 0.0]), alpha=0.85, max_iter=1000, residual_tol=1e-12)
    assert state == pytest.approx([1 / 1.85, 0.85 / 1.85], abs=1e-11)
    assert report['fixed_point_residual_l1'] <= 1e-12


def test_rrf_ties_prefer_relevance_order():
    order, scores = fuse_graph_relevance_ranks(['a', 'b'], {'a': 0, 'b': 1})
    assert order == ['b', 'a'] and scores == [0.75, 0.75]


def test_full_pipeline_keeps_shared_budget_and_acquires_new_candidates():
    ids = [f'c{i:05d}' for i in range(5000)]
    graph = Graph({node: Chunk(node, 'Text ' + node) for node in ids})
    transition = sparse.eye(len(ids), format='csr')
    x0 = np.full(len(ids), 1 / len(ids), dtype=np.float64)

    def seed(query):
        vector = np.zeros(len(ids))
        vector[300 if query == 'need A' else 400] = 1
        return vector

    def score(query, candidates, texts):
        return {node: -float(node[1:]) for node in candidates}

    result = retrieve('question', graph=graph, node_ids=ids, transition=transition, seed=seed, score=score,
                      planner=lambda _: '{"subqueries":["need A","need B"]}', x0=x0)
    assert result.metadata['D'] == 10
    assert len(result.metadata['initial_pool_ids']) == len(result.metadata['candidate_ids']) == 10
    assert set(result.metadata['planning_evidence_ids']) <= set(result.metadata['initial_pool_ids'])
    assert {'c00300', 'c00400'} <= set(result.metadata['candidate_ids'])
    assert len(result.ids[:5]) == 5


@pytest.mark.parametrize('has_clue', [False, True])
def test_fast_shared_budget_and_no_clue_fallback(has_clue):
    ids = [f'c{i:05d}' for i in range(5000)]
    graph = Graph({node: Chunk(node, 'Person Alpha appears here.' if node == ids[0] else 'Other passage.') for node in ids})
    nodes = list(ids)
    if has_clue:
        graph.entities['entity'] = Entity('entity', 'Person Alpha', source_chunks=[ids[0]])
        nodes.append('entity')
    state = np.full(len(nodes), 1 / len(nodes))
    calls = []

    def score(query, candidates, texts):
        calls.append((query, list(candidates)))
        return {node: -float(node[1:]) for node in candidates}

    result = retrieve_fast_shared_clue('Who appears?', graph=graph, node_ids=nodes,
                                     transition=sparse.eye(len(nodes), format='csr'), x0=state, score=score)
    assert result.metadata['Explore_budget'] == result.metadata['GroupRank_budget'] == 10
    assert len(result.ids) == 10
    if has_clue:
        assert result.metadata['binding']['K'] == 1 and len(calls) == 3
        assert ids[0] not in calls[0][1] and len(calls[1][1]) == 10
    else:
        assert not calls and result.ids[:5] == ids[:5]


def test_plan_fallback_and_answer_scoring():
    assert parse_plan('malformed JSON', 'question') == ['question', 'question']
    assert answer_metrics('Answer: The Eiffel Tower', ['Eiffel Tower']) == {'em': 1.0, 'f1': 1.0}
    assert answer_metrics('', ['answer'], success=False) == {'em': 0.0, 'f1': 0.0}
