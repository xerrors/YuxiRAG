"""Entity-clue feedback with a shared passage budget and final rank fusion."""

from __future__ import annotations

import re

import math

from fractions import Fraction

from collections import defaultdict, Counter

from collections.abc import Callable

from dataclasses import dataclass

from typing import Any

import numpy as np

from scipy import sparse

from .ppr import _strict_pagerank

from .budget import shared_maxppr_budget_details

SOLVER = {'alpha': 0.85, 'max_iter': 1000, 'residual_tol': 1e-12}

def source_index(graph):
    sources = defaultdict(set)
    for node, entity in graph.entities.items():
        for chunk in entity.source_chunks:
            sources[chunk].add(node)
    for relation in graph.relations:
        if relation.source_chunk:
            for node in [relation.head, relation.tail]:
                if node in graph.entities:
                    sources[relation.source_chunk].add(node)
    return sources

def occurrences(name, text):
    return list(re.finditer('(?<!\\w)' + re.escape(name) + '(?!\\w)', text, flags=re.IGNORECASE))

def choose_clues(graph, sources, nodes, x0, question, q0_ids):
    positions = {node: i for i, node in enumerate(nodes)}
    e0 = [{'chunk_id': node, 'rank': rank, 'text': graph.chunks[node].text[:1200]} for rank, node in enumerate(q0_ids[:5], 1)]
    found = defaultdict(list)
    exclusions = []
    for evidence in e0:
        for node in sorted(sources.get(evidence['chunk_id'], set())):
            if node not in positions or not np.isfinite(x0[positions[node]]) or x0[positions[node]] <= 0:
                exclusions.append({'node_id': node, 'chunk_id': evidence['chunk_id'], 'reason': 'absent_or_nonpositive_x0'})
                continue
            entity = graph.entities[node]
            names = sorted({name.strip() for name in [entity.name, *entity.aliases] if isinstance(name, str) and name.strip()})
            if any((occurrences(name, question) for name in names)):
                exclusions.append({'node_id': node, 'chunk_id': evidence['chunk_id'], 'reason': 'alias_in_original_question'})
                continue
            matches = []
            for name in names:
                for match in occurrences(name, evidence['text']):
                    surface = match.group()
                    valid = 3 <= len(surface) <= 64 and any((c.isalpha() for c in surface))
                    matches.append({'start': match.start(), 'end': match.end(), 'surface': surface, 'matched_alias': name, 'valid_query_surface': valid})
            if not matches:
                exclusions.append({'node_id': node, 'chunk_id': evidence['chunk_id'], 'reason': 'no_literal_alias_occurrence'})
                continue
            found[node].extend(({**match, 'chunk_id': evidence['chunk_id'], 'source_rank': evidence['rank']} for match in matches))
    eligible = []
    for node in sorted(found, key=lambda node: (-float(x0[positions[node]]), node)):
        observed = sorted(found[node], key=lambda item: (item['source_rank'], item['start'], -len(item['surface']), item['matched_alias']))
        valid = [item for item in observed if item['valid_query_surface']]
        if not valid:
            exclusions.append({'node_id': node, 'reason': 'no_valid_literal_short_surface'})
            continue
        eligible.append({'node_id': node, 'x0_mass': float(x0[positions[node]]), 'surface': valid[0]['surface'], 'source_ids': sorted({item['chunk_id'] for item in observed}), 'occurrences': observed})
    selected = []
    seen = set()
    for item in eligible:
        normalized = ' '.join(item['surface'].casefold().split())
        if normalized in seen:
            exclusions.append({'node_id': item['node_id'], 'reason': 'duplicate_observed_surface'})
            continue
        seen.add(normalized)
        selected.append({**item, 'query': question + '\nRetrieved entity clue: ' + item['surface']})
        if len(selected) == 2:
            break
    return {'E0': e0, 'clues': selected, 'eligible_entities': eligible, 'exclusions': exclusions, 'K': len(selected), 'graph_and_literal_provenance': True}

def semantic_groups(graph, sources, nodes, x0, parent):
    positions = {node: i for i, node in enumerate(nodes)}
    groups = []
    for clue in parent['binding']['clues']:
        scores = parent['score_tensor'][clue['query']]
        assert set(scores) == set(parent['score_candidate_ids']) - set(clue['source_ids'])
        assert np.isfinite(list(scores.values())).all()
        selected = sorted(scores, key=lambda chunk: (-scores[chunk], chunk))[:5]
        assert len(selected) == min(5, len(scores))
        members = {clue['node_id']: [{'reason': 'original_frozen_literal_anchor', 'source_ids': clue['source_ids']}]}
        assert x0[positions[clue['node_id']]] > 0
        for rank, chunk in enumerate(selected, 1):
            text = graph.chunks[chunk].text[:1200]
            for node in sorted(sources.get(chunk, set())):
                if node not in positions or x0[positions[node]] <= 0:
                    continue
                entity = graph.entities[node]
                names = sorted({name.strip() for name in [entity.name, *entity.aliases] if isinstance(name, str) and name.strip()})
                matches = []
                for name in names:
                    for match in re.finditer('(?<!\\w)' + re.escape(name) + '(?!\\w)', text, flags=re.IGNORECASE):
                        matches.append({'alias': name, 'start': match.start(), 'end': match.end(), 'surface': match.group()})
                if matches:
                    members.setdefault(node, []).append({'reason': 'semantic_top5_literal_source', 'chunk_id': chunk, 'rank': rank, 'matches': matches})
        groups.append({'clue': clue, 'semantic_top5': [{'chunk_id': chunk, 'score': scores[chunk], 'rank': rank, 'prefix_characters': 1200} for rank, chunk in enumerate(selected, 1)], 'members': sorted(members), 'provenance': members,
                       'semantic_available_count': len(scores), 'semantic_selected_count': len(selected),
                       'semantic_fewer_than_five': len(selected) < 5})
    counts = Counter((node for group in groups for node in group['members']))
    total = float(sum((x0[positions[node]] for node in sorted(counts))))
    if groups:
        assert np.isfinite(total) and total > 0
    for group in groups:
        group['allocations'] = [float(x0[positions[node]] / counts[node]) for node in group['members']]
        group['allocated_mass'] = float(sum(group['allocations']))
        group['weight'] = group['allocated_mass'] / total
        group['restart_weights'] = [value / group['allocated_mass'] for value in group['allocations']]
    return (groups, {'union_mass': total, 'union_entities': [{'node_id': node, 'x0_mass': float(x0[positions[node]]), 'membership_count': counts[node]} for node in sorted(counts)], 'group_count': len(groups), 'group_sizes': [len(group['members']) for group in groups], 'overlap_entities': sum((count > 1 for count in counts.values()))})

def restarts(groups, nodes):
    positions = {node: i for i, node in enumerate(nodes)}
    channels = []
    for group in groups:
        c = np.zeros(len(nodes), dtype=np.float64)
        for node, value in zip(group['members'], group['restart_weights'], strict=True):
            c[positions[node]] = value
        assert np.isfinite(c).all() and np.all(c >= 0) and (abs(float(c.sum()) - 1) < 1e-12)
        channels.append(c)
    pooled = sum((group['weight'] * c for group, c in zip(groups, channels, strict=True)), start=np.zeros(len(nodes), dtype=np.float64))
    return (channels, pooled)

@dataclass
class FastPooledResult:
    ids: list[str]
    scores: list[float]
    q0_ids: list[str]
    q0_scores: list[float]
    metadata: dict[str, Any]
    arrays: dict[str, np.ndarray]

def _rank(vector, chunks, positions, budget):
    scores = np.asarray([vector[positions[node]] for node in chunks], dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite Fast readout')
    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), chunks[i]))[:budget]
    return ([chunks[i] for i in order], [float(scores[i]) for i in order])

def retrieve_fast_pooled(question: str, *, graph, node_ids: list[str], transition, x0: np.ndarray, score: Callable[[str, list[str], list[str]], dict[str, float]], sources=None, solve: Callable | None=None, candidate_budget: int, budget_metadata: dict | None=None) -> FastPooledResult:
    """Consume one complete initial PPR state and propagate one pooled restart.

    ``x0`` and ``transition`` must come from the same frozen graph/operator.
    Optional solve is an externally owned exact-cache/audit adapter with the
    same numerical contract; no model, graph, config or credential is loaded.
    """
    x0 = np.asarray(x0)
    if x0.dtype != np.float64 or x0.shape != (len(node_ids),) or (not np.isfinite(x0).all()) or np.any(x0 < 0) or (abs(float(x0.sum()) - 1) > 1e-10):
        raise ValueError('Fast requires a complete normalized float64 initial PPR state')
    transition = sparse.csr_array(transition, dtype=np.float64, copy=False)
    if transition.shape != (len(node_ids), len(node_ids)):
        raise ValueError('Fast initial state/operator dimensions differ')
    positions = {node: i for i, node in enumerate(node_ids)}
    if len(positions) != len(node_ids):
        raise ValueError('Duplicate Fast node IDs')
    chunks = [node for node in node_ids if node in graph.chunks]
    if isinstance(candidate_budget, bool) or not isinstance(candidate_budget, int) or not 5 <= candidate_budget <= len(chunks):
        raise ValueError('Fast candidate budget must be between five and the full passage count')
    qids, qscores = _rank(x0, chunks, positions, candidate_budget)
    sources = source_index(graph) if sources is None else sources
    binding = choose_clues(graph, sources, node_ids, x0, question, qids)
    tensor = {}
    request_audit = []
    empty_score_skips = []
    for clue in binding['clues']:
        ids = sorted(set(qids) - set(clue['source_ids']))
        values = score(clue['query'], ids, [graph.chunks[node].text for node in ids]) if ids else {}
        if set(values) != set(ids) or not np.isfinite(list(values.values())).all():
            raise ValueError('Fast scorer must return every finite actual source-unmasked score')
        tensor[clue['query']] = {node: float(values[node]) for node in ids}
        if ids:
            request_audit.append({'query': clue['query'], 'ids': ids, 'scores': tensor[clue['query']]})
        else:
            empty_score_skips.append({'query': clue['query'], 'reason': 'all initial candidates source-masked'})
    parent = {'binding': binding, 'score_candidate_ids': sorted(qids), 'score_tensor': tensor}
    groups, audit = semantic_groups(graph, sources, node_ids, x0, parent)
    channels, pooled = restarts(groups, node_ids)
    union = np.zeros(len(node_ids), dtype=np.float64)
    for entity in audit['union_entities']:
        union[positions[entity['node_id']]] = entity['x0_mass'] / audit['union_mass']
    difference = float(np.max(np.abs(pooled - union)))
    if difference >= 1e-14:
        raise ValueError('Fast pooled seed fails complete union-mass audit')
    if groups:
        state, solver = _strict_pagerank(transition, pooled, **SOLVER) if solve is None else solve(transition, pooled, **SOLVER)
        if state.dtype != np.float64 or state.shape != x0.shape or (not np.isfinite(state).all()) or np.any(state < 0) or (abs(float(state.sum()) - 1) > 1e-10):
            raise ValueError('Invalid Fast second PPR state')
        combined = 0.5 * x0 + 0.5 * state
        ids, scores = _rank(combined, chunks, positions, candidate_budget)
    else:
        state = np.zeros_like(x0)
        combined = x0.copy()
        solver = None
        ids, scores = (qids, qscores)
    metadata = {'method_id': 'fast-acquisition', 'binding': binding, 'groups': groups, 'seed_audit': audit, 'union_seed_maxabs_difference': difference, 'score_requests': request_audit, 'solver': solver, 'feedback_PPR_passes': int(bool(groups)), 'generation_calls': 0, 'final_reranker_calls': 0, 'candidate_budget': candidate_budget, 'final_budget': 5}
    if budget_metadata is not None:
        metadata.update(budget_metadata)
        metadata['empty_seed_score_skips'] = empty_score_skips
    return FastPooledResult(ids, scores, qids, qscores, metadata, {'x0': x0, 'pooled_restart': pooled, 'simplified_union_restart': union, 'pooled_state': state, 'combined': combined})

def rank_fast_shared_clue(native_ids, q0_scores, clue_scores):
    """Fuse native Fast and same-clue relevance ranks with exact equal RRF0."""
    if len(native_ids) < 5 or len(set(native_ids)) != len(native_ids):
        raise ValueError('Fast final selection requires at least five unique native candidates')
    if set(q0_scores) != set(native_ids) or any(set(scores) != set(native_ids) for scores in clue_scores):
        raise ValueError('Fast final selection requires complete identical candidate requests')
    if not all(math.isfinite(value) for scores in [q0_scores, *clue_scores] for value in scores.values()):
        raise ValueError('Nonfinite Fast final relevance score')
    relevance = {node: (0.5 * q0_scores[node] + 0.5 * max(scores[node] for scores in clue_scores)
                        if clue_scores else q0_scores[node]) for node in native_ids}
    graph_rank = {node: rank for rank, node in enumerate(native_ids, 1)}
    relevance_order = sorted(native_ids, key=lambda node: (-relevance[node], graph_rank[node]))
    text_rank = {node: rank for rank, node in enumerate(relevance_order, 1)}
    credit = {node: Fraction(1, 2 * graph_rank[node]) + Fraction(1, 2 * text_rank[node])
              for node in native_ids}
    order = sorted(native_ids, key=lambda node: (-credit[node], text_rank[node], graph_rank[node], node))
    return {'ids': order, 'scores': [float(credit[node]) for node in order],
            'rank_details': {node: {'graph_rank': graph_rank[node], 'text_rank': text_rank[node],
                                   'mixed_relevance': relevance[node],
                                   'rrf_fraction': [credit[node].numerator, credit[node].denominator]}
                             for node in native_ids}}

def select_fast_shared_clue(question, *, native, texts, score):
    """Apply the same acquisition clues to complete native-pool final selection.

    Every score callback receives one complete candidate request. Seed-stage
    source masks/scores remain separate. Models and chunk texts are caller-owned.
    """
    if native.metadata['method_id'] != 'fast-acquisition':
        raise ValueError('Shared-clue Fast requires pooled acquisition')
    budget = native.metadata['candidate_budget']
    if len(native.ids) != budget or len(set(native.ids)) != budget or len(native.scores) != budget or budget < 5:
        raise ValueError('Shared-clue Fast requires the complete native candidate pool')
    if not all(math.isfinite(value) and value >= 0 for value in native.scores):
        raise ValueError('Shared-clue Fast requires finite nonnegative native graph scores')
    if list(zip(native.ids, native.scores)) != sorted(zip(native.ids, native.scores), key=lambda item: (-item[1], item[0])):
        raise ValueError('Shared-clue Fast native order must be graph-score/ID order')
    clues = native.metadata['binding']['clues']
    if len(clues) != native.metadata['binding']['K'] or len(clues) > 2:
        raise ValueError('Shared-clue Fast requires the exact acquisition clue binding')
    if any(clue['query'] != question + '\nRetrieved entity clue: ' + clue['surface'] for clue in clues):
        raise ValueError('Shared-clue Fast final queries must match the acquisition queries')
    metadata = {**native.metadata, 'method_id': 'yuxirag-fast',
                'acquisition_method_id': native.metadata['method_id'], 'native_candidate_ids': list(native.ids),
                'native_candidate_scores': list(native.scores), 'final_score_requests': [],
                'final_rank_details': {}, 'seed_reranker_calls': len(native.metadata['score_requests']),
                'final_reranker_calls': 0, 'final_selector': 'same-clue-equal-rrf0-rank1',
                'final_score_domain': 'native graph score forK0; otherwise exactRRF0 credit',
                'final_relevance_policy': '.5q0+.5max(same acquisition clue); no final source mask',
                'K0': 'exact native Fast order/scores; no final model request'}
    ids, scores = list(native.ids), list(native.scores)
    if clues:
        score_ids = sorted(native.ids)
        documents = [texts[node] for node in score_ids]
        if not all(isinstance(text, str) and text for text in documents):
            raise ValueError('Shared-clue Fast requires every full candidate text')
        tensor = []
        for query in [question, *(clue['query'] for clue in clues)]:
            values = score(query, score_ids, documents)
            if set(values) != set(score_ids) or not all(math.isfinite(value) for value in values.values()):
                raise ValueError('Shared-clue Fast requires every actual finite final score')
            values = {node: float(values[node]) for node in score_ids}
            tensor.append(values)
            metadata['final_score_requests'].append({'query': query, 'ids': list(score_ids), 'scores': values})
        ranking = rank_fast_shared_clue(native.ids, tensor[0], tensor[1:])
        ids, scores = ranking['ids'], ranking['scores']
        metadata['final_rank_details'] = ranking['rank_details']
        metadata['final_reranker_calls'] = len(tensor)
    metadata['logical_bge_calls'] = metadata['seed_reranker_calls'] + metadata['final_reranker_calls']
    metadata['final_candidate_ids'] = list(ids)
    metadata['final_candidate_scores'] = list(scores)
    metadata['initial_ppr_candidate_ids'] = list(native.q0_ids)
    metadata['initial_ppr_candidate_scores'] = list(native.q0_scores)
    return FastPooledResult(ids, scores, list(native.q0_ids), list(native.q0_scores), metadata, native.arrays)

def _shared_budget(graph, node_ids, x0, config=None):
    """Freeze one D from raw initial passage PPR for both Fast stages."""
    positions = {node: i for i, node in enumerate(node_ids)}
    if set(graph.chunks) - positions.keys():
        raise ValueError('Shared Fast budget requires every graph passage in the initial state')
    maximum = max(float(x0[positions[node]]) for node in graph.chunks)
    parameters = {name: getattr(config, 'shared_d_' + name, default)
                  for name, default in [('a', '0.003'), ('b', '0.000002'), ('r_min', '0.001'), ('r_max', '0.002')]}
    details = shared_maxppr_budget_details(maximum, len(graph.chunks), **parameters)
    budget = details['D']
    return {'budget_rule': details['version'], 'initial_raw_max_ppr': maximum,
            'passage_count': len(graph.chunks), 'Explore_budget': budget,
            'GroupRank_budget': budget, 'shared_d_parameters': parameters,
            'shared_d_details': details}

def retrieve_fast_shared_clue(question, *, graph, node_ids, transition, x0, score, sources=None, solve=None, config=None):
    """Pooled feedback and same-clue final RRF0, with one shared MaxPPR D."""
    budget = _shared_budget(graph, node_ids, x0, config)
    native = retrieve_fast_pooled(question, graph=graph, node_ids=node_ids, transition=transition,
                                  x0=x0, score=score, sources=sources, solve=solve,
                                  candidate_budget=budget['Explore_budget'], budget_metadata=budget)
    return select_fast_shared_clue(question, native=native,
                                  texts={node: graph.chunks[node].text for node in native.ids}, score=score)
