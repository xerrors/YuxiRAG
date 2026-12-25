"""Small synthetic checks. No credentials, network, or downloaded weights required."""
import json
import sys

import numpy as np
import pytest

from yuxirag import cli
from yuxirag.clients import Models
from yuxirag.evaluation import answers, supports
from yuxirag.extraction import identifier
from yuxirag.graph import Chunk, Entity, Event, Graph, build_transition
from yuxirag.index import entity_prefix


def test_three_multihop_evidence_rules():
    music = {'paragraphs': [{'title': 'A', 'paragraph_text': 'alpha', 'is_supporting': True},
                            {'title': 'B', 'paragraph_text': 'beta', 'is_supporting': False}]}
    assert supports(music, 'musique') == ['A\nalpha']
    row = {'context': [['A', ['alpha', 'beta']], ['B', ['alphabeta']]],
           'supporting_facts': [['A', 0], ['A', 1], ['B', 0]]}
    assert supports(row, '2wikimultihopqa') == ['A\nalpha beta', 'B\nalphabeta']
    corpus = {('A', 'alphabeta'), ('B', 'alphabeta')}
    assert supports(row, 'hotpotqa', corpus) == ['alphabeta']
    with pytest.raises(ValueError, match='match the corpus'):
        supports(row, 'hotpotqa', {('A', 'alphabeta')})
    with pytest.raises(ValueError, match='sentence index'):
        supports({**row, 'supporting_facts': [['B', 1]]}, 'hotpotqa', corpus)


@pytest.mark.parametrize('dataset', ['nq_rear', 'popqa'])
def test_factoid_aliases_and_native_supports(dataset):
    row = {'obj': 'bad alias', 'o_wiki_title': 'unused', 'possible_answers': '["a", "b", "a"]',
           'reference': ['x', 'y']}
    row['contexts' if dataset == 'nq_rear' else 'paragraphs'] = [
        {'title': title, 'text': 'same body', 'is_supporting': True} for title in ['T1', 'T2']]
    assert answers(row, dataset) == (['a', 'b'] if dataset == 'popqa' else ['x', 'y'])
    assert supports(row, dataset, {('T1', 'same body'), ('T2', 'same body')}) == ['same body']
    with pytest.raises(ValueError):
        supports(row, dataset, {('T1', 'same body')})


def test_ordered_reader_and_failed_rows(tmp_path, monkeypatch):
    models = tmp_path / 'models.json'
    monkeypatch.setenv('READER_TEST_TOKEN', 'mock')
    models.write_text(json.dumps({'reader': {
        'model': 'reader-test', 'base_url': 'https://reader.invalid/v1', 'api_key_env': 'READER_TEST_TOKEN',
    }}))
    rows = [{'id': '1', 'question': 'Q?', 'ids': list('abcde'), 'texts': list('ABCDE'), 'success': True},
            {'id': '2', 'question': 'Q2?', 'ids': [], 'texts': [], 'success': False}]
    retrieval = tmp_path / 'retrieval.json'
    retrieval.write_text(json.dumps(rows))
    calls = []

    def request(self, role, payload, endpoint):
        calls.append((role, payload))
        return {'model': 'reader-test', 'choices': [{'message': {'role': 'assistant', 'content': 'Yes'},
                                                    'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 30, 'completion_tokens': 1, 'total_tokens': 31}}

    monkeypatch.setattr(Models, 'request', request)
    out = tmp_path / 'predictions.jsonl'
    monkeypatch.setattr(sys, 'argv', ['yuxirag', 'answer', '--retrieval', str(retrieval),
                                      '--models', str(models), '--output', str(out)])
    cli.main()
    assert [x['qa_success'] for x in cli.read(out)] == [True, False]
    assert len(calls) == 1
    role, body = calls[0]
    assert role == 'reader'
    assert body['max_tokens'] == 4096 and body['temperature'] == 0
    assert body['reasoning_effort'] == 'low' and not body['stream']
    assert body['messages'][0]['content'] == cli.READER_SYSTEM
    assert body['messages'][1]['content'] == (
        'Passages (ranked):\n[1] A\n\n[2] B\n\n[3] C\n\n[4] D\n\n[5] E\n\nQuestion: Q?\n\nAnswer:')


def test_truncated_answers_are_invalid(monkeypatch, tmp_path):
    models = Models({'reader': {'model': 'fake'}}, tmp_path / 'requests.jsonl')
    monkeypatch.setattr(models, 'request', lambda *args: {
        'model': 'fake', 'choices': [{'finish_reason': 'length',
                                    'message': {'role': 'assistant', 'content': 'cut off'}}],
        'usage': {'prompt_tokens': 1, 'completion_tokens': 2, 'total_tokens': 3}})
    with pytest.raises(ValueError, match='Incomplete'):
        models.chat('reader', [], max_tokens=4096)


def test_hotpot_evaluation_missing_predictions_count_as_zero(tmp_path, monkeypatch):
    refs, preds, corpus, result = [tmp_path / f'{name}.json' for name in ('refs', 'preds', 'corpus', 'result')]
    refs.write_text(json.dumps([{'id': str(i), 'question': str(i), 'context': [['A', ['alpha', 'beta']]],
                                 'supporting_facts': [['A', 0]], 'answer': 'Yes'} for i in range(2)]))
    corpus.write_text(json.dumps([{'title': 'A', 'text': 'alphabeta'}]))
    preds.write_text(json.dumps([{'id': '0', 'question': '0', 'ids': [identifier('alphabeta', 'chunk_')],
                                  'qa_success': True, 'answer': 'yes'}]))
    monkeypatch.setattr(sys, 'argv', ['yuxirag', 'evaluate', '--dataset', 'hotpotqa', '--predictions', str(preds),
                                      '--references', str(refs), '--corpus', str(corpus), '--output', str(result)])
    cli.main()
    assert cli.read(result)['mean_percent'] == {'R@5': 50., 'C@5': 50., 'EM': 50., 'F1': 50.}


def test_hotpot_character_prefix_counts_special_tokens():
    class Tokenizer:
        def encode(self, text, *, add_special_tokens, truncation):
            assert add_special_tokens and not truncation
            return [0] * (len(text) + 1)
    assert entity_prefix('é' * 5000, Tokenizer()) == 'é' * 4095
    assert entity_prefix('unchanged', Tokenizer()) == 'unchanged'


def test_later_only_passage_edges_keep_input_order_ties():
    ids = list('gfedcba')
    graph = Graph({i: Chunk(i, i) for i in ids},
                  entities={'h': Entity('h', 'H', source_chunks=ids)},
                  events={'v': Event('v', 'V', source_chunks=['g', 'a'])})
    matrix, nodes = build_transition(graph)
    assert nodes[:7] == ids
    assert np.allclose(matrix.toarray()[0, :7], [0., 1/6, 1/6, 1/6, 1/6, 0., 1/3])


def test_full_cli_uses_local_selection_and_service_explore(tmp_path, monkeypatch):
    """Use a real synthetic graph/index, with all model calls replaced."""
    from types import SimpleNamespace

    graph = Graph({str(i): Chunk(str(i), f'passage {i}') for i in range(5000)})
    transition, nodes = build_transition(graph)
    store = tmp_path / 'graph'
    manifest = cli.save_assets(store, graph, transition, nodes, provenance={})
    models = tmp_path / 'models.json'
    monkeypatch.setenv('RETRIEVAL_TEST_TOKEN', 'mock')
    models.write_text(json.dumps({
        role: {'model': 'stub', 'base_url': f'https://{role}.invalid/v1', 'api_key_env': 'RETRIEVAL_TEST_TOKEN'}
        for role in ('embedding', 'reranker', 'planner')
    }))
    monkeypatch.setattr(Models, 'encode', lambda self, texts: np.ones((len(texts), 1)))
    index = tmp_path / 'index'
    monkeypatch.setattr(sys, 'argv', ['yuxirag', 'index', '--models', str(models), '--output', str(index),
                                      '--graph', str(store)])
    cli.main()
    assert cli.IndexBundle.load(index).provenance['graph_sha256'] == manifest['files']['graph.json']
    monkeypatch.setattr(cli, 'SpacyNER', lambda name: SimpleNamespace(entities=lambda question: []))
    monkeypatch.setattr(Models, 'chat', lambda *args: '{"subqueries":["x","y"]}')
    calls = []

    def fake_score(role, q, ids, texts):
        calls.append((role, q))
        return {i: 1. for i in ids}

    monkeypatch.setattr(Models, 'score', lambda self, *args: fake_score('service', *args))
    monkeypatch.setattr(cli, 'LocalSelectionScorer', lambda path: lambda *args: fake_score('local', *args))
    queries = tmp_path / 'queries.jsonl'
    queries.write_text('{"id":"q1","question":"Question"}\n')
    output = tmp_path / 'retrieval.jsonl'
    monkeypatch.setattr(sys, 'argv', ['yuxirag', 'retrieve', '--dataset', 'musique', '--models', str(models),
                                      '--index', str(index), '--graph', str(store), '--queries', str(queries),
                                      '--pooled-selection-checkpoint', str(tmp_path), '--output', str(output)])
    cli.main()
    result, = cli.read(output)
    assert result['success'] and len(result['ids']) == len(result['texts']) == 5
    assert result['metadata']['PPR_passes'] == 2
    assert result['metadata']['method_version'] == 'FULL_POOLED_D_RRF0'
    assert calls == [('service', 'Question'), ('local', 'Question'), ('local', 'x'), ('local', 'y')]
