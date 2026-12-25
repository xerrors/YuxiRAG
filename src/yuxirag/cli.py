"""Run extraction, indexing, retrieval, context-only QA, and evaluation."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .clients import LocalSelectionScorer, Models, SpacyNER
from .evaluation import answer_metrics, answers, retrieval_metrics, supports
from .extraction import build_graph, extract_corpus, identifier
from .fast import retrieve_fast_shared_clue
from .graph import build_transition, load_assets, save_assets, sha256, write_json
from .index import IndexBundle, build_embedding_index
from .retrieval import initial_state, retrieve
from .seeds import SeedBuilder

READER_SYSTEM = (
    'You are a context-only question answering system. Answer using only the supplied passages. '
    'Do not use prior knowledge or infer facts that are not supported by the passages. '
    'If the passages are insufficient, output exactly INSUFFICIENT_EVIDENCE. '
    'Otherwise output only the shortest answer span, or yes/no when appropriate. '
    'Do not explain your answer and do not add a label or punctuation.'
)


def read(path):
    text = Path(path).read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()] if str(path).endswith('.jsonl') else json.loads(text)


def write_rows(path, rows, *, usable):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    any_usable = False
    with path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            any_usable |= usable(row)
    if not any_usable:
        raise SystemExit(f"No usable results. Inspect the saved records at {path} before continuing.")


def query_id(sample, index):
    return str(sample.get('id', sample.get('_id', index)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('extract', 'build', 'index', 'retrieve', 'answer', 'evaluate'):
        p = sub.add_parser(command)
        p.add_argument('--output', required=True)
        if command in ('extract', 'index', 'retrieve', 'answer'):
            p.add_argument('--models', default='configs/models.example.json')
            p.add_argument('--workers', type=int, default=20)
        if command in ('extract', 'retrieve', 'evaluate'):
            p.add_argument('--dataset', choices=['musique', '2wikimultihopqa', 'hotpotqa', 'nq_rear', 'popqa'], required=True)
        if command == 'extract':
            p.add_argument('--corpus', required=True)
            p.add_argument('--prompts', default='configs/extraction_prompts.json')
            p.add_argument('--guidance', default='configs/extraction_guidance.json')
        if command == 'build':
            p.add_argument('--extractions', required=True)
        if command in ('index', 'retrieve'):
            p.add_argument('--graph', required=True)
        if command == 'index':
            p.add_argument('--entity-tokenizer', type=Path,
                           help='For HotpotQA only, path to the local Qwen embedding tokenizer')
        if command == 'retrieve':
            p.add_argument('--pooled-selection-checkpoint', type=Path,
                           help='Use a local BGE checkpoint for Full final selection only')
            p.add_argument('--index', required=True)
            p.add_argument('--queries', required=True)
            p.add_argument('--method', choices=['full', 'fast'], default='full')
            p.add_argument('--ner', default='en_core_web_trf')
        if command == 'answer':
            p.add_argument('--retrieval', required=True)
        if command == 'evaluate':
            p.add_argument('--predictions', required=True)
            p.add_argument('--references', required=True)
            p.add_argument('--corpus', help='Original corpus JSON for HotpotQA, NQ and PopQA')
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error('Choose a new output path')
    if (args.command == 'retrieve' and args.pooled_selection_checkpoint
            and (args.method != 'full' or not args.pooled_selection_checkpoint.is_dir())):
        parser.error('--pooled-selection-checkpoint requires Full and a local checkpoint directory')
    if hasattr(args, 'models'):
        if args.workers <= 0:
            parser.error('--workers must be positive')
        roles = {'extract': ['extractor'], 'index': ['embedding'],
                 'retrieve': ['embedding', 'reranker'], 'answer': ['reader']}[args.command]
        if args.command == 'retrieve' and args.method == 'full':
            roles.append('planner')
        try:
            models = Models(read(args.models), str(args.output) + '.requests.jsonl')
            models.validate(roles)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if args.command == 'extract':
        guidance = [x['protocol'] for x in read(args.guidance)]

        def chat(messages, **kw):
            return models.chat('extractor', messages, **kw)

        rows = extract_corpus(read(args.corpus), chat, read(args.prompts), guidance, args.workers,
                              dataset=args.dataset)
        write_rows(args.output, rows, usable=lambda row: any(row['extractions'].values()))
    elif args.command == 'build':
        graph = build_graph(read(args.extractions))
        transition, nodes = build_transition(graph)
        save_assets(args.output, graph, transition, nodes, provenance={'extractions_sha256': sha256(args.extractions)})
    elif args.command == 'index':
        graph, transition, nodes, manifest = load_assets(args.graph)
        tokenizer = None
        if args.entity_tokenizer:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.entity_tokenizer, local_files_only=True)
        bundle = build_embedding_index(graph, nodes, models, entity_tokenizer=tokenizer, provenance={
            'graph_sha256': manifest['files']['graph.json'], 'embedding_model': models.config['embedding']['model']})
        bundle.save(args.output)
    elif args.command == 'retrieve':
        graph, transition, nodes, manifest = load_assets(args.graph)
        indices = IndexBundle.load(args.index)
        indices.validate_graph(graph, nodes)
        if (indices.provenance['graph_sha256'] != manifest['files']['graph.json']
                or indices.provenance['embedding_model'] != models.config['embedding']['model']):
            parser.error('Graph or embedding model differs from the index')
        if (indices.provenance.get('entity_token_limit') == 4096) != (args.dataset == 'hotpotqa'):
            parser.error('Run index with --entity-tokenizer for HotpotQA only')
        selection_score = (LocalSelectionScorer(args.pooled_selection_checkpoint)
                           if args.pooled_selection_checkpoint else None)
        seed = SeedBuilder(graph, nodes, indices, models, ner=SpacyNER(args.ner))

        def run(item):
            index, sample = item
            question = sample['question']
            row = {'id': query_id(sample, index), 'question': question, 'method': args.method,
                   'dataset': args.dataset, 'selection_scorer': 'local' if selection_score else 'service'}
            try:
                common = {'graph': graph, 'node_ids': nodes, 'transition': transition, 'score': models.score}
                if args.method == 'full':
                    result = retrieve(question, **common, seed=seed, planner=lambda m: models.chat('planner', m),
                                      dataset=args.dataset, selection_score=selection_score)
                else:
                    x0, _ = initial_state(question, transition, seed)
                    result = retrieve_fast_shared_clue(question, **common, x0=x0)
                ids = result.ids[:5]
                row.update(success=True, ids=ids, scores=result.scores[:5], texts=[graph.chunks[n].text for n in ids], metadata=result.metadata)
            except (OSError, ValueError, TypeError, LookupError, ArithmeticError, RuntimeError) as error:
                row.update(success=False, ids=[], texts=[], error=type(error).__name__)
            return row

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            write_rows(args.output, executor.map(run, enumerate(read(args.queries))),
                       usable=lambda row: row['success'])
    elif args.command == 'answer':
        def answer(row):
            row = dict(row)
            if (not row.get('success') or len(row['texts']) != 5 or len(row['ids']) != 5
                    or len(set(row['ids'])) != 5 or not all(row['texts'])):
                return {**row, 'answer': '', 'qa_success': False}
            passages = '\n\n'.join(f'[{i}] {text}' for i, text in enumerate(row['texts'][:5], 1))
            messages = [{'role': 'system', 'content': READER_SYSTEM}, {'role': 'user', 'content':
                         f"Passages (ranked):\n{passages}\n\nQuestion: {row['question']}\n\nAnswer:"}]
            try:
                output = models.chat('reader', messages, max_tokens=4096)
                return {**row, 'answer': output, 'qa_success': bool(output.strip())}
            except (OSError, ValueError, TypeError, LookupError, ArithmeticError, RuntimeError) as error:
                return {**row, 'answer': '', 'qa_success': False, 'qa_error': type(error).__name__}
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            write_rows(args.output, executor.map(answer, read(args.retrieval)),
                       usable=lambda row: row['qa_success'])
    else:
        corpus = None
        if args.dataset in ('hotpotqa', 'nq_rear', 'popqa'):
            if not args.corpus:
                parser.error('--corpus is required for HotpotQA, NQ and PopQA')
            corpus = {(p['title'], p['text']) for p in read(args.corpus)}
        references = read(args.references)
        predictions = read(args.predictions)
        by_id = {row['id']: row for row in predictions}
        if len(by_id) != len(predictions):
            raise ValueError('Duplicate prediction IDs')
        expected = {query_id(sample, i) for i, sample in enumerate(references)}
        if not set(by_id) <= expected or len(expected) != len(references):
            raise ValueError('Prediction/reference IDs are incompatible')
        rows = []
        for i, sample in enumerate(references):
            key = query_id(sample, i)
            pred = by_id.get(key, {})
            if pred.get('dataset', args.dataset) != args.dataset or pred.get('question', sample['question']) != sample['question']:
                raise ValueError('Question or dataset mismatch')
            if pred.get('success') is False:
                pred = {}
            gold = supports(sample, args.dataset, corpus)
            if args.dataset == 'hotpotqa':
                gold_ids = {identifier(text, 'chunk_') for text in gold}
                hits = len(gold_ids & set(pred.get('ids', [])[:5]))
                r = {'recall': hits / len(gold_ids) if gold_ids else 0.0,
                     'complete': float(bool(gold_ids) and hits == len(gold_ids))}
            else:
                r = retrieval_metrics(pred.get('texts', [])[:5], gold)
            qa = answer_metrics(pred.get('answer', ''), answers(sample, args.dataset),
                                success=pred.get('qa_success', False) and bool(pred.get('answer', '').strip()))
            rows.append({'id': key, 'R@5': r['recall'], 'C@5': r['complete'], 'EM': qa['em'], 'F1': qa['f1']})
        if not rows:
            raise ValueError('No reference questions')
        write_json(args.output, {'questions': len(rows), 'received_predictions': len(predictions),
                                'mean_percent': {k: 100 * sum(r[k] for r in rows) / len(rows) for k in ('R@5', 'C@5', 'EM', 'F1')},
                                'per_question': rows})


if __name__ == '__main__':
    main()
