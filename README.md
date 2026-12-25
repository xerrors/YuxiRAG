# YuxiRAG

**YuxiRAG: How Subqueries Shape Graph Retrieval and Evidence Selection in Multi-Hop Question Answering**

YuxiRAG uses the same evidence-derived subqueries to find passages in a graph and select which ones the reader sees. It plans subqueries from five passages retrieved in an initial search, then pools the question and subquery restart distributions for a second graph search.

## Try it offline

Use Python 3.12 and uv from the root of this repository. The first installation retrieves the locked dependencies. The [worked example](examples/README.md) uses 5,000 synthetic passages and deterministic stand-ins for the models. It builds the graph and index, runs the retrieval algorithm and prints the answer and evaluation.

```bash
uv sync --frozen --extra dev
uv run --frozen --extra dev python examples/offline.py
uv run --frozen --extra dev python -m pytest -q
```

The example should report two PPR passes, a candidate budget of 10 and the answer `Port Azure`.

## Reproduce the printed results

The [numerical replay](reproduce/replay/README.md) uses recorded scores, counts and timings with Python's standard library. It checks the input hashes and reconstructs summaries for Tables 2–14 and Figure 3. This works without model weights, a corpus or credentials.

```bash
uv run --no-project python -I reproduce/replay/run.py
```

Table 1 describes the benchmark collections and graph builds. See the [collection checksums and preprocessing procedure](reproduce/data/README.md). The evaluation uses five fixed sets of 1,000 questions each. Some of these questions were seen during development. The timing replay covers graph computation and ranking only.

## Run on a benchmark

Prepare the data, configure services and then run the stages below. Each stage requires a new output path. Keep generated files private. Request logs include model inputs and responses.

### Inputs and models

- Follow the [data guide](reproduce/data/README.md) for the pinned dataset revision and model identities. The example downloads MuSiQue. For already downloaded JSON files in `data/raw/`, omit `--download`.
- Copy `configs/models.example.json` to `configs/models.json` and set the endpoints. Use OpenAI-compatible chat and embedding endpoints and a rerank endpoint with indexed results. Supply `QWEN_API_KEY`, `EMBEDDING_API_KEY`, `RERANKER_API_KEY` and `READER_API_KEY` through the environment. No credentials belong in the file.
- Use Qwen3.5-9B for extraction and planning, Qwen3-Embedding-0.6B for 1,024-dimensional vectors, BAAI/bge-reranker-v2-m3 for relevance and deepseek-v4.1-flash for the context-only reader. Expose the reader with the exact model name, a single completion, finish reason and usage information.
- For the paper's final scoring step, set `BGE_DIR` to a local BAAI/bge-reranker-v2-m3 checkpoint at revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`. Initial scoring still uses the configured reranker service. Omitting `--pooled-selection-checkpoint` uses that service for both stages. The two scoring sources can yield different results.

```bash
uv run --frozen python reproduce/data/prepare.py --dataset musique --download
cp configs/models.example.json configs/models.json
```

The benchmark pipeline needs spaCy's English transformer model and, for local final scoring, PyTorch and Transformers. Select a PyTorch installation compatible with the host. The commands use the recorded model library versions. Set up the language model in the project environment and keep it installed for retrieval.

```bash
uv sync --frozen --extra ner
uv pip install --python .venv/bin/python pip
uv run --no-sync python -m spacy download en_core_web_trf
```

### Build and retrieve

```bash
data=musique
run=outputs/musique
models=configs/models.json
corpus=data/raw/${data}_corpus.json
mkdir -p "$run"

uv run --no-sync yuxirag extract --dataset "$data" --corpus "$corpus" \
  --models "$models" --output "$run/extractions.jsonl"
uv run --no-sync yuxirag build --extractions "$run/extractions.jsonl" \
  --output "$run/graph"
uv run --no-sync yuxirag index --graph "$run/graph" --models "$models" \
  --output "$run/index"
uv run --no-sync --with torch==2.8.0 --with transformers==4.56.1 yuxirag retrieve \
  --dataset "$data" --method full --graph "$run/graph" --index "$run/index" \
  --queries "data/ready/$data/queries.jsonl" --models "$models" \
  --pooled-selection-checkpoint "${BGE_DIR:?Set BGE_DIR first}" \
  --output "$run/retrieval.jsonl"
uv run --no-sync yuxirag answer --retrieval "$run/retrieval.jsonl" \
  --models "$models" --output "$run/predictions.jsonl"
uv run --no-sync yuxirag evaluate --dataset "$data" --corpus "$corpus" \
  --predictions "$run/predictions.jsonl" --references "data/ready/$data/references.jsonl" \
  --output "$run/metrics.json"
```

For HotpotQA only, replace the index command with the following one. The entity-text truncation uses the local Qwen3-Embedding-0.6B tokenizer. Evaluation for HotpotQA, NQ and PopQA requires the original corpus for passage mapping.

```bash
uv run --no-sync --with transformers==4.56.1 yuxirag index \
  --graph "$run/graph" --models "$models" --output "$run/index" \
  --entity-tokenizer "${QWEN_TOKENIZER_DIR:?Set the tokenizer directory first}"
```

A fresh run can change the graph, planning output, scoring and reader responses. The original evaluation reused compatible archived inputs and model calls. Use the numerical replay to check published aggregates. The full pipeline supports the YuxiRAG methods. Scores for external baseline systems are supplied in the replay, without their training or serving code.

## Algorithm

The 20 extraction schemas were induced from the answerable MuSiQue training questions and are shared across the five corpora. Extraction uses passage bodies only. The graph builder merges identical passage bodies, attaches sources to entity and event nodes and connects passages using shared nodes. The graph is fixed during retrieval.

1. Solve personalized PageRank (PPR) for the question. With N distinct passage nodes and maximum passage probability p, set D to the nearest integer to N × clip(0.003 − 0.000002 × N × p, 0.001, 0.002), rounding halves up.
2. Score the initial evidence, select five passages within the initial top D and plan two to four subqueries from prefixes of at most 1,200 characters.
3. Give half the restart mass to the question and divide the rest equally among the normalized subquery restarts. Solve PPR once on the pooled restart distribution and keep the top D passages.
4. Average question relevance with the maximum subquery relevance. Combine the resulting text ranking and graph ranking by equal-weight reciprocal rank fusion using one-based ranks and zero offset. Give the first five full passages to the reader in that order.

Both PPR solves use damping 0.85. The fractional budget must admit at least five passages. The optional `--method fast` uses entity clues in place of planning and the service reranker. Omit the local selection checkpoint for Fast.

## License

The project code is released under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for attribution. Dataset and model providers specify their own terms.
