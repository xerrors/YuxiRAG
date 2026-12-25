# Preparing the five benchmarks

Use Python 3.12 from the repository root. The preparation script uses only the standard library. It fetches files only when you pass `--download`. For example, this command prepares MuSiQue.

```bash
uv run python reproduce/data/prepare.py --dataset musique --download
```

For an offline run, obtain the JSON files from the [HippoRAG2 dataset at the pinned revision](https://huggingface.co/datasets/osunlp/HippoRAG_2/tree/5ec05b38deecc3318bb432c69865959c56058990) and place them directly under `data/raw/`. For each dataset stem in the table, use both `<stem>.json` and `<stem>_corpus.json`. Keep the original bytes and row order. Review the upstream dataset terms before redistribution.

```bash
uv run python reproduce/data/prepare.py --dataset all --source data/raw --output data/ready
```

Choose a fresh output directory for each run. An existing dataset directory is protected from overwriting. [checksums.tsv](checksums.tsv) binds the two original files and the ordered, label-free query file by SHA-256. A mismatch stops preparation.

| Benchmark | Stem | Questions | Corpus rows | Distinct passage bodies |
|---|---|---:|---:|---:|
| MuSiQue | musique | 1,000 | 11,656 | 11,656 |
| 2Wiki | 2wikimultihopqa | 1,000 | 6,119 | 6,119 |
| HotpotQA | hotpotqa | 1,000 | 9,811 | 9,809 |
| Natural Questions | nq_rear | 1,000 | 9,633 | 9,633 |
| PopQA | popqa | 1,000 | 8,676 | 8,676 |

## Which files go where

- Use the unmodified `data/raw/<stem>_corpus.json` for graph construction and source mapping during evaluation. Extract from each passage body, preserving input order. The graph merges exact duplicate bodies, including two repeated rows in HotpotQA.
- Pass `data/ready/<stem>/queries.jsonl` to retrieval. Each record contains only `id` and `question`. MuSiQue and 2Wiki use ascending SHA-256 of the UTF-8 question ID. HotpotQA, NQ and PopQA follow the original file order. When joining predictions, use IDs because the scorer may process queries in a different order.
- Keep `data/ready/<stem>/references.jsonl` for evaluation only. It retains the released fields and sets `id` to the same string used in the query file. MuSiQue uses `id`, while 2Wiki and HotpotQA use `_id`. PopQA prefixes the numeric ID with `popqa:`. NQ uses `nq_rear:<four-digit zero-based row>:<file SHA-256>:<question SHA-256>` with no text normalization.
- Do not feed the original question JSON or the reference file to extraction, planning or retrieval. They contain evaluation labels. These are fixed, previously inspected benchmark sets. Indexing sees the full corpus of each benchmark, including passages used for evaluation.

## Shared model and schema inputs

The included [20 extraction schemas](../../configs/extraction_guidance.json) are shared across the five corpora. Their source was the 19,938 composed questions in the answerable MuSiQue training split. The original procedure embedded training questions with Qwen3-Embedding-0.6B, clustered them with 20-way k-means using seed 42, and asked Qwen3.5-9B to describe each cluster. Reuse the supplied schema texts and IDs for reproduction. A fresh induction assigns new identifiers and may change the generated guidance.

| Role | Setting |
|---|---|
| Passage classification and extraction | Qwen3.5-9B, thinking disabled, temperatures 0.6 and 0.2 respectively |
| Query planning | Qwen3.5-9B, thinking disabled, temperature 0, up to 512 output tokens |
| Embedding | Qwen3-Embedding-0.6B, 1,024 dimensions |
| Query entities | spaCy en_core_web_trf |
| Relevance | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e), final scoring revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, 8,192 tokens per pair, sigmoid scores |
| Five-passage reader | deepseek-v4.1-flash, low reasoning effort, temperature 0, up to 4,096 output tokens |

The experiment used a stored graph and planning records. Rebuilding with live services can change the extracted nodes, generated queries and scores. Record the actual service versions, configuration and per-question outputs for each new run.
