# Offline numerical replay

From the repository root, use Python 3.12 and the standard library.

```sh
uv run --no-project python -I reproduce/replay/run.py
```

The command checks every input against [SHA256SUMS](SHA256SUMS), runs the archived calculations and prints the tables. It needs no model, corpus, API key or network access once Python is available. Append one section name to run a smaller check. For example, `uv run --no-project python -I reproduce/replay/run.py ranking` reproduces the ablation and hop groups.

| Section | Paper results | What the scripts do |
|---|---|---|
| `systems` | Tables 2, 3, 8 | Average per-question scores for the five benchmarks. Compare the multihop results with archived means and check paired differences for selected external systems. |
| `controls` | Table 4 | Calculate recall and complete coverage from recorded support counts for the planning and retrieval controls. |
| `ranking` | Tables 5, 13 | Reconstruct eight rankings per question from [stored scores and graph orders](ranking/replay.md), check their digests, and aggregate archived reader scores. |
| `needs` | Tables 6, 12 | Summarize [omission and aggregation outcomes](needs/README.md). |
| `timing` | Table 7 | Check and summarize CPU measurements for two PPR calls and ranking. The recorded times exclude model inference. |
| `cost` | Table 9 and Figure 3 | Check the generation totals and per-question breakdowns. The table counts retrieval calls. The figure adds one answer call per question. |
| `comparisons` | Tables 10, 11, 14 | Aggregate [propagation and same-question outcomes](comparisons/README.md) and fixed-pool indicators for eight fusion rules. |

## What the records contain

The replay covers the original 1,000 fixed questions per benchmark, including questions seen during development. Replay uses previously recorded numerical outcomes. It cannot assess the effect of changing the model, corpus or prompt. For Table 1, use the dataset and graph statistics from the index build.

- `reader/marks.json.gz` contains recall, complete coverage, exact match and token F1 in that order. Values are fractions. Each method's rows are sorted independently to remove question identities. Tables 2 and 8 use native, question-only BGE and reciprocal-rank fusion (RRF0) outputs from the same external systems. Table 3 uses the recorded dense and initial-PPR baselines and pooled-restart YuxiRAG.
- `reader/metrics.json` keeps four rankings together per question. A and B use initial PPR, C and D pooled PPR. A and C use question-only text scores, B and D joint scores. The MuSiQue C arm includes the 343 reader responses updated for the final manuscript. Only its EM and F1 fields changed. The script checks the overall and per-hop values. The earlier supplement's paired estimates for this ablation are excluded.
- `reader/external_questions.csv` uses zero-based item numbers in `reader/metrics.json` to check four selected Table 2 comparisons. The numbering in `reader/controls.csv` starts at one. Other tables use independent local indices. Reference answers, generated answers, questions, passage text and corpus identifiers are omitted.
- `comparisons/fusion.json.gz` contains eight sets of four C@5 flags per question. Each set stores question graph order followed by pooled graph order, with question-only and then joint text scoring for each. The rule order is RRF at offsets 0, 0.5, 1, 5, 10 and 60, then Borda and MinMax. Each row in Table 11 reports the mean difference in percentage points.
- The ranking replay reconstructs the fixed-pool graph-order checks from scores on MuSiQue and 2Wiki. Table 11 also covers HotpotQA using recorded completion flags. Table 9 uses aggregate generation counts and archived answer quality. The timing replay summarizes prior measurements on one CPU.

The optional `uv run python -I reproduce/replay/reader/systems.py --percentiles` command also checks the archived paired bootstrap percentiles with NumPy. The comparisons use the fixed external configurations selected for their reported performance. They describe variation across questions conditional on those choices.

The optional [plot script](figure/feedback_quality_cost.py) requires Matplotlib, NumPy and Times New Roman. Running it writes the three image formats alongside the script.
