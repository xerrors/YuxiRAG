# Propagation and same-question controls

Run `uv run --no-project python -I reproduce/replay/comparisons/check.py` from the repository root. The script uses the Python standard library. Each dataset in `data.json.gz` has three independently sorted arrays of anonymous outcomes.

## Table 10 · Pooled and interleaved PPR

Each row of `questions` contains the number of planned needs and two lists of scores for the same question, first Pooled, then Interleaved. Each list stores candidate R@D and C@D, rank-fusion R@5, C@5, EM and token F1, then text-only C@5. Scores are fractions. Text-only ranking uses the joint text score. Rank fusion combines that ranking with graph order and sends five passages to the reader.

Each row of `question_only` holds four complete-coverage flags. The order is pooled text, pooled fusion, interleaved text, and interleaved fusion, all with question-only text scores. These flags come from the same fixed search pools. The arrays are sorted independently, so compare means and do not pair by row.

Both methods reuse the initial question search. Pooled then solves PPR once. Interleaved solves it once per need and alternates between the question list and the needs group, cycling through needs and skipping duplicates until it has D distinct passages. The script reports means in Table 10 order and prints the two additional recall metrics separately.

## Table 14 · New and previously retrieved supports

Each row of `supports` contains four entries for one newly retrieved support.

1. A list of candidate membership indicators after omitting each need from retrieval.
2. A list of top-five membership indicators after omitting each need from text scoring with the full pool and graph order fixed.
3. The number of supports in both the initial and pooled candidates for that question.
4. The number of those shared supports in the top five for each text omission in entry 2.

An omission belongs to group j if it displaced the new support from the candidate pool (entry 1 equals zero) and to group k if it kept the support there. Table 14 uses new supports with both groups and at least one shared support. Within each group, the script averages entry 2 and the fraction of shared supports retained (entry 4 divided by entry 3). It then weights each eligible new support equally.
