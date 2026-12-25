# Reproducing Table 5

Run `uv run --no-project python -I reproduce/replay/ranking/replay.py` from the repository root. The script checks
the full rankings against saved SHA-256 digests before reporting results.
It uses the same 1,000 questions per dataset for all eight rankings.

The file budget.json lists the 300 question numbers per dataset used in the
candidate-budget comparison. The other 700 were included in the earlier rank-offset
comparison along with these 300. The script reports both groups using the same
pooled candidates and the two graph orders.

## Records

Each line of `selection.jsonl.gz` (MuSiQue and 2Wiki) or
`selection-hotpot.jsonl.gz` (HotpotQA) contains a JSON array with six fields.

1. The dataset index is 0 for MuSiQue, 1 for 2Wiki and 2 for HotpotQA.
2. The question number runs from 0 to 999 within the dataset.
3. The two lists contain the initial and pooled candidates in graph order.
4. Each passage has a question score and the highest score over the needs.
5. Each passage has a list of matching support indices.
6. The support count includes all required supports, even those missing from both pools.

Passage indices are local to one question. They follow passage ID order across
the union of both pools. HotpotQA uses canonical passage IDs to match supports.
MuSiQue and 2Wiki use case-sensitive literal containment in either direction.

## Reading the results

Question uses the first score. Joint averages the two scores. Text alone
breaks ties by passage ID. Rank fusion first orders passages by text score,
keeping graph order for ties. A passage with one-based graph rank g and
text rank t receives 1/(2g) + 1/(2t). Equal totals favor text rank, then
graph rank, then passage ID.

R@5 averages the fraction of required supports matched in the first five
passages. C@5 is the percentage of questions for which all required supports
are present. Multiple passages matching the same support count it once.

Within each pool, subtract Question C@5 from Joint C@5 separately for text
alone and rank fusion. Differences are in percentage points.
For each rule, subtracting the initial change from the pooled change gives
the contrast across pools.

For MuSiQue and 2Wiki, the script repeats the fusion calculation using
passage ID to break text ties. It also holds the pooled candidates fixed
and switches between two graph orders. Each record in `x0.jsonl.gz` gives
the dataset index, question number and order of these same passages under
the initial question response. The pooled response supplies the other order.

The last block starts from the pooled candidates in question graph order,
with question-only text scores. It counts questions with complete candidates
but an incomplete top five. For these questions the four cells indicate
whether either change alone completes coverage. The script also counts
questions that start complete and become incomplete under each change.
