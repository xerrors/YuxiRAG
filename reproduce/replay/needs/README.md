# Retrieval diagnostics

Run `uv run --no-project python -I reproduce/replay/needs/check.py` with the Python standard library. This aggregates archived outcomes. It does not rerun graph propagation, scoring, or question answering.

Each anonymous row in `data.json.gz` records one question as `[support_count, aggregation_hits, new_supports, weighting_hits]`. Rows are sorted by their numeric contents. Hit counts refer to annotated supports in the top five. C@5 is the fraction of questions with all supports present. The aggregation order is Q, Max, Mean, ListRRF, each with the pooled candidate set and graph rank fusion. The weighting order is fixed, source, mean, rotated. An empty weighting array denotes a question outside the 300-question pilot.

Each support present in the pooled candidates but absent from the initial candidates has one record `[full, Q, pool, top]`. The first two bits indicate top-five retention with all needs or with question-only text scoring. For each need, `pool` records candidate membership after omitting that need during retrieval. The aligned `top` bit records top-five membership after omitting that need only from text scoring on the unchanged full pool. A paired support has both a corresponding omission (pool bit 0) and a control omission (pool bit 1). The script first averages top bits within each group for each support and then weights paired supports equally.

The alternative comparison in the evidence retention appendix includes every support with a zero
in its pool vector. For each such position j, it contrasts top[j] with the
mean of top[k] over all k other than j, even if pool[k] is also zero.
Average over j within each support, then weight the supports equally.
