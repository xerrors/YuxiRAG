"""Final candidate rank fusion, independent of models and retrieval state."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import isfinite
from numbers import Real


def fuse_graph_relevance_ranks(
    native_ids: Sequence[str],
    relevance_scores: Mapping[str, float],
    *,
    k: float = 0.0,
) -> tuple[list[str], list[float]]:
    """Fuse native candidate order and mixed relevance rank with equal-weight RRF.

    Both ranks start at one. Relevance ties retain native order; exact RRF
    ties use relevance rank, then native rank, then ID. Sorting uses rational
    scores, and only the returned display scores are converted to floats.
    """
    if isinstance(native_ids, (str, bytes)):
        raise ValueError('native_ids must be a sequence of unique string IDs')
    ids = list(native_ids)
    if any(not isinstance(cid, str) or not cid for cid in ids) or len(ids) != len(set(ids)):
        raise ValueError('native_ids must contain unique nonempty string IDs')
    if not isinstance(relevance_scores, Mapping) or set(relevance_scores) != set(ids):
        raise ValueError('relevance scores must cover exactly the native candidate pool')
    if isinstance(k, bool) or not isinstance(k, Real) or not isfinite(k) or k < 0:
        raise ValueError('k must be finite and nonnegative')
    for value in relevance_scores.values():
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError('relevance scores must be finite real numbers')
    graph_rank = {cid: rank for rank, cid in enumerate(ids, 1)}
    relevant = sorted(ids, key=lambda cid: (-relevance_scores[cid], graph_rank[cid]))
    relevance_rank = {cid: rank for rank, cid in enumerate(relevant, 1)}
    offset = Fraction(str(k))
    scores = {cid: Fraction(1, 2) / (offset + graph_rank[cid]) +
              Fraction(1, 2) / (offset + relevance_rank[cid]) for cid in ids}
    ordered = sorted(ids, key=lambda cid: (-scores[cid], relevance_rank[cid], graph_rank[cid], cid))
    return ordered, [float(scores[cid]) for cid in ordered]
