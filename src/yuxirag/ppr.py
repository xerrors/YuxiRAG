"""Personalized PageRank with a fixed-point residual stopping rule."""
from __future__ import annotations
from typing import Any
import numpy as np
import networkx as nx
from scipy import sparse

def _strict_pagerank(
    transition: sparse.spmatrix | sparse.sparray,
    personalization: np.ndarray,
    *,
    alpha: float,
    max_iter: int,
    residual_tol: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve one PPR channel using an explicit fixed-point residual stop."""
    matrix = sparse.csr_array(transition, dtype=np.float64, copy=False)
    n = matrix.shape[0]
    p = np.asarray(personalization, dtype=np.float64)
    if n == 0 or matrix.shape != (n, n) or p.shape != (n,):
        raise ValueError("Transition and personalization dimensions must match")
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("Transition weights must be finite and nonnegative")
    row_mass = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any((row_mass != 0) & (np.abs(row_mass - 1) > 1e-12)):
        raise ValueError("Transition rows must sum to zero or one")
    if not np.isfinite(p).all() or np.any(p < 0) or abs(float(p.sum()) - 1) > 1e-10:
        raise ValueError("Personalization must be finite, nonnegative and normalized")
    if not 0 <= alpha < 1 or max_iter < 1 or not np.isfinite(residual_tol) or residual_tol <= 0:
        raise ValueError("Invalid strict PPR settings")
    dangling = np.flatnonzero(row_mass == 0)

    def step(vector: np.ndarray) -> np.ndarray:
        return alpha * (vector @ matrix + sum(vector[dangling]) * p) + (1 - alpha) * p

    previous = np.repeat(1.0 / n, n)
    scores = step(previous)
    for iteration in range(1, max_iter + 1):
        following = step(scores)
        residual = float(np.abs(following - scores).sum())
        if residual <= residual_tol:
            return scores, {
                "converged": True,
                "iterations": iteration,
                "iterate_delta_l1": float(np.abs(scores - previous).sum()),
                "fixed_point_residual_l1": residual,
                "fixed_point_error_bound_l1": residual / (1 - alpha),
                "threshold": residual_tol,
                "stop_kind": "fixed_point_residual",
                "map_evaluations": iteration + 1,
            }
        previous, scores = scores, following
    raise nx.PowerIterationFailedConvergence(max_iter)
