"""Candidate term library theta_m = prod_{a in S_m} x_a, |S_m| <= 3.

All P linear terms and all P(P-1)/2 pairs are included.  Triples are restricted
to a pool of descriptors (``triple_pool``); for P <= 20 the pool is everything.
The library is shared by every method within one run, so it never favours one
prior over another.
"""
from __future__ import annotations

import itertools
import numpy as np


def candidate_terms(P: int, triple_pool=None):
    terms = [(a,) for a in range(P)]
    terms += list(itertools.combinations(range(P), 2))
    pool = range(P) if triple_pool is None else sorted(int(a) for a in triple_pool)
    terms += list(itertools.combinations(pool, 3))
    return terms


def build_matrix(X: np.ndarray, terms) -> np.ndarray:
    n, M = X.shape[0], len(terms)
    T = np.empty((n, M), dtype=np.float64)
    by_len = {1: [], 2: [], 3: []}
    for m, t in enumerate(terms):
        by_len[len(t)].append(m)
    for k, idx in by_len.items():
        if not idx:
            continue
        V = np.array([terms[m] for m in idx])  # (len, k)
        col = X[:, V[:, 0]].copy()
        for j in range(1, k):
            col *= X[:, V[:, j]]
        T[:, idx] = col
    return T


def term_index(terms):
    return {t: m for m, t in enumerate(terms)}
