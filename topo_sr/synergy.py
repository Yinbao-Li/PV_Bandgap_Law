"""Synergy complex on descriptors and candidate scores q_m = 1 - f(S_m).

Non-flag filtration (the method)
--------------------------------
Each simplex sigma (|sigma| <= 3) gets a synergy strength s(sigma) from the
surrogate's interaction components (``surrogate.anova_components``):

    s(sigma) = max (or sum) of components c_tau over tau ⊇ sigma   ("closed")

i.e. a vertex carries its main effect and the interactions it takes part in,
an edge its pairwise component and the triples containing it, a triangle its
own 3-way component.  The default aggregator is max: summing accumulates the
estimation noise of the O(P^2) supersets of every vertex.  The filtration value is

    f(sigma) = max(1 - s(sigma), max_{faces} f(face)),

which makes it a valid filtration (faces enter first).  The triangle's entry
time is set by its own 3-way score, not by its edges: a pure parity triple, with
zero main and zero pairwise components, still enters early.  (With the "pure"
per-simplex component instead of the closed index, max-over-faces would hold a
parity triangle back until its zero-score vertices enter, i.e. last.)

Flag filtration (baseline / ablation)
-------------------------------------
Uses pairwise information only (components with |tau| <= 2), and a triangle
enters as soon as its three edges are present (clique rule), as in a Rips/flag
complex.  It therefore cannot see a pure third-order interaction.
"""
from __future__ import annotations

import itertools
import numpy as np


def closed_scores(P, comps, max_order=3, agg="max"):
    """Upward closure of component scores: s(sigma) = agg_{tau ⊇ sigma} c_tau.
    agg='sum' is the total-index form; agg='max' (default) does not accumulate
    estimation noise over the many supersets of a vertex.  Both make s
    non-increasing from faces to cofaces, so 1 - s is already a filtration."""
    op = (lambda u, v: u + v) if agg == "sum" else max
    s1 = np.zeros(P)
    s2, s3 = {}, {}
    for S, c in comps.items():
        if len(S) > max_order:
            continue
        S = tuple(sorted(S))
        for a in S:
            s1[a] = op(s1[a], c)
        for e in itertools.combinations(S, 2):
            s2[e] = op(s2.get(e, 0.0), c)
        if len(S) == 3:
            s3[S] = op(s3.get(S, 0.0), c)
    return s1, s2, s3


class Filtration:
    """f values for vertices / edges / triangles; flag or non-flag."""

    def __init__(self, P, comps, flag=False, agg="max"):
        self.P, self.flag = P, flag
        self._comps = comps if not flag else {S: c for S, c in comps.items() if len(S) <= 2}
        s1, s2, s3 = closed_scores(P, comps, max_order=2 if flag else 3, agg=agg)
        self.s1, self.s2, self.s3 = s1, s2, s3
        self.f1 = 1.0 - np.clip(s1, 0.0, 1.0)

    def f(self, S):
        S = tuple(sorted(S))
        if len(S) == 1:
            return float(self.f1[S[0]])
        if len(S) == 2:
            a, b = S
            own = 1.0 - min(1.0, self.s2.get(S, 0.0))
            return max(own, self.f1[a], self.f1[b])
        if len(S) == 3:
            edges = [self.f(e) for e in itertools.combinations(S, 2)]
            if self.flag:
                return max(edges)
            own = 1.0 - min(1.0, self.s3.get(S, 0.0))
            return max([own] + edges)
        raise ValueError("|S| must be 1..3")

    def own(self, S):
        """The simplex's own (pure) component, not aggregated over cofaces."""
        return float(min(1.0, self._comps.get(frozenset(S), 0.0)))

    def q(self, terms, mode="closed"):
        """mode='closed': q = 1 - f(S) (the plan's definition).
        mode='own'   : q = own pure component of S (filtration dropped; ablation).
        mode='geo'   : q = sqrt((1 - f(S)) * own(S)) -- heredity fix: keeps the
                       filtration's entry order but a face lifted only by its
                       cofaces (own ~ 0) gets q ~ 0 instead of the coface's score."""
        qc = np.array([1.0 - self.f(t) for t in terms])
        if mode == "closed":
            return qc
        qo = np.array([self.own(t) for t in terms])
        if mode == "own":
            return qo
        if mode == "geo":
            return np.sqrt(qc * qo)
        raise ValueError(mode)

    def simplex_tree(self, terms=None, max_dim=2):
        """GUDHI SimplexTree with these filtration values (optional dependency)."""
        import gudhi
        st = gudhi.SimplexTree()
        for a in range(self.P):
            st.insert([a], filtration=float(self.f1[a]))
        if terms is None:
            terms = list(self.s2.keys()) + (list(self.s3.keys()) if max_dim >= 2 else [])
        for t in terms:
            if len(t) >= 2:
                st.insert(list(t), filtration=self.f(t))
        return st


def q_scores(P, comps, terms, flag=False, agg="max"):
    return Filtration(P, comps, flag=flag, agg=agg).q(terms)
