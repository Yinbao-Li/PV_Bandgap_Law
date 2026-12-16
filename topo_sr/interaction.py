"""Direct k-way interaction scores without a surrogate: binarised (Walsh) contrasts.

Each descriptor is binarised to z_a in {-1, +1} (median split; two-valued
descriptors keep their two levels).  For a subset S the k-way Walsh contrast is

    c_S = mean_i( y~_i * prod_{a in S} z_ia ),   y~ = standardised y,

i.e. the coefficient of y on the Walsh/parity function of S.  Under
independence the Walsh functions are orthonormal, so c_S^2 is the share of
Var(y) carried by the pure k-way component of the binarised design -- a
discrete analogue of the unnormalised Friedman H^2 and of the interaction
information.  It is exactly what detects a parity term (all lower-order
contrasts vanish), and it is cheap enough to evaluate on *all* triples
(P = 100: 161,700 triples in about a second).

Debiasing: under the null c_S ~ N(0, 1/n), so E[c_S^2] = 1/n.  Default
(threshold='mean') returns s_S = c_S^2 - 1/n for the components above the null
mean.  threshold='universal' soft-thresholds at 2 log(n_k)/n instead
(n_k = number of subsets of order k): no false positives, but at n ~ 150 it
also removes most true pair / triple components, so it is not the default.
"""
from __future__ import annotations

from math import comb
import numpy as np


def binarize(X):
    Z = np.empty_like(X, dtype=float)
    for a in range(X.shape[1]):
        x = X[:, a]
        u = np.unique(x)
        if len(u) <= 2:
            Z[:, a] = np.where(x == u[-1], 1.0, -1.0)
        else:
            Z[:, a] = np.where(x > np.median(x), 1.0, -1.0)
    return Z


def walsh_components(X, y, max_order=3, threshold="mean"):
    n, P = X.shape
    Z = binarize(X)
    yc = (y - y.mean()) / (y.std() + 1e-12)
    if threshold == "universal":
        thr = {k: 2.0 * np.log(max(comb(P, k), 2)) / n for k in (1, 2, 3)}
    elif threshold == "mean":
        thr = {k: 1.0 / n for k in (1, 2, 3)}
    else:
        thr = {k: 0.0 for k in (1, 2, 3)}
    comps = {}
    c1 = yc @ Z / n
    for a in np.flatnonzero(c1 ** 2 > thr[1]):
        comps[frozenset((int(a),))] = float(c1[a] ** 2 - thr[1])
    for a in range(P - 1):
        wa = yc * Z[:, a]
        c2 = wa @ Z[:, a + 1:] / n
        for j in np.flatnonzero(c2 ** 2 > thr[2]):
            b = a + 1 + int(j)
            comps[frozenset((a, b))] = float(c2[j] ** 2 - thr[2])
        if max_order >= 3:
            for b in range(a + 1, P - 1):
                c3 = (wa * Z[:, b]) @ Z[:, b + 1:] / n
                for j in np.flatnonzero(c3 ** 2 > thr[3]):
                    comps[frozenset((a, b, b + 1 + int(j)))] = float(c3[j] ** 2 - thr[3])
    return comps
