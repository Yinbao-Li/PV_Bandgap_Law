"""Per-descriptor evidence vectors for the learned (attention) screen.

For a dataset (X, y) every descriptor a gets one token: the scores of all the
hand-made screens plus order-specific synergy evidence, each turned into two
scale-free numbers (value / max over descriptors, and rank / P), plus the
dataset context (log N, log P, binary / integer / positive descriptor flags,
whether y looks like +-1 labels).  One GBM fit and one SHAP pass are shared.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression

from .interaction import walsh_components
from .screen import merge_components, _ridge_dual
from .library import candidate_terms, build_matrix
from .surrogate import fit_surrogate, gain_importance, anova_components, shap_interactions
from .synergy import Filtration

SCORE_NAMES = ["corr", "spearman", "mi", "gbm", "shap_main", "shap_int", "shap_tot", "ridge_lib",
               "gbmh_s1", "walsh_s1", "topo_s1", "h_pair", "h_triple", "w_pair", "w_triple"]
CONTEXT = ["logN", "logP", "is_binary", "is_integer", "is_positive", "y_is_label"]


def _order_max(comps, P, order):
    out = np.zeros(P)
    for S, v in comps.items():
        if len(S) == order:
            for a in S:
                out[a] = max(out[a], v)
    return out


def raw_scores(X, y, seed=0):
    n, P = X.shape
    Xc, yc = X - X.mean(0), y - y.mean()
    sd = np.sqrt((Xc ** 2).sum(0) * (yc @ yc)) + 1e-300
    corr = np.abs(Xc.T @ yc) / sd
    sp = np.array([abs(spearmanr(X[:, a], y).correlation) if X[:, a].std() > 0 else 0.0 for a in range(P)])
    mi = mutual_info_regression(X, y, n_neighbors=3, random_state=seed)
    m = fit_surrogate(X, y, seed=seed)
    imp = gain_importance(m, P)
    S = shap_interactions(m, X)
    main = np.diag(S).copy()
    inter = S.sum(1) - main
    ch = anova_components(m, X, imp, seed=seed)
    cw_u = walsh_components(X, y, threshold="universal")
    cw_m = walsh_components(X, y)
    s_h = Filtration(P, ch).s1 if ch else np.zeros(P)
    s_w = Filtration(P, cw_m).s1
    s_t = Filtration(P, merge_components(ch, cw_u)).s1
    terms = candidate_terms(P)
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-12)
    Z = build_matrix(Xs, terms)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    beta = np.abs(_ridge_dual(Z, y))
    rl = np.zeros(P)
    for k, t in enumerate(terms):
        for a in t:
            rl[a] = max(rl[a], beta[k])
    sc = np.c_[corr, sp, mi, imp, main, inter, main + inter, rl, s_h, s_w, s_t,
               _order_max(ch, P, 2), _order_max(ch, P, 3), _order_max(cw_m, P, 2), _order_max(cw_m, P, 3)]
    return np.nan_to_num(sc)


def evidence_matrix(X, y, seed=0):
    """(P, F) token features."""
    n, P = X.shape
    sc = raw_scores(X, y, seed)
    mx = sc.max(0, keepdims=True)
    val = sc / np.where(mx > 0, mx, 1.0)
    rank = (np.argsort(np.argsort(-sc, axis=0, kind="stable"), axis=0, kind="stable") / max(P - 1, 1))
    ctx = np.c_[np.full(P, np.log(n) / 7), np.full(P, np.log(P) / 5),
                [len(np.unique(X[:, a])) <= 2 for a in range(P)],
                [np.allclose(X[:, a], np.round(X[:, a])) for a in range(P)],
                X.min(0) > 0, np.full(P, len(np.unique(y)) <= 2)].astype(float)
    return np.c_[val, rank, ctx].astype(np.float32)


FEATURE_NAMES = [f"v_{s}" for s in SCORE_NAMES] + [f"r_{s}" for s in SCORE_NAMES] + CONTEXT
