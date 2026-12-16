"""Descriptor screens for C3: score every descriptor, keep the top k, hand
those to the symbolic regressor (SISSO-lite / PySR).

none      : all P descriptors (no screening)
corr      : |Pearson(x_a, y)|
mi        : kNN mutual information
gbm       : GBM total gain
shap      : mean |SHAP| incl. interactions (row sums of the interaction matrix)
ridge_lib : ridge on the full product library (linear + pairs + triples, the
            strongest baseline of phase 1b); score = max |beta| over terms with a
gbm_h     : synergy complex from GBM Friedman-H; score = closed vertex score
walsh     : synergy complex from Walsh contrasts; score = closed vertex score
            (a vertex enters when any simplex containing it enters, so the
            descriptors of a pure 3-way term are kept)
topo      : one synergy complex from both estimators: f(sigma) uses, for every
            simplex, the larger of its GBM-H share and its Walsh share
            (Walsh with the universal threshold, so that the ~10^5 null triples
            do not lift every vertex).  GBM-H sees the continuous products and
            ratios that median-binarisation flattens; Walsh sees parity, which
            the GBM cannot.  Primary screen; gbm_h and walsh are its ablations.
shap_topo : union of the SHAP and topo rankings (best rank in either list;
            phase 1d): SHAP for continuous products / ratios, topo for parity.
oracle   : the true descriptors, padded with random others to k
attn      : learned fusion of all the above (multi-head attention over descriptor
            tokens, meta-trained on synthetic tasks; attn_screen.py, phase 3a);
            attn_mlp / fuse_lr are its no-attention / linear ablations.
            Suffix @lodo / @all (phase 3b): models meta-trained also on real
            descriptor matrices with synthetic targets, leaving out the dataset
            being screened (@lodo) or including its X but not its labels (@all)
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import mutual_info_regression

from .library import candidate_terms, build_matrix
from .interaction import walsh_components
from .synergy import Filtration
from .surrogate import fit_surrogate, gain_importance, anova_components, shap_interactions

SCREENS = ("none", "corr", "mi", "gbm", "shap", "ridge_lib", "gbm_h", "walsh", "topo", "shap_topo", "oracle")
LEARNED = ("attn", "attn_mlp", "fuse_lr")


def merge_components(*cs):
    """Per-simplex max of several component dicts."""
    out = {}
    for c in cs:
        for s, v in c.items():
            out[s] = max(out.get(s, 0.0), v)
    return out


def _ridge_dual(Z, y, lams=np.logspace(-2, 4, 13)):
    """Ridge for n << p through the n x n kernel; lambda by GCV."""
    n = len(y)
    K = Z @ Z.T
    w, V = np.linalg.eigh(K)
    w = np.maximum(w, 0)
    Vy = V.T @ (y - y.mean())
    best = None
    for lam in lams:
        lam_n = lam * n
        h = w / (w + lam_n)
        resid = (y - y.mean()) - V @ (h * Vy)
        gcv = np.mean(resid ** 2) / (1 - h.sum() / n) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, lam_n)
    alpha = V @ (Vy / (w + best[1]))
    return Z.T @ alpha


def screen_scores(name, X, y, seed=0, problem=None):
    P = X.shape[1]
    if name == "none":
        return np.ones(P)
    if name == "corr":
        Xc, yc = X - X.mean(0), y - y.mean()
        return np.abs(Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(0) * (yc @ yc)) + 1e-300)
    if name == "mi":
        return mutual_info_regression(X, y, n_neighbors=3, random_state=seed)
    if name in ("gbm", "shap", "gbm_h", "topo", "shap_topo"):
        m = fit_surrogate(X, y, seed=seed)
        imp = gain_importance(m, P)
        if name == "gbm":
            return imp
        if name == "shap":
            return shap_interactions(m, X).sum(axis=1)
        comps = anova_components(m, X, imp, seed=seed)
        if name in ("topo", "shap_topo"):
            comps = merge_components(comps, walsh_components(X, y, threshold="universal"))
        s_topo = Filtration(P, comps).s1
        if name == "shap_topo":
            return rank_union(shap_interactions(m, X).sum(axis=1), s_topo)
        return s_topo
    if name == "ridge_lib":
        terms = candidate_terms(P)
        Z = build_matrix((X - X.mean(0)) / X.std(0), terms)
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
        beta = np.abs(_ridge_dual(Z, y))
        sc = np.zeros(P)
        for m_, t in enumerate(terms):
            for a in t:
                sc[a] = max(sc[a], beta[m_])
        return sc
    if name == "walsh":
        return Filtration(P, walsh_components(X, y)).s1
    base, _, variant = name.partition("@")       # e.g. attn@lodo, fuse_lr@all (phase 3b)
    if base in ("attn", "attn_mlp", "fuse_lr"):
        from .attn_screen import learned_scores
        return learned_scores({"attn": "attn", "attn_mlp": "mlp", "fuse_lr": "lr"}[base], X, y, seed=seed,
                              variant=variant)
    if name == "oracle":
        sc = np.random.default_rng(seed).uniform(0, 0.5, P)
        sc[problem.true_vars] = 1.0
        return sc
    raise ValueError(name)


def rank_union(*scores):
    """Union of rankings: a descriptor's score is its best rank in any list, so
    top-k alternates between the lists (ties broken by the summed rank)."""
    P = len(scores[0])
    ranks = np.array([np.argsort(np.argsort(-s, kind="stable"), kind="stable") for s in scores])
    return -(ranks.min(0) + ranks.sum(0) / (len(scores) * P + 1.0))


def top_k(scores, k):
    return np.sort(np.argsort(-scores, kind="stable")[:k])
