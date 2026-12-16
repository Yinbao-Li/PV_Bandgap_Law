"""GBM surrogate and Friedman-H style interaction scores for 1-3 variables.

For a subset S the partial dependence PD_S(x_S) = E_{x_-S}[f(x_S, x_-S)] is
estimated on n_eval evaluation points, averaging over
n_bg background rows (Friedman & Popescu 2008).  The pure k-way component is
obtained by inclusion-exclusion of centred PDs:

    c_a   = PD_a
    c_ab  = PD_ab - PD_a - PD_b
    c_abc = PD_abc - PD_ab - PD_ac - PD_bc + PD_a + PD_b + PD_c

and its strength is the unnormalised H^2 expressed as a share of Var(f):
    s_S = Var_eval(c_S) / Var(f).
Friedman's normalised H^2 divides by Var(PD_S) instead; that ratio is unstable
when PD_S is ~0, which is exactly the parity case, so we use the share.

To bound the cost, pairs are computed within the top ``pair_pool`` descriptors by
GBM gain and triples within the top ``triple_pool`` (as in the plan: only
triples of descriptors that rank high in the surrogate).  Descriptors the
surrogate never splits on have exactly zero components and are skipped.
"""
from __future__ import annotations

import itertools
import numpy as np
import xgboost as xgb

GBM_PARAMS = dict(
    n_estimators=600, max_depth=4, learning_rate=0.05, subsample=0.8,
    colsample_bytree=1.0, min_child_weight=1.0, reg_lambda=1.0,
    tree_method="hist", early_stopping_rounds=40,
)


def fit_surrogate(X, y, seed=0, nthread=1, params=None):
    p = dict(GBM_PARAMS)
    if params:
        p.update(params)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_val = max(10, int(0.2 * len(y)))
    va, tr = idx[:n_val], idx[n_val:]
    model = xgb.XGBRegressor(**p, n_jobs=nthread, random_state=int(seed))
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return model


def _iter_range(model):
    bi = getattr(model, "best_iteration", None)
    return (0, int(bi) + 1) if bi is not None else (0, 0)


def predict(model, X):
    return model.get_booster().inplace_predict(X, iteration_range=_iter_range(model))


def gain_importance(model, P):
    sc = model.get_booster().get_score(importance_type="total_gain")
    imp = np.zeros(P)
    for k, v in sc.items():
        imp[int(k[1:])] = v
    return imp


def shap_interactions(model, X):
    """Mean |SHAP interaction| matrix (P x P); diagonal = main effects."""
    dm = xgb.DMatrix(X)
    phi = model.get_booster().predict(dm, pred_interactions=True,
                                      iteration_range=_iter_range(model))
    A = np.abs(phi[:, :-1, :-1]).mean(axis=0)
    off = A + A.T - np.diag(np.diag(A))  # phi_ab + phi_ba for a != b
    np.fill_diagonal(off, np.diag(A))
    return off


def _pd_batch(model, X_eval, X_bg, subsets, batch_rows=200_000, predict_fn=None):
    """Centred PD vectors (len n_eval) for each subset."""
    predict_fn = predict_fn or (lambda A: predict(model, A))
    ne, nb = len(X_eval), len(X_bg)
    base = np.tile(X_bg, (ne, 1))  # (ne*nb, P): row e*nb+j = bg_j
    rep = np.repeat(np.arange(ne), nb)
    per = max(1, batch_rows // (ne * nb))
    out = []
    for i in range(0, len(subsets), per):
        chunk = subsets[i:i + per]
        arr = np.tile(base, (len(chunk), 1))
        for c, S in enumerate(chunk):
            rows = slice(c * ne * nb, (c + 1) * ne * nb)
            S = list(S)
            arr[rows, S] = X_eval[rep][:, S]
        pred = np.asarray(predict_fn(arr)).reshape(len(chunk), ne, nb).mean(axis=2)
        out.extend(pred - pred.mean(axis=1, keepdims=True))
    return out


def anova_components(model, X, imp=None, pair_pool=30, triple_pool=20,
                     n_eval=40, n_bg=40, seed=0, max_order=3, predict_fn=None):
    """Return dict frozenset(S) -> s_S (share of Var f) for |S| <= max_order.
    ``predict_fn`` lets any surrogate (e.g. the Transformer) be used; then
    ``imp`` must be given."""
    P = X.shape[1]
    rng = np.random.default_rng(seed)
    predict_fn = predict_fn or (lambda A: predict(model, A))
    if imp is None:
        imp = gain_importance(model, P)
    used = np.where(imp > 0)[0]
    order = used[np.argsort(-imp[used], kind="stable")]
    p2 = sorted(order[:pair_pool].tolist())
    p3 = sorted(order[:min(triple_pool, pair_pool)].tolist())

    n = len(X)
    ev = X[rng.choice(n, min(n_eval, n), replace=False)]
    bg = X[rng.choice(n, min(n_bg, n), replace=False)]
    varf = float(np.var(predict_fn(X)))
    if varf <= 0:
        return {}

    singles = [(a,) for a in sorted(used.tolist())]
    pairs = list(itertools.combinations(p2, 2))
    triples = list(itertools.combinations(p3, 3)) if max_order >= 3 else []
    subsets = singles + pairs + triples
    pds = dict(zip(subsets, _pd_batch(model, ev, bg, subsets, predict_fn=predict_fn)))

    comps = {}
    for S in singles:
        comps[frozenset(S)] = float(np.var(pds[S]) / varf)
    for a, b in pairs:
        c = pds[(a, b)] - pds[(a,)] - pds[(b,)]
        comps[frozenset((a, b))] = float(np.var(c) / varf)
    for a, b, d in triples:
        c = (pds[(a, b, d)] - pds[(a, b)] - pds[(a, d)] - pds[(b, d)]
             + pds[(a,)] + pds[(b,)] + pds[(d,)])
        comps[frozenset((a, b, d))] = float(np.var(c) / varf)
    return comps
