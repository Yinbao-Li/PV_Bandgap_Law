"""Phase 2: C3 screening + symbolic regression on real perovskite / band-gap data.

Datasets (built by scripts/data/featurize_phase2.py):

bartel    576 ABX3, target +1 perovskite / -1 not.  Test set = Bartel's own
          held-out compounds (is_train == -1, 116 of 576); the training pool is subsampled to
          N (stratified).  Known answer: tau = rX/rB - nA (nA - (rA/rB)/ln(rA/rB)),
          which uses the descriptors {nA, rA, rB, rX}.
hoip      1,346 hybrid perovskites, target HSE06 gap.  split 'group': 20% of the
          cation-B-X formulas held out (polymorphs never straddle the split);
          split 'loo_Sn': all Sn compounds held out.
expt_gap  4,604 compositions, target experimental gap; split 'random' 20% test.

Every screen ranks the descriptors on the training set only and keeps the top
k ('none' keeps all); SISSO-lite (and optionally PySR) then fits the selected
descriptors.  A GBM on all descriptors gives the accuracy ceiling.

Bartel metrics: test accuracy of the fitted descriptor with the threshold chosen
on the training set; |Spearman| between the descriptor and tau over all 576
compounds (tau-equivalence); recall / precision of tau's four descriptors in
the formula; whether rX/rB and nA^2 appear as features (the two tau pieces that
the {*, /} operator space can build).  Gap metrics: test R^2 and MAE.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from .screen import screen_scores, top_k
from .sisso_lite import SissoLite
from .surrogate import fit_surrogate, predict as gbm_predict

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAU_VARS = ("nA", "rA", "rB", "rX")
SCREENS_REAL = ("none", "corr", "mi", "gbm", "shap", "ridge_lib", "topo", "shap_topo", "oracle")
_CACHE = {}


def load(name):
    if name not in _CACHE:
        meta = json.loads((PROC / "meta.json").read_text())[name]
        df = pd.read_csv(PROC / f"{name}.csv")
        _CACHE[name] = (df, meta["features"], meta["target"])
    return _CACHE[name]


def make_split(dataset, split, N, seed):
    """Return train indices (subsampled to N; 0 = whole pool) and test indices."""
    df, feat, target = load(dataset)
    rng = np.random.default_rng(10_000 + seed)
    n = len(df)
    if dataset == "bartel":
        pool, test = np.flatnonzero(df.is_train == 1), np.flatnonzero(df.is_train != 1)
    elif split == "group":
        g = df["formula"].values
        ug = np.unique(g)
        tg = rng.choice(ug, size=int(round(0.2 * len(ug))), replace=False)
        test = np.flatnonzero(np.isin(g, tg))
        pool = np.setdiff1d(np.arange(n), test)
    elif split.startswith("loo_"):
        el = split[4:]
        test = np.flatnonzero(df["B"].values == el)
        pool = np.setdiff1d(np.arange(n), test)
    elif split == "random":
        perm = rng.permutation(n)
        test, pool = np.sort(perm[: n // 5]), np.sort(perm[n // 5:])
    else:
        raise ValueError(split)
    if N and N < len(pool):
        if dataset == "bartel":                       # stratified
            y = df[target].values[pool]
            tr = []
            for c in np.unique(y):
                idx = pool[y == c]
                tr.append(rng.choice(idx, size=max(2, int(round(N * len(idx) / len(pool)))), replace=False))
            pool = np.sort(np.concatenate(tr))
        else:
            pool = np.sort(rng.choice(pool, size=N, replace=False))
    return pool, test


def _thr_acc(s_tr, y_tr, s_te, y_te):
    """Best threshold (and direction) on train; accuracy on test."""
    cand = np.unique(s_tr)
    best = (-1, 0.0, 1)
    for sgn in (1, -1):
        for c in cand:
            a = np.mean(np.where(sgn * (s_tr - c) > 0, 1, -1) == y_tr)
            if a > best[0]:
                best = (a, c, sgn)
    _, c, sgn = best
    return float(np.mean(np.where(sgn * (s_te - c) > 0, 1, -1) == y_te)), float(best[0])


def _abs_spear(a, b):
    if not np.all(np.isfinite(a)) or np.std(a) < 1e-12:
        return 0.0
    return float(abs(spearmanr(a, b).correlation))


def _tau_pieces(feat, monos):
    ix = {f: f"x{feat.index(f)}" for f in TAU_VARS}
    ratio = frozenset([(ix["rX"], 1.0), (ix["rB"], -1.0)])
    ratio_inv = frozenset([(ix["rX"], -1.0), (ix["rB"], 1.0)])
    nA2 = frozenset([(ix["nA"], 2.0)])
    return dict(has_rX_rB=float(ratio in monos or ratio_inv in monos), has_nA2=float(nA2 in monos))


def _readable(formula, feat):
    import re
    return re.sub(r"x(\d+)", lambda m: feat[int(m.group(1))], formula)


def run_one_real(dataset, split, N, seed, screens=SCREENS_REAL, k=10, sisso_caps=(100, 300, 1000),
                 pysr_iters=(), pysr_screens=("none", "shap", "topo", "shap_topo"),
                 n_sis=30, D=3, verbose=False):
    df, feat, target = load(dataset)
    X_all = df[feat].values.astype(float)
    y_all = df[target].values.astype(float)
    tr, te = make_split(dataset, split, N, seed)
    X, y, Xt, yt = X_all[tr], y_all[tr], X_all[te], y_all[te]
    P = X.shape[1]
    names = [f"x{a}" for a in range(P)]
    base = dict(dataset=dataset, split=split, N=int(N), n_train=len(tr), n_test=len(te),
                seed=int(seed), P=P, k=k)
    is_cls = dataset == "bartel"
    tau_idx = np.array([feat.index(f) for f in TAU_VARS]) if is_cls else None
    rows = []

    def metrics(yhat_tr, yhat_te, yhat_all, used, monos):
        out = dict(test_r2=float(r2_score(yt, yhat_te)) if np.all(np.isfinite(yhat_te)) else None,
                   test_mae=float(np.mean(np.abs(yt - yhat_te))) if np.all(np.isfinite(yhat_te)) else None,
                   n_used=len(used))
        if is_cls:
            ok = np.all(np.isfinite(yhat_tr)) and np.all(np.isfinite(yhat_te))
            acc, acc_tr = _thr_acc(yhat_tr, y, yhat_te, yt) if ok else (None, None)
            tv = set(tau_idx.tolist())
            u = set(used)
            out.update(test_acc=acc, train_acc=acc_tr,
                       tau_spearman=_abs_spear(yhat_all, df["tau"].values) if yhat_all is not None else None,
                       tau_var_recall=len(u & tv) / 4.0,
                       tau_var_precision=(len(u & tv) / len(u)) if u else 0.0,
                       **(_tau_pieces(feat, monos) if monos is not None else {}))
        return out

    # GBM ceiling on all descriptors
    t = time.time()
    g = fit_surrogate(X, y, seed=seed)
    rows.append(dict(base, screen="all", engine="gbm", budget=0, time_s=time.time() - t,
                     **metrics(gbm_predict(g, X), gbm_predict(g, Xt), gbm_predict(g, X_all),
                               list(range(P)), None)))

    for sc in screens:
        if sc == "oracle" and not is_cls:
            continue
        t = time.time()
        prob = SimpleNamespace(true_vars=tau_idx) if is_cls else None
        s = screen_scores(sc, X, y, seed=seed, problem=prob)
        t_screen = time.time() - t
        sel = np.arange(P) if sc == "none" else top_k(s, k)
        rec = {}
        if is_cls:
            rank = np.argsort(-s, kind="stable")
            rec = {f"screen_tau_recall@{kk}": (1.0 if sc == "none" else float(np.isin(tau_idx, rank[:kk]).mean()))
                   for kk in (5, 10)}
            rec["screen_tau_recall"] = float(np.isin(tau_idx, sel).mean())
        sn = [names[a] for a in sel]
        for cap in sisso_caps:
            try:
                m = SissoLite(m_cap=cap, n_sis=n_sis, D=D).fit(X[:, sel], y, sn)
                feats_ = m.models[-1]["features"]
                monos = {f["mono"] for f in feats_ if f["mono"] is not None}
                used = sorted({int(sel[v]) for f in feats_ for v in f["vars"]})
                with np.errstate(all="ignore"):
                    yh = [m.predict(A[:, sel], names=sn) for A in (X, Xt, X_all)]
                row = dict(base, screen=sc, engine="sisso", budget=cap, n_selected=len(sel),
                           n_features=m.n_features, time_s=m.time_s + t_screen, time_screen=t_screen,
                           formula=_readable(m.formula(), feat), selected=[feat[a] for a in sel],
                           **rec, **metrics(*yh, used, monos))
            except Exception as e:  # a degenerate subsample must not kill the config
                row = dict(base, screen=sc, engine="sisso", budget=cap, error=repr(e))
            rows.append(row)
            if verbose:
                print(f"  {sc:9s} sisso {cap:5d} r2={row.get('test_r2')} acc={row.get('test_acc')} "
                      f"tau_rho={row.get('tau_spearman')} t={row.get('time_s', 0):.1f}s | {row.get('formula')}",
                      flush=True)
        if sc in pysr_screens and pysr_iters:
            from .pipeline_c3 import run_pysr
            for it in pysr_iters:
                r = run_pysr(X[:, sel], y, X_all[:, sel], sn, it, seed)
                ya = r["yhat"]
                row = dict(base, screen=sc, engine="pysr", budget=it, n_selected=len(sel),
                           time_s=r["time_s"] + t_screen, time_screen=t_screen,
                           formula=_readable(r["expr"], [feat[a] for a in sel]), selected=[feat[a] for a in sel], **rec,
                           **metrics(ya[tr], ya[te], ya, r["used"], r["monos"]))
                rows.append(row)
                if verbose:
                    print(f"  {sc:9s} pysr  {it:5d} r2={row.get('test_r2')} acc={row.get('test_acc')} "
                          f"t={row['time_s']:.1f}s | {row['formula']}", flush=True)
    return rows
