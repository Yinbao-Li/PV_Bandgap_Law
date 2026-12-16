"""Phase 1c: does screening descriptors with the synergy complex help a
symbolic regressor find the formula at a fixed compute budget (C3 / H3)?

For every screen: score descriptors on the training set, keep the top k
(all P for 'none'), then run
  * SISSO-lite at several feature-space budgets (m_cap), and
  * PySR at several iteration budgets (optional; needs Julia),
on the selected descriptors.  The same training data, k and budgets are used
for every screen; the score is computed on a fresh noise-free test set.

Recovery of a true term = a feature / additive term of the final formula
whose monomial over atoms {x_a, log(x_a)} equals the true term's monomial (up to
a constant factor).
"""
from __future__ import annotations

import time
import numpy as np
from sklearn.metrics import r2_score

from .synth_ops import OpsConfig, make_ops_dataset
from .screen import SCREENS, screen_scores, top_k
from .sisso_lite import SissoLite

PYSR_SCREENS = ("none", "gbm", "ridge_lib", "topo", "oracle")


def _var_prf(used, true):
    used, true = set(used), set(true)
    tp = len(used & true)
    p = tp / len(used) if used else 0.0
    r = tp / len(true)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _score(prob, found_monos, used_vars, yhat_test, y_test_clean):
    truth = [t["mono"] for t in prob.terms]
    rec = [m in found_monos for m in truth]
    p, r, f1 = _var_prf(used_vars, prob.true_vars)
    r2 = float(r2_score(y_test_clean, yhat_test)) if np.all(np.isfinite(yhat_test)) else -np.inf
    out = dict(term_recall=float(np.mean(rec)), all_terms=float(all(rec)),
               var_precision=p, var_recall=r, var_f1=f1, test_r2=r2,
               solved=float(r2 >= 0.99))
    for t, ok in zip(prob.terms, rec):
        out[f"rec_{t['kind']}"] = float(ok)
    return out


# ------------------------------------------------------------------ PySR
_PYSR = None


def _pysr_monos(expr, names):
    """Monomials (frozenset of (atom, power)) of the additive terms of a sympy expr."""
    import sympy as sp
    monos = set()
    sym2name = {sp.Symbol(f"x{i}"): nm for i, nm in enumerate(names)}
    for term in sp.Add.make_args(sp.expand(expr)):
        _, rest = term.as_coeff_Mul()
        if rest == 1:
            continue
        d, ok = {}, True
        for base, e in rest.as_powers_dict().items():
            if base in sym2name:
                atom = sym2name[base]
            elif isinstance(base, sp.log) and base.args[0] in sym2name:
                atom = f"log({sym2name[base.args[0]]})"
            else:
                ok = False
                break
            try:
                d[atom] = d.get(atom, 0.0) + float(e)
            except TypeError:
                ok = False
                break
        if ok:
            monos.add(frozenset((a, p) for a, p in d.items() if p != 0))
    return monos


def run_pysr(Xs, y, Xt, names, niterations, seed):
    import pysr
    import sympy as sp
    m = pysr.PySRRegressor(
        niterations=niterations, binary_operators=["+", "-", "*", "/"],
        unary_operators=["log", "sqrt"], maxsize=30, deterministic=True,
        parallelism="serial", random_state=int(seed), verbosity=0, progress=False,
        temp_equation_file=True, timeout_in_seconds=600)
    t = time.time()
    m.fit(Xs, y)
    dt = time.time() - t
    expr = m.sympy()
    used = sorted({int(str(s)[1:]) for s in expr.free_symbols})
    yhat = np.asarray(m.predict(Xt), float)
    return dict(expr=str(expr), monos=_pysr_monos(expr, names),
                used=[int(names[i][1:]) for i in used], yhat=yhat, time_s=dt)


# ------------------------------------------------------------------ one config
def run_one_c3(cfg: OpsConfig, screens=SCREENS, k=10, sisso_caps=(100, 300, 1000),
               pysr_iters=(), pysr_screens=PYSR_SCREENS, n_sis=30, D=3, verbose=False):
    d = make_ops_dataset(cfg)
    prob, X, y = d["problem"], d["X"], d["y"]
    Xt, ytc = d["X_test"], d["y_test_clean"]
    base = dict(cfg.to_dict(), template=cfg.template, k=k)
    rows = []
    for sc in screens:
        t = time.time()
        s = screen_scores(sc, X, y, seed=cfg.seed, problem=prob)
        t_screen = time.time() - t
        sel = np.arange(cfg.P) if sc == "none" else top_k(s, k)
        rank = np.argsort(-s, kind="stable")
        rec = {f"screen_recall@{kk}": float(np.isin(prob.true_vars, rank[:kk]).mean())
               for kk in (5, 10, 15)}
        if sc == "none":
            rec = {kk: 1.0 for kk in rec}
        par = [t_["vars"] for t_ in prob.terms if t_["kind"] in ("parity", "triple")][0]
        rec["screen_has_triple"] = float(np.isin(par, sel).all())
        names = [f"x{a}" for a in sel]
        for cap in sisso_caps:
            m = SissoLite(m_cap=cap, n_sis=n_sis, D=D).fit(X[:, sel], y, names)
            feats = m.models[-1]["features"]
            monos = {f["mono"] for f in feats if f["mono"] is not None}
            used = sorted({int(sel[v]) for f in feats for v in f["vars"]})
            yhat = m.predict(Xt[:, sel], names=names)
            row = dict(base, screen=sc, engine="sisso", budget=cap, n_selected=len(sel),
                       n_features=m.n_features, time_s=m.time_s + t_screen,
                       time_screen=t_screen, formula=m.formula(), **rec,
                       **_score(prob, monos, used, yhat, ytc))
            rows.append(row)
            if verbose:
                print(f"  {sc:9s} sisso cap={cap:5d} solved={row['solved']:.0f} "
                      f"terms={row['term_recall']:.2f} R2={row['test_r2']:.3f} "
                      f"feats={m.n_features:.2e} t={row['time_s']:.1f}s", flush=True)
        if sc in pysr_screens:
            for it in pysr_iters:
                r = run_pysr(X[:, sel], y, Xt[:, sel], names, it, cfg.seed)
                row = dict(base, screen=sc, engine="pysr", budget=it, n_selected=len(sel),
                           n_features=np.nan, time_s=r["time_s"] + t_screen,
                           time_screen=t_screen, formula=r["expr"], **rec,
                           **_score(prob, r["monos"], r["used"], r["yhat"], ytc))
                rows.append(row)
                if verbose:
                    print(f"  {sc:9s} pysr  it={it:4d} solved={row['solved']:.0f} "
                          f"terms={row['term_recall']:.2f} R2={row['test_r2']:.3f} "
                          f"t={row['time_s']:.1f}s", flush=True)
    return rows
