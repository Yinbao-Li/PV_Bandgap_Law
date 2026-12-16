"""SISSO-lite: SIS + l0 symbolic regression over a rung-2 operator space.

A compact re-implementation of the SISSO recipe (Ouyang et al. 2018) for the
phase-1c benchmark, not the reference Fortran code:

* rung 1: unary {id, sq, sqrt, log, inv} on each descriptor, binary
  {*, /} on each descriptor pair;
* rung 2: binary {*, /} between rung-<=1 features.  Sums are left to the
  D-dimensional linear model: with + and - inside features, two-term
  composites such as (x0/x1 - log x3) outrank every pure term in SIS and the
  true terms never reach the l0 step (``ops1`` / ``ops2`` restore them).  The rung-1 features
  that enter rung 2 are pre-screened by |corr(phi, y)| down to ``m_cap``
  (the compute budget): feature-space size ~ 5 m_cap^2 / 2;
* SIS: for dimension d = 1..D, keep the ``n_sis`` features most correlated
  with the current residual; l0: exhaustive least squares over all d-subsets
  of the SIS union.

Rung-2 correlations are never materialised feature by feature: for * and /
the needed moments are matrix products (F*r)^T F, (F^2)^T (F^2), F^T F, ..., so
millions of candidate features cost a few BLAS calls.

Each feature carries its descriptor set and, when it is a monomial over atoms
x_a / log(x_a), a canonical monomial key, so recovered terms are matched to the
truth exactly (up to a constant factor).
"""
from __future__ import annotations

import itertools
import time
import numpy as np


def _mono_mul(m1, m2, sign=1.0):
    if m1 is None or m2 is None:
        return None
    d = dict(m1)
    for a, p in m2:
        d[a] = d.get(a, 0.0) + sign * p
    return frozenset((a, p) for a, p in d.items() if abs(p) > 1e-12)


def _mono_pow(m, k):
    return None if m is None else frozenset((a, p * k) for a, p in m)


def rung1(X, names=None, ops=("add", "sub", "mul", "div")):
    """Primary + rung-1 features: values (n, m) and meta list."""
    n, k = X.shape
    names = names or [f"x{a}" for a in range(k)]
    cols, meta = [], []

    def add(v, name, vars_, mono):
        if np.all(np.isfinite(v)) and v.std() > 1e-10:
            cols.append(v)
            meta.append(dict(name=name, vars=frozenset(vars_), mono=mono))

    for a in range(k):
        x, nm = X[:, a], names[a]
        pos = np.all(x > 0)
        two_valued = len(np.unique(x)) <= 2
        add(x, nm, [a], frozenset([(nm, 1.0)]))
        if not two_valued:
            add(x ** 2, f"{nm}^2", [a], frozenset([(nm, 2.0)]))
            if pos:
                add(np.sqrt(x), f"sqrt({nm})", [a], frozenset([(nm, 0.5)]))
                add(np.log(x), f"log({nm})", [a], frozenset([(f"log({nm})", 1.0)]))
            if np.all(np.abs(x) > 1e-8):
                add(1.0 / x, f"(1/{nm})", [a], frozenset([(nm, -1.0)]))
    for a, b in itertools.combinations(range(k), 2):
        xa, xb, na, nb = X[:, a], X[:, b], names[a], names[b]
        ma, mb = frozenset([(na, 1.0)]), frozenset([(nb, 1.0)])
        if "add" in ops:
            add(xa + xb, f"({na}+{nb})", [a, b], None)
        if "sub" in ops:
            add(xa - xb, f"({na}-{nb})", [a, b], None)
        if "mul" in ops:
            add(xa * xb, f"({na}*{nb})", [a, b], _mono_mul(ma, mb))
        if "div" not in ops:
            continue
        if np.all(np.abs(xb) > 1e-8):
            add(xa / xb, f"({na}/{nb})", [a, b], _mono_mul(ma, mb, -1))
        if np.all(np.abs(xa) > 1e-8):
            add(xb / xa, f"({nb}/{na})", [a, b], _mono_mul(mb, ma, -1))
    return np.column_stack(cols), meta


def _abs_corr(F, r):
    Fc = F - F.mean(0)
    return np.abs(Fc.T @ r) / (np.sqrt((Fc ** 2).sum(0)) * np.sqrt(r @ r) + 1e-300)


class SissoLite:
    def __init__(self, m_cap=300, n_sis=30, D=3, ops2=("mul", "div"), ops1=("mul", "div")):
        self.m_cap, self.n_sis, self.D = m_cap, n_sis, D
        self.ops2, self.ops1 = tuple(ops2), tuple(ops1)

    # --------------------------------------------------------------- rung 2
    def _rung2_top(self, r, top):
        """Top-`top` rung-2 candidates by |corr| with residual r, from moments."""
        F, n = self.F2in, self.n
        rc = (r - r.mean()) / (r.std() + 1e-300)
        cands = []
        mu = F.mean(0)
        S = F.T @ F / n
        cov = S - np.outer(mu, mu)
        var = np.diag(cov)
        dr = rc @ F / n                       # E[r * f_i]
        iu = np.triu_indices(len(mu), 1)
        # + and -
        for op, sgn in (("add", 1.0), ("sub", -1.0)):
            if op not in self.ops2:
                continue
            v =var[:, None] + var[None, :] + 2 * sgn * cov
            c = (dr[:, None] + sgn * dr[None, :]) / np.sqrt(np.maximum(v, 1e-300))
            c = np.where(v > 1e-10, np.abs(c), 0.0)[iu]
            cands.append((op, c, iu))
        # *
        Fr = F * rc[:, None]
        dm = Fr.T @ F / n
        m2 = (F ** 2).T @ (F ** 2) / n
        v = m2 - S ** 2
        c = np.where(v > 1e-10, np.abs(dm) / np.sqrt(np.maximum(v, 1e-300)), 0.0)[iu]
        cands.append(("mul", c, iu))
        # /  (i / j), only denominators bounded away from 0
        ok = self.G_ok
        if ok.any() and "div" in self.ops2:
            G = self.G
            dd = Fr.T @ G / n
            md = F.T @ G / n
            v = (F ** 2).T @ (G ** 2) / n - md ** 2
            c = np.where((v > 1e-10) & ok[None, :], np.abs(dd) / np.sqrt(np.maximum(v, 1e-300)), 0.0)
            np.fill_diagonal(c, 0.0)
            idx = np.nonzero(c > 0)
            cands.append(("div", c[idx], idx))
        out = []
        for op, c, (ii, jj) in cands:
            c = np.nan_to_num(c)
            if len(c) == 0:
                continue
            k = min(top, len(c))
            sel = np.argpartition(-c, k - 1)[:k]
            out += [(float(c[s]), op, int(ii[s]), int(jj[s])) for s in sel]
        return out

    def _make2(self, op, i, j):
        a, b = self.F2in[:, i], self.F2in[:, j]
        ma, mb = self.meta2in[i], self.meta2in[j]
        val = {"add": a + b, "sub": a - b, "mul": a * b, "div": a / b}[op]
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
        mono = {"mul": _mono_mul(ma["mono"], mb["mono"]),
                "div": _mono_mul(ma["mono"], mb["mono"], -1)}.get(op)
        return val, dict(name=f"({ma['name']}{sym}{mb['name']})", vars=ma["vars"] | mb["vars"], mono=mono)

    # --------------------------------------------------------------- fit
    def fit(self, X, y, names=None):
        t0 = time.time()
        self.n = len(y)
        F1, meta1 = rung1(X, names, self.ops1)
        c1 = _abs_corr(F1, y - y.mean())
        order = np.argsort(-c1, kind="stable")[:self.m_cap]
        self.F2in, self.meta2in = F1[:, order], [meta1[i] for i in order]
        self.G_ok = np.all(np.abs(self.F2in) > 1e-6 * (np.abs(self.F2in).max(0) + 1e-300), axis=0)
        self.G = np.where(self.G_ok[None, :], 1.0 / np.where(self.F2in == 0, 1.0, self.F2in), 0.0)
        m = len(order)
        # rung<=1 + rung 2 (+, -, * on unordered pairs; / on ordered pairs)
        n_sym = sum(o in self.ops2 for o in ("add", "sub", "mul")) * m * (m - 1) / 2
        n_div = int(self.G_ok.sum()) * (m - 1) if "div" in self.ops2 else 0
        self.n_features = F1.shape[1] + int(n_sym + n_div)
        U_val, U_meta, seen = [], [], set()
        resid = y - y.mean()
        self.models = []
        for d in range(1, self.D + 1):
            # SIS over rung<=1 and rung 2 against the residual
            cand = [(float(c), "r1", int(i), -1) for i, c in enumerate(_abs_corr(F1, resid))]
            cand += self._rung2_top(resid, self.n_sis * 3)
            cand.sort(key=lambda t: -t[0])
            added = 0
            for c, op, i, j in cand:
                if added >= self.n_sis:
                    break
                if op == "r1":
                    val, meta = F1[:, i], meta1[i]
                else:
                    val, meta = self._make2(op, i, j)
                if not np.all(np.isfinite(val)) or val.std() < 1e-10:
                    continue
                key = meta["mono"] if meta["mono"] is not None else round(c, 10)
                if key in seen:
                    continue
                seen.add(key)
                U_val.append(val)
                U_meta.append(meta)
                added += 1
            best = self._l0(np.column_stack(U_val), y, d)
            coef, idx, rmse = best
            self.models.append(dict(D=d, idx=idx, coef=coef, rmse=rmse,
                                    features=[U_meta[i] for i in idx]))
            A = np.c_[np.ones(len(y)), np.column_stack([U_val[i] for i in idx])]
            resid = y - A @ coef
        self.U_meta = U_meta
        self.time_s = time.time() - t0
        return self

    @staticmethod
    def _l0(U, y, d):
        n, m = U.shape
        Ua = np.c_[np.ones(n), U]
        G = Ua.T @ Ua
        b = Ua.T @ y
        yy = y @ y
        best = (None, None, np.inf)
        combos = np.array(list(itertools.combinations(range(m), d))) + 1
        for s in range(0, len(combos), 50000):
            cb = combos[s:s + 50000]
            idx = np.c_[np.zeros(len(cb), int), cb]
            Gs = G[idx[:, :, None], idx[:, None, :]]
            Gs = Gs + 1e-10 * np.eye(d + 1) * np.trace(G) / (m + 1)
            bs = b[idx]
            try:
                sol = np.linalg.solve(Gs, bs[..., None])[..., 0]
            except np.linalg.LinAlgError:
                continue
            rss = yy - np.einsum("ij,ij->i", sol, bs)
            k = int(np.argmin(rss))
            if rss[k] < best[2]:
                best = (sol[k], (cb[k] - 1).tolist(), float(rss[k]))
        coef, idx, rss = best
        return coef, idx, float(np.sqrt(max(rss, 0) / n))

    # --------------------------------------------------------------- use
    def predict(self, X, D=None, names=None):
        mod = self.models[(D or self.D) - 1]
        k = X.shape[1]
        names = names or [f"x{a}" for a in range(k)]
        env = {nm: X[:, a] for a, nm in enumerate(names)}
        env.update(sqrt=np.sqrt, log=np.log)
        cols = [eval(f["name"].replace("^", "**"), {"__builtins__": {}}, env)  # noqa: S307
                for f in mod["features"]]
        return mod["coef"][0] + np.column_stack(cols) @ mod["coef"][1:]

    def formula(self, D=None):
        mod = self.models[(D or self.D) - 1]
        terms = [f"{c:+.4g}*{f['name']}" for c, f in zip(mod["coef"][1:], mod["features"])]
        return f"{mod['coef'][0]:.4g} " + " ".join(terms)
