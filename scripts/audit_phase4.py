"""Phase 4b: interpretability audit of the crystal-PH results.

    python scripts/audit_phase4.py --out results/phase4b --jobs 24

A1  importance stability: GBM (chem+geo+ph) on 20 group splits, permutation
    importance on the test set; how often each feature is in the top 10.
A2  PH <-> geometry: how much of each PH summary is predictable from the
    hand-made geometry (and composition), out-of-fold by formula; best
    Spearman partner.
A3  residual test: PH with its geometry-predictable part removed (out-of-fold,
    no y used).  Does chem+geo+PH_resid still beat chem+geo?
A4  representative cycles: the atoms behind the most persistent B-sublattice
    loop (B_H1) and X-sublattice cavity (X_H2) of every structure, and the
    geometry they correspond to (bridging B-X-B angle, cation in the cavity).
A5  PySR stability: 20 bootstrap fits per feature set; variable frequencies.
A6  units: each PySR formula checked for dimensional consistency (strict:
    numbers dimensionless; loose: numbers may carry any unit).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import sys
import time
import warnings
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from topo_sr import ph_features as F  # noqa: E402
from topo_sr.pipeline_real import load, make_split  # noqa: E402

PROC = ROOT / "data" / "processed"
CIF = ROOT / "data" / "raw" / "hoip_kim2017" / "cif" / "cif_merge"
warnings.filterwarnings("ignore")


def data():
    df, chem, target = load("hoip")
    S = {"chem": (df[chem].values.astype(float), list(chem))}
    for nm in ("ph", "geo"):
        t = pd.read_csv(PROC / f"hoip_{nm}.csv")
        S[nm] = (t.drop(columns="id").values.astype(float), [c for c in t.columns if c != "id"])
    return df, S, df[target].values.astype(float), df["formula"].values


def X_of(S, parts):
    return np.hstack([S[p][0] for p in parts]), sum((S[p][1] for p in parts), [])


def gbm(seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, early_stopping=False, random_state=seed)


def poly_r2(y, p, g):
    yc, pc, keep = y.copy(), p.copy(), np.zeros(len(y), bool)
    for f in np.unique(g):
        i = g == f
        if i.sum() >= 2:
            yc[i] -= y[i].mean()
            pc[i] -= p[i].mean()
            keep |= i
    return 1 - ((yc[keep] - pc[keep]) ** 2).sum() / (yc[keep] ** 2).sum()


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


# ---------------------------------------------------------------- A1
def _a1(seed):
    from sklearn.inspection import permutation_importance
    df, S, y, g = data()
    X, names = X_of(S, ["chem", "geo", "ph"])
    tr, te = make_split("hoip", "group", 0, seed)
    m = gbm(seed).fit(X[tr], y[tr])
    pi = permutation_importance(m, X[te], y[te], n_repeats=5, random_state=seed).importances_mean
    return dict(zip(names, pi))


# ---------------------------------------------------------------- A2 / A3
def oof_from(Xsrc, T, g, seed=0):
    """Out-of-fold prediction of every column of T from Xsrc (GroupKFold by formula)."""
    from sklearn.model_selection import GroupKFold
    P = np.zeros_like(T)
    for tr, te in GroupKFold(5).split(Xsrc, groups=g):
        for j in range(T.shape[1]):
            P[te, j] = gbm(seed).set_params(max_iter=300).fit(Xsrc[tr], T[tr, j]).predict(Xsrc[te])
    return P


def _a3(args):
    seed, Xres = args
    df, S, y, g = data()
    tr, te = make_split("hoip", "group", 0, seed)
    out = {}
    for nm, X in (("chem+geo", X_of(S, ["chem", "geo"])[0]),
                  ("chem+geo+ph", X_of(S, ["chem", "geo", "ph"])[0]),
                  ("chem+geo+ph_resid", np.hstack([X_of(S, ["chem", "geo"])[0], Xres]))):
        p = gbm(seed).fit(X[tr], y[tr]).predict(X[te])
        out[nm] = (r2(y[te], p), poly_r2(y[te], p, g[te]))
    return seed, out


# ---------------------------------------------------------------- A4
def _a4(i):
    import gudhi
    from pymatgen.core import Structure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = Structure.from_file(CIF / f"{i:04d}.cif")
    c = s.lattice.get_cartesian_coords([0.5, 0.5, 0.5])
    nb = s.get_sites_in_sphere(c, F.R_BALL)
    els = np.array([n.specie.symbol for n in nb])
    xyz = np.array([n.coords for n in nb])
    isB, isX = np.isin(els, list(F.METALS)), np.isin(els, list(F.HALIDES))
    isOrg = np.isin(els, list(F.ORGANIC))
    out = dict(id=i)

    def top_pair(pts, dim):
        ac = gudhi.AlphaComplex(points=pts)
        st = ac.create_simplex_tree(max_alpha_square=F.R_MAX ** 2)
        st.compute_persistence()
        best, bp = None, -1
        for b_s, d_s in st.persistence_pairs():
            if len(b_s) != dim + 1 or not d_s:
                continue
            b, d = np.sqrt(st.filtration(b_s)), np.sqrt(st.filtration(d_s))
            if d - b > bp:
                best, bp = (b_s, d_s, b, d), d - b
        pts2 = np.array([ac.get_point(k) for k in range(len(pts))])
        return best, pts2

    # B-sublattice loop: birth edge = two B atoms; which X bridges them, at what angle
    Bxyz, Xxyz = xyz[isB], xyz[isX]
    try:
        _a4_parts(out, top_pair, Bxyz, Xxyz, xyz, els, isOrg)
    except (TypeError, ValueError) as e:                     # no bar of that dimension
        out["error"] = str(e)[:80]
    return out


def _a4_parts(out, top_pair, Bxyz, Xxyz, xyz, els, isOrg):
    (be, de, b, d), P = top_pair(Bxyz, 1)
    p1, p2 = P[be[0]], P[be[1]]
    dX = np.linalg.norm(Xxyz[:, None] - np.stack([p1, p2])[None], axis=-1)
    k = int(np.argmin(dX.max(1)))
    u, v = p1 - Xxyz[k], p2 - Xxyz[k]
    out.update(BH1_birth=b, BH1_death=d, BH1_BB=np.linalg.norm(p1 - p2),
               BH1_bridge_BX=float(dX[k].max()),
               BH1_bridge_angle=float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))),
               BH1_death_tri=float(np.mean([np.linalg.norm(P[de[a]] - P[de[(a + 1) % 3]]) for a in range(3)])))
    # X-sublattice cavity: death tetrahedron of X atoms; what sits in it
    (bs, ds, b, d), P = top_pair(Xxyz, 2)
    cen = P[list(ds)].mean(0)
    org = xyz[isOrg]
    dn = np.linalg.norm(xyz[els == "N"] - cen, axis=1) if (els == "N").any() else np.array([9.0])
    out.update(XH2_birth=b, XH2_death=d, XH2_org_dist=float(np.linalg.norm(org - cen, axis=1).min()) if len(org) else 9.0,
               XH2_N_dist=float(dn.min()),
               XH2_B_dist=float(np.linalg.norm(Bxyz - cen, axis=1).min()))


# ---------------------------------------------------------------- A5 / A6
def _a5(args):
    fs, b = args
    from sklearn.inspection import permutation_importance
    from topo_sr.pysr_class import run_pysr_reg
    df, S, y, g = data()
    X, names = X_of(S, fs.split("+"))
    tr, te = make_split("hoip", "group", 0, 100 + b)
    rng = np.random.default_rng(b)
    bt = rng.choice(tr, len(tr), replace=True)
    m = gbm(b).fit(X[bt], y[bt])
    sub = rng.choice(bt, 400, replace=False)
    top = np.argsort(-permutation_importance(m, X[sub], y[sub], n_repeats=3, random_state=b).importances_mean)[:10]
    t0 = time.time()
    r = run_pysr_reg(X[bt][:, top], y[bt], X[:, top], [names[i] for i in top], 300, b)
    p = np.where(np.isfinite(r["f_all"]), r["f_all"], y[bt].mean())
    return dict(fs=fs, boot=b, expr=r["expr"], used=r["used"], complexity=r["complexity"],
                screened=[names[i] for i in top], r2=float(r2(y[te], p[te])),
                r2_poly=float(poly_r2(y[te], p[te], g[te])), time_s=time.time() - t0)


L, E, M = np.array([1, 0, 0, 0]), np.array([0, 1, 0, 0]), np.array([0, 0, 1, 0])
DEG = np.zeros(4, int)           # angles are dimensionless (SI); log(angle) is allowed
O = np.zeros(4, int)


def unit_of(name):
    if "_H" in name:                                       # PH: counts or radii
        return O if name.endswith("_n") else L
    if name in ("BX_offc", "CN_B") or name.startswith(("EN_", "Z_", "n")):
        return O
    if name.startswith(("BXB", "XBX")):
        return DEG
    if name.startswith(("BX_", "BB_", "NX_", "HX_", "rat_")):
        return L
    return {"vol_fu": 3 * L, "density": M - 3 * L, "IE1_B": E, "IE1_X": E, "mass_B": M, "mass_X": M}.get(name, O)


def check_units(expr_str, strict):
    """True if the formula is dimensionally consistent.  strict: numeric constants
    are dimensionless; loose: a constant may carry whatever unit is needed."""
    import sympy as sp
    e = sp.sympify(expr_str)
    FREE = "free"

    def u(n):
        if n.is_Number:
            return O if strict else FREE
        if n.is_Symbol:
            return unit_of(str(n))
        if n.is_Mul:
            us = [u(a) for a in n.args]
            if any(x is None for x in us):
                return None
            if any(isinstance(x, str) for x in us):
                return FREE
            return sum(us, O)
        if n.is_Pow:
            base, ex = u(n.args[0]), n.args[1]
            if base is None:
                return None
            if isinstance(base, str):
                return FREE
            if not ex.is_Number:
                return None if np.any(base) else O
            return base * float(ex)
        if n.is_Add:
            us = [u(a) for a in n.args]
            if any(x is None for x in us):
                return None
            fixed = [x for x in us if not isinstance(x, str)]
            if fixed and any(not np.allclose(fixed[0], x) for x in fixed):
                return None
            return fixed[0] if fixed else FREE
        if isinstance(n, (sp.log, sp.exp)):
            a = u(n.args[0])
            if a is None or (not isinstance(a, str) and np.any(a)):
                return None
            return O
        return None

    return u(e) is not None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase4b")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--parts", nargs="*", default=["a1", "a2", "a4", "a5"])
    ap.add_argument("--boots", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, S, y, g = data()
    t0 = time.time()
    with Pool(a.jobs) as pool:
        if "a5" in a.parts:                                   # slowest first, async
            a5 = pool.map_async(_a5, [(fs, b) for fs in ("chem+geo", "chem+ph", "chem+geo+ph")
                                      for b in range(a.boots)])
        if "a1" in a.parts:
            imps = pool.map(_a1, range(20))
            I = pd.DataFrame(imps)
            top = I.apply(lambda r: r.rank(ascending=False) <= 10, axis=1)
            res = pd.DataFrame(dict(top10_freq=top.mean(), mean_imp=I.mean(), sd_imp=I.std()))
            res.sort_values("top10_freq", ascending=False).to_csv(out / "a1_importance_stability.csv")
            print(f"A1 done {time.time() - t0:.0f}s", flush=True)
        if "a2" in a.parts:
            Xg = X_of(S, ["geo"])[0]
            Xcg = X_of(S, ["chem", "geo"])[0]
            T, tn = S["ph"]
            Pg, Pcg = oof_from(Xg, T, g), oof_from(Xcg, T, g)
            rows = []
            G, gn = S["geo"]
            for j, nm in enumerate(tn):
                rho = [abs(spearmanr(T[:, j], G[:, k])[0]) for k in range(G.shape[1])]
                k = int(np.nanargmax(rho))
                rows.append(dict(ph=nm, r2_from_geo=r2(T[:, j], Pg[:, j]), r2_from_chem_geo=r2(T[:, j], Pcg[:, j]),
                                 best_geo=gn[k], spearman=rho[k]))
            pd.DataFrame(rows).to_csv(out / "a2_ph_vs_geo.csv", index=False)
            Xres = T - Pcg
            np.save(out / "ph_resid.npy", Xres)
            print(f"A2 done {time.time() - t0:.0f}s", flush=True)
            a3 = pool.map(_a3, [(s, Xres) for s in range(10)])
            rows = [dict(seed=s, set=k, r2=v[0], r2_poly=v[1]) for s, o in a3 for k, v in o.items()]
            pd.DataFrame(rows).to_csv(out / "a3_residual_test.csv", index=False)
            print(f"A3 done {time.time() - t0:.0f}s", flush=True)
        if "a4" in a.parts:
            cyc = pool.map(_a4, df["id"].astype(int).tolist(), chunksize=8)
            C = pd.DataFrame(cyc)
            C.to_csv(out / "a4_cycles.csv", index=False)
            print(f"A4 done {time.time() - t0:.0f}s", flush=True)
        if "a5" in a.parts:
            R = a5.get()
            for r in R:
                r["units_strict"] = check_units(r["expr"], True)
                r["units_loose"] = check_units(r["expr"], False)
            (out / "a5_pysr_boot.jsonl").write_text("\n".join(json.dumps(r) for r in R) + "\n")
            print(f"A5 done {time.time() - t0:.0f}s", flush=True)
    print("audit done", flush=True)


if __name__ == "__main__":
    main()
