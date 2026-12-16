"""Phase 12: statistics rework on the four development datasets (HOIP, JARVIS, MP, Alexandria-PBE).

    python scripts/rework_stats.py -> results/phase12/rework.txt, *.csv

Dev-only. The self-computed sealed set is read for FEATURES ONLY (distribution check);
its gaps (qe_gaps.jsonl) are never opened here.

1. domain alignment: full dev domain and a "sealed-like" domain (A in {Cs,Rb,K}, natoms <= 20)
2. fixed list of physics-motivated candidate laws (no free search)
3. hierarchical slopes: per-dataset OLS on formula-centred data, formula-cluster bootstrap SE,
   DerSimonian-Laird random-effects pooling -> mu, tau, I^2, 95% prediction interval
4. LODO transfer with dataset-equal weights; strict R2 and scale-free r2
5. equivalence (TOST, margin 0.05 in R2) of "+topology" vs the same law without topology
6. connectivity regimes: fixed-dimension vs mixed-dimension formulas; topology as a
   dimensionality classifier
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dev_cross import GAP, load  # noqa: E402
from diagnose import load_alex  # noqa: E402

OUT = ROOT / "results" / "phase12"
OUT.mkdir(parents=True, exist_ok=True)
PROC = ROOT / "data" / "processed"
RNG = np.random.default_rng(0)
NB = 300
MARGIN = 0.05
SEALED_A = {"Cs", "Rb", "K"}

TOPO = {"p", "p_shape", "n_ring"}
LAWS = {
    "G1_angle": ["BXB_mean"],
    "G2_offc_angle": ["BX_offc", "BXB_mean"],
    "G3_W": ["W"],
    "G4_W_offc": ["W", "BX_offc"],
    "G5_W_offc_dim": ["W", "BX_offc", "dim"],
    "G6_phase10best": ["BX_offc", "BXB_mean", "cos_half", "links_B"],
    "G7_geo2": ["BX_offc", "BB_min"],
    "T1_p": ["p"],
    "T2_topo3": ["p", "BX_offc", "BB_min"],
    "T3_shape_size": ["p_shape", "d_BX", "BX_offc"],
    "T4_W_offc_pshape": ["W", "BX_offc", "p_shape"],
    "T5_offc_angle_p": ["BX_offc", "BXB_mean", "p"],
    "T6_offc_angle_pshape": ["BX_offc", "BXB_mean", "p_shape"],
}
PAIRS = [("T2_topo3", "G7_geo2"), ("T5_offc_angle_p", "G2_offc_angle"),
         ("T6_offc_angle_pshape", "G2_offc_angle"), ("T4_W_offc_pshape", "G4_W_offc")]


def add_terms(D):
    D = D.copy()
    D["d_BX"] = D.bBX_mean
    D["p_shape"] = D.p / D.bBX_mean
    D["cos_half"] = np.cos(np.radians(D.BXB_mean) / 2)
    lk = D.links_B.fillna(0).round().clip(0, 6)
    D["dim"] = (lk // 2).astype(float)                 # 0,2,4,6 bridges -> 0D,1D,2D,3D
    th = D.bBXB_mean.fillna(D.BXB_mean)
    # tight-binding bandwidth proxy: bridges x cos^2(B-X-B) x (d/3 A)^-2 ; zero without bridges
    D["W"] = np.where(lk > 0, lk / 6 * np.cos(np.radians(th)) ** 2 * (D.bBX_mean / 3.0) ** -2, 0.0)
    return D


def load_all():
    Ds = {ds: load(ds) for ds in GAP}
    Ds["alex"] = load_alex()
    return {k: add_terms(v) for k, v in Ds.items()}


def sealed_like(D):
    D = D[D.A.isin(SEALED_A) & (D.natoms <= 20)]
    return D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)


def centre(D, cols, med):
    X = D[cols].fillna(med[cols])
    Xc = (X - X.groupby(D.formula.values).transform("mean")).values
    yc = (D.gap - D.groupby("formula").gap.transform("mean")).values
    return Xc, yc


def ols(X, y, w=None):
    if w is None:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    s = np.sqrt(w)
    return np.linalg.lstsq(X * s[:, None], y * s, rcond=None)[0]


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / (y ** 2).sum()


def r2_free(y, p):
    return np.corrcoef(y, p)[0, 1] ** 2 if p.std() > 0 else 0.0


_IDX = {}


def boot_formulas(D):
    key = id(D)
    if key not in _IDX:
        _IDX[key] = (D, list(D.groupby("formula").indices.values()))
    groups = _IDX[key][1]
    pick = RNG.integers(0, len(groups), len(groups))
    idx = np.concatenate([groups[i] for i in pick])
    lab = np.concatenate([np.full(len(groups[i]), j) for j, i in enumerate(pick)])
    Db = D.iloc[idx].reset_index(drop=True)
    Db["formula"] = lab
    return Db


def dl_pool(b, se):
    w = 1 / se ** 2
    mu_f = (w * b).sum() / w.sum()
    Q = (w * (b - mu_f) ** 2).sum()
    k = len(b)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se ** 2 + tau2)
    mu = (ws * b).sum() / ws.sum()
    se_mu = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    half = 1.96 * np.sqrt(tau2 + se_mu ** 2)
    return mu, se_mu, np.sqrt(tau2), I2, mu - half, mu + half


def hierarchical(Ds, med, cols):
    rows = []
    B, S = [], []
    for ds, D in Ds.items():
        X, y = centre(D, cols, med)
        b = ols(X, y)
        bs = []
        for _ in range(NB):
            Db = boot_formulas(D)
            Xb, yb = centre(Db, cols, med)
            bs.append(ols(Xb, yb))
        B.append(b)
        S.append(np.std(bs, axis=0) + 1e-9)
    B, S = np.array(B), np.array(S)
    for j, c in enumerate(cols):
        mu, se, tau, I2, lo, hi = dl_pool(B[:, j], S[:, j])
        rows.append(dict(term=c, **{f"b_{ds}": B[i, j] for i, ds in enumerate(Ds)}, mu=mu, se_mu=se, tau=tau,
                         I2=I2, PI_lo=lo, PI_hi=hi, sign_stable=bool(np.sign(lo) == np.sign(hi))))
    return rows


def lodo(Ds, med, cols, weights="equal"):
    names = list(Ds)
    C = {d: centre(Ds[d], cols, med) for d in names}
    out = {}
    for te in names:
        tr = [d for d in names if d != te]
        X = np.vstack([C[d][0] for d in tr])
        y = np.concatenate([C[d][1] for d in tr])
        w = np.concatenate([np.full(len(C[d][1]), 1 / len(C[d][1])) for d in tr]) if weights == "equal" else None
        out[te] = ols(X, y, w)
    return out


def eval_law(Ds, med, cols, W):
    r = {}
    for te, w in W.items():
        X, y = centre(Ds[te], cols, med)
        p = X @ w
        r[te] = (r2(y, p), r2_free(y, p))
    return r


def equivalence(Ds, med, a, b):
    ca, cb = LAWS[a], LAWS[b]
    Wa, Wb = lodo(Ds, med, ca), lodo(Ds, med, cb)
    rows = []
    for te, D in Ds.items():
        def delta(DD):
            Xa, y = centre(DD, ca, med)
            Xb, _ = centre(DD, cb, med)
            return r2(y, Xa @ Wa[te]) - r2(y, Xb @ Wb[te])
        d0 = delta(D)
        bs = np.array([delta(boot_formulas(D)) for _ in range(NB)])
        lo90, hi90 = np.percentile(bs, [5, 95])
        lo95, hi95 = np.percentile(bs, [2.5, 97.5])
        verdict = ("better" if lo95 > 0 else "worse" if hi95 < 0 else "")
        verdict += (" equivalent" if (lo90 > -MARGIN and hi90 < MARGIN) else " inconclusive" if not verdict else "")
        rows.append(dict(pair=f"{a} vs {b}", test=te, dR2=d0, CI95_lo=lo95, CI95_hi=hi95,
                         CI90_lo=lo90, CI90_hi=hi90, verdict=verdict.strip()))
    return rows


def regimes(Ds):
    L = []
    for ds, D in Ds.items():
        nd = D.groupby("formula").dim.nunique()
        fixed = D[D.formula.map(nd) == 1]
        mixed = D[D.formula.map(nd) > 1]
        f3 = fixed[fixed.dim == 3]
        s = {}
        for t in ("p", "p_shape", "BXB_mean", "W", "BX_offc", "d_BX"):
            rr = [spearmanr(g[t], g.gap)[0] for _, g in f3.groupby("formula")
                  if len(g) >= 3 and g[t].std() > 0 and g.gap.std() > 0]
            s[t] = (round(float(np.nanmedian(rr)), 2) if rr else np.nan, len(rr))
        # in mixed formulas: how much of the centred gap is explained by dimension alone
        if len(mixed):
            Xc = pd.get_dummies(mixed.dim.astype(int)).astype(float)
            Xc = (Xc - Xc.groupby(mixed.formula.values).transform("mean")).values
            yc = (mixed.gap - mixed.groupby("formula").gap.transform("mean")).values
            r_dim = r2(yc, Xc @ ols(Xc, yc))
            # topology as dimensionality classifier: within-formula rho of p and n_ring with dim
            rp = [spearmanr(g.p, g.dim)[0] for _, g in mixed.groupby("formula") if g.p.std() > 0]
            rn = [spearmanr(g.n_ring, g.dim)[0] for _, g in mixed.groupby("formula") if g.n_ring.std() > 0]
            mix = f"mixed: {mixed.formula.nunique()} formulas/{len(mixed)} str, in-sample R2(dim only)={r_dim:.2f}, " \
                  f"rho(p,dim)={np.nanmedian(rp):.2f}, rho(n_ring,dim)={np.nanmedian(rn) if rn else np.nan:.2f}"
        else:
            mix = "mixed: none"
        L.append(f"{ds:6s} fixed-dim {fixed.formula.nunique()} formulas (3D-only {f3.formula.nunique()}); "
                 f"3D-only rho(term,gap) [median, n formulas] {s}\n       {mix}")
    return L


def run_domain(tag, Ds, L):
    L.append(f"\n================ domain: {tag} ================")
    for ds, D in Ds.items():
        L.append(f"{ds:6s} {len(D):5d} structures / {D.formula.nunique():4d} formulas")
    allt = sorted({c for v in LAWS.values() for c in v} | {"n_ring"})
    med = pd.concat(Ds.values())[allt].median()

    L.append("\n-- hierarchical single-term slopes (formula-centred, eV per unit) --")
    H = []
    for t in ("p", "p_shape", "BXB_mean", "cos_half", "W", "BX_offc", "BB_min", "d_BX", "dim", "links_B"):
        H += hierarchical(Ds, med, [t])
    H = pd.DataFrame(H)
    H.to_csv(OUT / f"hier_single_{tag}.csv", index=False)
    L.append(H.round(4).to_string(index=False))

    L.append("\n-- hierarchical multi-term slopes for candidate laws --")
    HM = []
    for name in ("G2_offc_angle", "G4_W_offc", "T2_topo3", "T5_offc_angle_p", "T6_offc_angle_pshape"):
        for r in hierarchical(Ds, med, LAWS[name]):
            HM.append(dict(law=name, **r))
    HM = pd.DataFrame(HM)
    HM.to_csv(OUT / f"hier_multi_{tag}.csv", index=False)
    L.append(HM[["law", "term"] + [c for c in HM if c.startswith("b_")] + ["mu", "tau", "I2", "PI_lo", "PI_hi", "sign_stable"]]
             .round(4).to_string(index=False))

    L.append("\n-- LODO transfer (dataset-equal weights): strict R2 / scale-free r2 --")
    R = []
    for name, cols in LAWS.items():
        ev = eval_law(Ds, med, cols, lodo(Ds, med, cols))
        row = dict(law=name, topo=bool(set(cols) & TOPO))
        for te, (a, b) in ev.items():
            row[f"R2_{te}"], row[f"r2f_{te}"] = a, b
        row["R2_min"] = min(v[0] for v in ev.values())
        row["R2_mean"] = np.mean([v[0] for v in ev.values()])
        R.append(row)
    R = pd.DataFrame(R).sort_values("R2_min", ascending=False)
    R.to_csv(OUT / f"lodo_{tag}.csv", index=False)
    L.append(R.round(3).to_string(index=False))

    L.append(f"\n-- equivalence of +topology (TOST margin {MARGIN} R2; formula bootstrap {NB}) --")
    E = []
    for a, b in PAIRS:
        E += equivalence(Ds, med, a, b)
    E = pd.DataFrame(E)
    E.to_csv(OUT / f"equiv_{tag}.csv", index=False)
    L.append(E.round(3).to_string(index=False))

    L.append("\n-- connectivity regimes --")
    L += regimes(Ds)


def sealed_feature_check(Ds, L):
    S = pd.read_csv(PROC / "unified_selfcalc.csv", dtype={"id": str})   # features only, no targets
    S = add_terms(S[S.ok])
    keep = set((ROOT / "data" / "raw" / "selfcalc_sealed" / "retained_ids.txt").read_text().split())
    S = S[S.id.isin(keep)]
    cols = ["BXB_mean", "BX_offc", "BB_min", "p", "p_shape", "W", "d_BX", "dim", "natoms"]
    rows = [dict(ds=ds, n=len(D), **D[cols].median().round(3).to_dict()) for ds, D in Ds.items()]
    rows.append(dict(ds="sealed(feat)", n=len(S), **S[cols].median().round(3).to_dict()))
    L.append("\n-- feature medians: dev vs sealed (features only) --")
    L.append(pd.DataFrame(rows).to_string(index=False))
    sd = []
    for ds, D in list(Ds.items()) + [("sealed", S)]:
        c = D[cols] - D.groupby("formula")[cols].transform("mean")
        sd.append(dict(ds=ds, **c.std().round(3).to_dict()))
    L.append("within-formula SD of features (sets the spread a law must explain):")
    L.append(pd.DataFrame(sd).to_string(index=False))


def main():
    warnings.simplefilter("ignore")
    Ds = load_all()
    L = ["Phase 12 statistics rework (development data only; sealed gaps untouched)"]
    sealed_feature_check(Ds, L)
    run_domain("full", Ds, L)
    SL = {k: sealed_like(v) for k, v in Ds.items()}
    SL = {k: v for k, v in SL.items() if v.formula.nunique() >= 3}
    run_domain("sealedlike", SL, L)
    txt = "\n".join(L)
    print(txt)
    (OUT / "rework.txt").write_text(txt)


if __name__ == "__main__":
    main()
