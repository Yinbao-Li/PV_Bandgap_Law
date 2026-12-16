"""Phase 7: test the band-gap laws on JARVIS-DFT ABX3 halides (independent data, other functionals).

    python scripts/jarvis_test.py   -> results/phase7/{jarvis_terms.csv, jarvis_test.txt}

Tests
1. Transfer: law coefficients fitted on all HOIP (HSE) -> predict JARVIS (OptB88vdW, mBJ).
   Polymorph R2 is invariant to a per-formula shift but not to the scale of the functional,
   so we also report a scale-free version (one global slope refitted on JARVIS, centred data).
2. Within-formula sign test: Spearman(<p>, gap) inside every JARVIS formula with >= 2 polymorphs.
3. Within JARVIS: leave-one-formula-out fit of the structural terms on formula-centred data.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from consensus_law import FORMS, terms  # noqa: E402
from run_phase5 import GROUPS, _group_of  # noqa: E402
from topo_sr import cycle_tokens as CT  # noqa: E402
from topo_sr.geo_features import GEO_NAMES, geo  # noqa: E402

OUT = ROOT / "results" / "phase7"
OUT.mkdir(parents=True, exist_ok=True)
CIF = ROOT / "data" / "raw" / "jarvis" / "cifs"
A_OK = {"Li", "Na", "K", "Rb", "Cs", "Tl", "In", "Cu", "org"}


def jarvis_terms():
    from pymatgen.core import Element
    df = pd.read_csv(ROOT / "data" / "processed" / "jarvis_abx3.csv")
    df = df[df.A.isin(A_OK)].reset_index(drop=True)
    f = {n: i for i, n in enumerate(CT.FEATS)}
    rows = []
    for _, r in df.iterrows():
        path = str(CIF / f"{r.id}.cif")
        try:
            tok, _ = CT.cycles(path)
            tok = np.asarray(tok, float)
            if len(tok):
                sel = _group_of(tok[None])[0] == GROUPS.index("B_H1")
                p = tok[sel, f["pers"]].mean() if sel.any() else np.nan
                er = (tok[sel, f["edge_ratio"]] / np.maximum(tok[sel, f["death"]], 1e-6)).mean() if sel.any() else np.nan
                nring = int(sel.sum())
            else:
                p, er, nring = np.nan, np.nan, 0
        except Exception as e:  # noqa: BLE001
            print("cycles failed", r.id, e)
            p, er, nring = np.nan, np.nan, -1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gd = dict(zip(GEO_NAMES, np.asarray(geo(path), float)))
        except Exception as e:  # noqa: BLE001
            print("geo failed", r.id, e)
            gd = {}
        rows.append({"<pers>_BH1": p, "<edge_ratio/death>_BH1": er, "n_ring": nring,
                     "BX_offc": gd.get("BX_offc", np.nan), "BXB_min": gd.get("BXB_min", np.nan),
                     "BXB_mean": gd.get("BXB_mean", np.nan), "BB_min": gd.get("BB_min", np.nan),
                     "EN_X": Element(r.X).X, "EN_B": Element(r.B).X, "Z_X": Element(r.X).Z})
    T = pd.concat([df, pd.DataFrame(rows)], axis=1)
    T["sqrt(vol_fu/Z_X)"] = np.sqrt(T.vol_fu / T.Z_X)
    T["log(BXB_min)"] = np.log(T.BXB_min)
    return T


def r2_poly(y, p, g):
    yc = y - pd.Series(y).groupby(g).transform("mean").values
    pc = p - pd.Series(p).groupby(g).transform("mean").values
    keep = pd.Series(g).map(pd.Series(g).value_counts()).values >= 2
    yc, pc = yc[keep], pc[keep]
    return 1 - ((yc - pc) ** 2).sum() / (yc ** 2).sum()


def main():
    T = jarvis_terms()
    T.to_csv(OUT / "jarvis_terms.csv", index=False)
    H, yh, _ = terms()
    H["BXB_mean"] = H["BXB_mean"] if "BXB_mean" in H else np.nan
    print(f"JARVIS entries {len(T)} | formulas {T.formula.nunique()} | with >=2 polymorphs "
          f"{(T.groupby('formula').size() >= 2).sum()} formulas, "
          f"{T.formula.map(T.formula.value_counts()).ge(2).sum()} entries")
    print("no B-ring classes:", int(T['<pers>_BH1'].isna().sum()), "| geo missing:", int(T.BX_offc.isna().sum()))
    print("A-site:", T.A.value_counts().to_dict())
    Tf = T.copy()
    med = H.median(numeric_only=True)
    for c in FORMS["hybrid"] + ["BXB_mean", "BB_min"]:
        Tf[c] = Tf[c].fillna(med.get(c, Tf[c].median()))
    g = T.formula.values
    lines = []
    for gap in ("gap_opt", "gap_mbj"):
        ok = T[gap].notna().values
        print(f"\n=== {gap}: n={ok.sum()} ===")
        y = T[gap].values
        # 1. transfer from HOIP
        for nm in ("comp", "geo", "geo_angle_BB", "topo1", "hybrid"):
            cols = FORMS[nm]
            A_h = np.column_stack([np.ones(len(yh)), H[cols].values])
            coef = np.linalg.lstsq(A_h, yh, rcond=None)[0]
            p = np.column_stack([np.ones(len(Tf)), Tf[cols].values]) @ coef
            rp = r2_poly(y[ok], p[ok], g[ok])
            # scale-free: refit one slope on centred structural prediction
            yc = y[ok] - pd.Series(y[ok]).groupby(g[ok]).transform("mean").values
            pc = p[ok] - pd.Series(p[ok]).groupby(g[ok]).transform("mean").values
            s = (yc * pc).sum() / max((pc ** 2).sum(), 1e-12)
            rps = r2_poly(y[ok], s * p[ok], g[ok])
            rho = spearmanr(yc[pc != 0], pc[pc != 0])[0] if (pc != 0).sum() > 3 else np.nan
            r_abs = 1 - ((y[ok] - p[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
            l = (f"{gap} transfer {nm:13s} R2 {r_abs:+.3f}  poly R2 {rp:+.3f}  poly R2 (1 slope refit) "
                 f"{rps:+.3f}  slope {s:.2f}  centred Spearman {rho:+.3f}")
            print(l)
            lines.append(l)
        # 2. within-formula sign test for <p>
        rhos = []
        for f_, d in T[ok].groupby("formula"):
            d = d.dropna(subset=["<pers>_BH1"])
            if len(d) >= 2 and d["<pers>_BH1"].std() > 0 and d[gap].std() > 0:
                rhos.append(spearmanr(d["<pers>_BH1"], d[gap])[0] if len(d) > 2 else np.sign(
                    np.corrcoef(d["<pers>_BH1"], d[gap])[0, 1]))
        rhos = np.array(rhos)
        neg = int((rhos < 0).sum())
        l = (f"{gap} within-formula sign test <p> vs gap: {neg}/{len(rhos)} negative, median rho "
             f"{np.median(rhos):+.2f}, binomial p {binomtest(neg, len(rhos), 0.5).pvalue:.3g}")
        print(l)
        lines.append(l)
        for col in ("BXB_mean", "BB_min", "BX_offc"):
            rr = []
            for f_, d in T[ok].groupby("formula"):
                d = d.dropna(subset=[col])
                if len(d) >= 2 and d[col].std() > 0 and d[gap].std() > 0:
                    rr.append(spearmanr(d[col], d[gap])[0] if len(d) > 2 else np.sign(np.corrcoef(d[col], d[gap])[0, 1]))
            rr = np.array(rr)
            l = f"{gap} within-formula {col} vs gap: {(rr < 0).sum()}/{len(rr)} negative, median rho {np.median(rr):+.2f}"
            print(l)
            lines.append(l)
        # 3. leave-one-formula-out, formula-centred structural terms
        multi = ok & (pd.Series(g).map(pd.Series(g[ok]).value_counts()).fillna(0).values >= 2)
        sets = {"geometry A": ["BX_offc", "log(BXB_min)"], "geometry B": ["BXB_mean", "BB_min"],
                "topology <p>": ["<pers>_BH1"], "hybrid": ["<pers>_BH1", "BX_offc", "log(BXB_min)"]}
        D = Tf[multi].copy()
        yc = (D[gap] - D.groupby("formula")[gap].transform("mean")).values
        for nm, cols in sets.items():
            Xc = (D[cols] - D.groupby("formula")[cols].transform("mean")).values
            pred = np.zeros(len(D))
            for f_ in D.formula.unique():
                te = (D.formula == f_).values
                w = np.linalg.lstsq(Xc[~te], yc[~te], rcond=None)[0]
                pred[te] = Xc[te] @ w
            r2 = 1 - ((yc - pred) ** 2).sum() / (yc ** 2).sum()
            l = f"{gap} LOFO within-formula {nm:13s} poly R2 {r2:+.3f}  (n={len(D)}, formulas={D.formula.nunique()})"
            print(l)
            lines.append(l)
    (OUT / "jarvis_test.txt").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
