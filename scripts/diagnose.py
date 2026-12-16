"""Phase 10: diagnose why the dev laws weaken on Alexandria (exploratory; Alexandria is now unsealed).

    python scripts/diagnose.py -> results/phase10/diagnose.txt (+ csv)
1. distribution shift (A, B, connectivity, nfu, ehull, within-formula gap spread, space groups)
2. feature validity (NaN / default values that imputation silently fills)
3. law performance by regime (connectivity class, B, whether polymorphs change connectivity)
4. ceiling: formula-grouped CV of a GBM on all centred structural features, per dataset
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dev_cross import A_OK, GAP, TERMS, load  # noqa: E402

PROC, SEALED = ROOT / "data" / "processed", ROOT / "data" / "raw" / "alexandria_sealed"
OUT = ROOT / "results" / "phase10"
OUT.mkdir(parents=True, exist_ok=True)
PRE = json.loads((ROOT / "results" / "phase9" / "preregistration.json").read_text())


def load_alex(ehull=0.1):
    F = pd.read_csv(PROC / "unified_alexandria_pbe.csv", dtype={"id": str})
    T = pd.read_csv(SEALED / "unified_alexandria_pbe_targets.csv", dtype={"id": str})
    D = F.merge(T, on="id")
    D = D[D.ok & D.A.isin(A_OK)]
    D = D[pd.to_numeric(D._alexandria_hull_distance, errors="coerce") <= ehull]
    D["gap"] = pd.to_numeric(D._alexandria_band_gap, errors="coerce")
    D = D[D.gap.notna() & (D.gap > 0)]
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    D["ds"] = "alex"
    return D


def cpoly(D, w, med):
    cols = list(w)
    X = D[cols].fillna(med[cols])
    Xc = X - X.groupby(D.formula.values).transform("mean")
    yc = (D.gap - D.groupby("formula").gap.transform("mean")).values
    p = sum(Xc[c].values * v for c, v in w.items())
    den = (yc ** 2).sum()
    return (1 - ((yc - p) ** 2).sum() / den) if den > 0 else np.nan


def main():
    warnings.simplefilter("ignore")
    Ds = {ds: load(ds) for ds in GAP}
    Ds["alex"] = load_alex()
    med = pd.Series(PRE["impute_median"])
    L = []
    # 1. shift
    rows = []
    for ds, D in Ds.items():
        conn = D.links_B.round().clip(upper=6)
        spread = D.groupby("formula").gap.agg(lambda s: s.max() - s.min())
        changes = D.groupby("formula").links_B.agg(lambda s: s.round().clip(upper=6).nunique() > 1)
        rows.append(dict(ds=ds, n=len(D), formulas=D.formula.nunique(),
                         B=D.B.value_counts(normalize=True).round(2).to_dict(),
                         conn=conn.value_counts(normalize=True).sort_index().round(2).to_dict(),
                         nfu_med=D.nfu.median(), natoms_med=D.natoms.median(),
                         gap_med=round(D.gap.median(), 2), spread_med=round(spread.median(), 2),
                         frac_formulas_conn_change=round(changes.mean(), 2),
                         p_nan=round(D.p.isna().mean(), 3), offc_med=round(D.BX_offc.median(), 3),
                         bxb_med=round(D.BXB_mean.median(), 1)))
    S = pd.DataFrame(rows).set_index("ds")
    L.append("1. distribution shift\n" + S.T.to_string())
    # 2. feature validity
    for ds, D in Ds.items():
        bad = {t: round(float(D[t].isna().mean()), 3) for t in TERMS if D[t].isna().any()}
        dflt = dict(BXB_mean_180=round(float((D.BXB_mean >= 179.99).mean()), 3),
                    p_nan=round(float(D.p.isna().mean()), 3), n_ring0=round(float((D.n_ring == 0).mean()), 3))
        L.append(f"2. {ds}: NaN fractions {bad}; defaults {dflt}")
    # 3. regimes
    laws = PRE["laws"]
    for ds in ("hoip", "jarvis", "mp", "alex"):
        D = Ds[ds].copy()
        D["conn"] = D.links_B.round().clip(upper=6)
        ch = D.groupby("formula").conn.transform("nunique") > 1
        strata = {"all": D, "polymorphs keep connectivity": D[~ch], "polymorphs change connectivity": D[ch]}
        for b in ("Ge", "Sn", "Pb"):
            strata[f"B={b}"] = D[D.B == b]
        strata["3D only (all polymorphs 6 links)"] = D[D.groupby("formula").conn.transform("min") >= 6]
        for nm, d in strata.items():
            d = d[d.formula.map(d.formula.value_counts()) >= 2]
            if d.formula.nunique() < 3:
                continue
            L.append(f"3. {ds:6s} {nm:34s} formulas {d.formula.nunique():3d}  " +
                     "  ".join(f"{k} {cpoly(d, w, med):+.2f}" for k, w in laws.items()))
    # 4. ceiling: GBM on centred features, grouped CV by formula
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    feats = TERMS + ["n_ring", "nfu", "vol_fu"]
    for ds, D in Ds.items():
        X = D[feats].copy()
        Xc = X - X.groupby(D.formula.values).transform("mean")
        Xc = pd.concat([Xc, X.add_suffix("_abs")], axis=1)
        yc = (D.gap - D.groupby("formula").gap.transform("mean")).values
        pred = np.zeros(len(D))
        for tr, te in GroupKFold(5).split(Xc, yc, D.formula.values):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
            m.fit(Xc.iloc[tr], yc[tr])
            pred[te] = m.predict(Xc.iloc[te])
        L.append(f"4. ceiling {ds:6s}: GBM within-dataset grouped-CV polymorph R2 {1 - ((yc - pred) ** 2).sum() / (yc ** 2).sum():+.3f}")
    # transfer GBM: train on the 3 dev sets, test on alex
    def cen(D):
        X = D[feats].copy()
        Xc = X - X.groupby(D.formula.values).transform("mean")
        return pd.concat([Xc, X.add_suffix("_abs")], axis=1), (D.gap - D.groupby("formula").gap.transform("mean")).values
    Xd, yd = zip(*[cen(Ds[d]) for d in GAP])
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
    m.fit(pd.concat(Xd), np.concatenate(yd))
    Xa, ya = cen(Ds["alex"])
    pa = m.predict(Xa)
    L.append(f"4. GBM trained on HOIP+JARVIS+MP -> alex polymorph R2 {1 - ((ya - pa) ** 2).sum() / (ya ** 2).sum():+.3f}")
    txt = "\n".join(L)
    print(txt)
    (OUT / "diagnose.txt").write_text(txt)


if __name__ == "__main__":
    main()
