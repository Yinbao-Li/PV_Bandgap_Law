"""Phase 15 demo: what the hybrid law does for an unseen organic cation.

    python scripts/demo_polymorph_ranking.py [--out results/phase15]

Leave-one-cation-out (16 folds). For every held-out formula with >= 2 polymorphs we score
four practical tasks:

* rho      : Spearman rank correlation of predicted vs HSE gap across the polymorphs
* top1_min : the predicted lowest-gap polymorph is the true lowest-gap one
* pair_acc : sign of the gap difference is right, over polymorph pairs with |dEg| >= 0.1 eV
* dgap_mae : MAE of the polymorph-to-polymorph gap difference (eV)

Compared: linear laws (comp, geo, topo1, hybrid; phase-6 forms, refit per fold) and a
black-box gradient-boosting model on composition + 14 geometric + 90 persistent-homology
features (same hyper-parameters as phase 4), trained on the same folds.
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from consensus_law import FORMS, terms  # noqa: E402
from topo_sr.pipeline_real import load  # noqa: E402

PROC = ROOT / "data" / "processed"
LAWS = ("comp", "geo", "topo1", "hybrid")


def gbm_features(df):
    h = pd.read_csv(PROC / "hoip.csv")
    chem = ["EN_B", "Z_B", "mass_B", "IE1_B", "rat_B", "EN_X", "Z_X", "mass_X", "IE1_X", "rat_X",
            "nC", "nH", "nN", "nO", "n_cat", "vol_fu", "density"]
    geo = pd.read_csv(PROC / "hoip_geo.csv")
    ph = pd.read_csv(PROC / "hoip_ph.csv")
    X = pd.concat([h[chem], geo.drop(columns="id"), ph.drop(columns="id")], axis=1)
    assert len(X) == len(df)
    return X.values.astype(float)


def task_scores(y, p, g):
    out = []
    for f in np.unique(g):
        i = np.where(g == f)[0]
        if len(i) < 2:
            continue
        yi, pi = y[i], p[i]
        rho = spearmanr(yi, pi).statistic if len(i) >= 3 else np.sign((yi[1] - yi[0]) * (pi[1] - pi[0]))
        pairs = [(a, b) for a, b in combinations(range(len(i)), 2) if abs(yi[a] - yi[b]) >= 0.1]
        acc = np.mean([np.sign(yi[a] - yi[b]) == np.sign(pi[a] - pi[b]) for a, b in pairs]) if pairs else np.nan
        dm = np.mean([abs((yi[a] - yi[b]) - (pi[a] - pi[b])) for a, b in combinations(range(len(i)), 2)])
        out.append(dict(formula=f, n_poly=len(i), rho=rho, top1_min=float(np.argmin(pi) == np.argmin(yi)),
                        chance_top1=1 / len(i), pair_acc=acc, n_pairs=len(pairs), dgap_mae=dm,
                        spread=float(yi.max() - yi.min())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase15")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    df, _, _ = load("hoip")
    T, y, g = terms()
    Xg = gbm_features(df)
    from sklearn.ensemble import HistGradientBoostingRegressor
    n = np.arange(len(y))
    rows, preds = [], []
    for c in sorted(df.cation.unique()):
        te = n[df.cation.values == c]
        tr = np.setdiff1d(n, te)
        P = {}
        for nm in LAWS:
            A = np.column_stack([np.ones(len(y)), T[FORMS[nm]].values])
            coef = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
            P[nm] = A[te] @ coef
        P["gbm"] = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=15,
                                                 l2_regularization=1.0, early_stopping=False,
                                                 random_state=0).fit(Xg[tr], y[tr]).predict(Xg[te])
        for nm, p in P.items():
            for r in task_scores(y[te], p, g[te]):
                rows.append(dict(cation=c, model=nm, **r))
        preds.append(pd.DataFrame(dict(id=df.id.values[te], cation=c, formula=g[te], gap_hse=y[te],
                                       **{f"pred_{k}": v for k, v in P.items()})))
    R = pd.DataFrame(rows)
    R.to_csv(out / "demo_ranking.csv", index=False)
    pd.concat(preds).to_csv(out / "demo_loco_predictions.csv", index=False)
    S = R.groupby("model").agg(formulas=("formula", "size"), rho_median=("rho", "median"),
                               rho_mean=("rho", "mean"), top1_min=("top1_min", "mean"),
                               chance=("chance_top1", "mean"), pair_acc=("pair_acc", "mean"),
                               dgap_mae=("dgap_mae", "mean"))
    S = S.loc[["comp", "geo", "topo1", "hybrid", "gbm"]]
    lines = ["Leave-one-cation-out, per held-out formula (>=2 polymorphs)", S.round(3).to_string(), ""]
    W = R.pivot_table(index=["cation", "formula"], columns="model", values=["rho", "pair_acc", "top1_min"])
    from scipy.stats import wilcoxon
    for m in ("rho", "pair_acc"):
        for x, z in (("hybrid", "geo"), ("hybrid", "topo1"), ("hybrid", "gbm"), ("topo1", "geo")):
            d = (W[(m, x)] - W[(m, z)]).dropna()
            lines.append(f"{m:8s} {x} vs {z}: mean diff {d.mean():+.3f}, better {(d > 0).sum()} / worse {(d < 0).sum()}"
                         f" of {len(d)} formulas, wilcoxon p {wilcoxon(d[d != 0]).pvalue:.1e}")
    sp = R[R.model == "hybrid"].spread
    lines += ["", f"HSE polymorph spread per formula: median {sp.median():.2f} eV, IQR "
              f"[{sp.quantile(.25):.2f}, {sp.quantile(.75):.2f}], max {sp.max():.2f}"]
    txt = "\n".join(lines)
    (out / "demo_ranking.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
