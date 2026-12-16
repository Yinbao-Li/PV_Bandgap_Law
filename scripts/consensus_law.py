"""Phase 6b: fixed-form consensus laws, refitted per split (least squares).

    python scripts/consensus_law.py [--out results/phase6]

The forms are taken from the terms that recur in the phase-6 distilled laws
(topological) and in the phase-4/4b PySR laws (geometric); only the linear
coefficients are fitted on each training set, so every law has the same,
fixed, readable form on every split.

  comp     a0 + a1 sqrt(vol_fu/Z_X) + a2 EN_X + a3 EN_B
  topo1    comp + a4 <pers>_BH1                      (one topological term)
  topo     comp + a4 <pers>_BH1 + a5 <edge_ratio/death>_BH1
           (<.>_BH1 = mean over the B-sublattice loop classes, i.e. the
            corner-sharing B-X-B rings; pers = their persistence in A)
  geo      comp + a4 BX_offc + a5 log(BXB_min)
  geo1     comp + a4 BXB_mean                         (one geometric term)
  geo_angle_BB  comp + a4 BXB_mean + a5 BB_min        (the two quantities <pers>_BH1 tracks)
  hybrid   topo + geo terms
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from topo_sr import cycle_tokens as CT  # noqa: E402
from topo_sr.pipeline_real import load, make_split  # noqa: E402
from run_phase4 import metrics  # noqa: E402
from run_phase5 import GROUPS, _group_of  # noqa: E402

PROC = ROOT / "data" / "processed"


def terms():
    df, chem, target = load("hoip")
    geo = pd.read_csv(PROC / "hoip_geo.csv")
    z = np.load(PROC / "hoip_cycles.npz")
    tok, mask = z["tokens"], z["mask"]
    sel = mask & (_group_of(tok) == GROUPS.index("B_H1"))
    f = {n: i for i, n in enumerate(CT.FEATS)}

    def bmean(v):
        cnt = sel.sum(1)
        return np.where(cnt > 0, (v * sel).sum(1) / np.maximum(cnt, 1), np.nan)

    T = pd.DataFrame({
        "sqrt(vol_fu/Z_X)": np.sqrt(df.vol_fu / df.Z_X), "EN_X": df.EN_X, "EN_B": df.EN_B,
        "<pers>_BH1": bmean(tok[..., f["pers"]]),
        "<edge_ratio/death>_BH1": bmean(tok[..., f["edge_ratio"]] / np.maximum(tok[..., f["death"]], 1e-6)),
        "BX_offc": geo.BX_offc, "log(BXB_min)": np.log(geo.BXB_min), "BXB_mean": geo.BXB_mean,
        "BB_min": geo.BB_min})
    T = T.fillna(T.median())
    return T, df[target].values.astype(float), df["formula"].values


FORMS = {
    "comp": ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B"],
    "topo": ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B", "<pers>_BH1", "<edge_ratio/death>_BH1"],
    "topo1": ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B", "<pers>_BH1"],
    "geo": ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B", "BX_offc", "log(BXB_min)"],
    "geo1": ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B", "BXB_mean"],
    "geo_angle_BB": ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B", "BXB_mean", "BB_min"],
    "hybrid": ["sqrt(vol_fu/Z_X)", "EN_X", "EN_B", "<pers>_BH1", "<edge_ratio/death>_BH1", "BX_offc", "log(BXB_min)"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase6")
    a = ap.parse_args()
    T, y, g = terms()
    rows = []
    for sp in ("group", "random", "loo_Sn"):
        for s in range(1 if sp == "loo_Sn" else 10):
            tr, te = make_split("hoip", sp, 0, s)
            for nm, cols in FORMS.items():
                A = np.column_stack([np.ones(len(y)), T[cols].values])
                coef = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
                rows.append(dict(split=sp, seed=s, law=nm, **metrics(y[te], A[te] @ coef, g[te])))
    R = pd.DataFrame(rows)
    R.to_csv(Path(a.out) / "consensus_law.csv", index=False)
    summ = R.groupby(["law", "split"])[["r2", "r2_poly"]].mean().unstack("split").round(3)
    print(summ.to_string())
    tests = []
    for x, z in (("topo", "geo"), ("topo1", "geo"), ("topo1", "geo1"), ("topo1", "geo_angle_BB"),
                 ("topo1", "topo"), ("topo", "comp"), ("hybrid", "geo"), ("hybrid", "topo")):
        for sp in ("group", "random"):
            for m in ("r2", "r2_poly"):
                A_ = R[(R.law == x) & (R.split == sp)].set_index("seed")[m]
                B_ = R[(R.law == z) & (R.split == sp)].set_index("seed")[m]
                d = A_ - B_
                tests.append(dict(a=x, b=z, split=sp, metric=m, diff=round(d.mean(), 4),
                                  p=round(wilcoxon(d).pvalue, 4), positive=int((d > 0).sum())))
    print(pd.DataFrame(tests).to_string(index=False))
    # coefficients on all data, standardised terms (effect per sd) with bootstrap sd
    fits = {}
    rng = np.random.default_rng(0)
    for nm, cols in FORMS.items():
        Z = (T[cols] - T[cols].mean()) / T[cols].std()
        A = np.column_stack([np.ones(len(y)), Z.values])
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        boot = [np.linalg.lstsq(A[i], y[i], rcond=None)[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(200))]
        raw = np.linalg.lstsq(np.column_stack([np.ones(len(y)), T[cols].values]), y, rcond=None)[0]
        fits[nm] = dict(terms=["1"] + cols, raw_coef=[float(c) for c in raw], std_coef=[float(c) for c in coef],
                        std_coef_sd=[float(c) for c in np.std(boot, 0)])
        print(nm, " + ".join(f"{c:+.3f}*{t}" for c, t in zip(raw, ["1"] + cols)))
        print("   per-sd effect:", ", ".join(f"{t} {c:+.3f}±{e:.3f}" for t, c, e in
                                           zip(cols, coef[1:], np.std(boot, 0)[1:])))
    (Path(a.out) / "consensus_law.json").write_text(json.dumps(dict(
        summary={f"{k[0]}|{k[1]}": v for k, v in summ.stack().to_dict(orient="index").items()} if False else None,
        tests=tests, fits=fits), indent=1, default=str))


if __name__ == "__main__":
    main()
