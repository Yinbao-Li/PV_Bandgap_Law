"""Phase 14b analysis: does SOC change the within-formula gap differences or the W slope?

    python scripts/soc_analysis.py -> results/phase14/soc_analysis.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rework_v3 import load_selfcalc  # noqa: E402

SC = ROOT / "data" / "raw" / "selfcalc_sealed"
RNG = np.random.default_rng(0)


def slope(D, col):
    xc = (D.W - D.groupby("formula").W.transform("mean")).values
    yc = (D[col] - D.groupby("formula")[col].transform("mean")).values
    return (xc @ yc) / (xc @ xc)


def main():
    S = pd.DataFrame([json.loads(x) for x in (SC / "qe_soc.jsonl").read_text().splitlines() if x.strip()])
    S = S[S.ok]
    D = load_selfcalc().merge(S[["id", "gap_sr", "gap_soc"]], on="id")
    D = D[(D.gap_soc > 0) & (D.gap_sr > 0)]
    D = D[D.formula.map(D.formula.value_counts()) >= 2].reset_index(drop=True)
    D["d_soc"] = D.gap_soc - D.gap_sr
    L = [f"{len(D)} structures / {D.formula.nunique()} formulas with SR and SOC gaps"]
    L.append("SOC shift by formula (mean, s.d. across polymorphs, eV):")
    L.append(D.groupby("formula").d_soc.agg(["mean", "std", "count"]).round(3).to_string())
    c = {k: (D[k] - D.groupby("formula")[k].transform("mean")) for k in ("gap_sr", "gap_soc", "gap")}
    L.append(f"centred gaps: r(SR, SOC) = {np.corrcoef(c['gap_sr'], c['gap_soc'])[0, 1]:.3f}; "
             f"r(SSSP-PBE, SR-NC) = {np.corrcoef(c['gap'], c['gap_sr'])[0, 1]:.3f}; "
             f"s.d. ratio SOC/SR = {c['gap_soc'].std() / c['gap_sr'].std():.3f}")
    g = list(D.groupby("formula").indices.values())
    out = {}
    for col in ("gap_sr", "gap_soc"):
        bs = []
        for _ in range(2000):
            pick = RNG.integers(0, len(g), len(g))
            Db = D.iloc[np.concatenate([g[i] for i in pick])].reset_index(drop=True)
            Db["formula"] = np.concatenate([np.full(len(g[i]), j) for j, i in enumerate(pick)])
            bs.append(slope(Db, col))
        out[col] = (slope(D, col), *np.percentile(bs, [2.5, 97.5]))
        L.append(f"W slope with {col}: {out[col][0]:.3f} eV [{out[col][1]:.3f}, {out[col][2]:.3f}]")
    for col in ("gap_sr", "gap_soc"):
        xc = (D.W - D.groupby("formula").W.transform("mean")).values
        yc = c[col].values
        L.append(f"R2 of frozen v2 P2 (-1.030*W) on {col}: {1 - ((yc + 1.030 * xc) ** 2).sum() / (yc ** 2).sum():.3f}")
    txt = "\n".join(L)
    print(txt)
    (ROOT / "results" / "phase14" / "soc_analysis.txt").write_text(txt)


if __name__ == "__main__":
    main()
