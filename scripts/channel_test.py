"""Phase 10b: split ring persistence into shape and size channels (exploratory, 4 datasets).

    python scripts/channel_test.py -> results/phase10/channel_test.txt

p ~ B-B ~ 2 d_BX sin(theta/2): straighter bridges (smaller gap) and longer bonds (larger gap)
both raise p.  Shape channel p_shape = p / d_BX (dimensionless), size channel d_BX.
1. within-formula Spearman of p with d_BX and with the gap, per dataset
2. leave-one-dataset-out (4 datasets) for law forms with / without the channel split
"""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dev_cross import GAP, load  # noqa: E402
from diagnose import load_alex  # noqa: E402

OUT = ROOT / "results" / "phase10"


def main():
    warnings.simplefilter("ignore")
    Ds = {ds: load(ds) for ds in GAP}
    Ds["alex"] = load_alex()
    for D in Ds.values():
        D["d_BX"] = D.bBX_mean
        D["p_shape"] = D.p / D.bBX_mean
        D["pw_shape"] = D.p_w / D.bBX_mean
        D["BB_shape"] = D.BB_min / D.bBX_mean          # = 2 sin(theta/2) for a straight chain
        D["cos_half"] = np.cos(np.radians(D.BXB_mean) / 2)
    L = []
    for ds, D in Ds.items():
        r = {}
        for a, b in (("p", "d_BX"), ("p", "gap"), ("p_shape", "gap"), ("d_BX", "gap"), ("BXB_mean", "gap"), ("p_shape", "BXB_mean")):
            rr = [spearmanr(d[a], d[b])[0] for _, d in D.groupby("formula") if len(d) >= 3 and d[a].std() > 0 and d[b].std() > 0]
            r[f"{a}~{b}"] = round(float(np.nanmedian(rr)), 2)
        L.append(f"{ds:6s} within-formula median rho {r}")
    terms = ["p", "p_shape", "pw_shape", "d_BX", "BX_offc", "BB_min", "BB_shape", "BXB_mean", "cos_half", "links_B", "f_bridge"]
    med = pd.concat(Ds.values())[terms].median()
    C = {}
    for ds, D in Ds.items():
        X = D[terms].fillna(med)
        C[ds] = (X - X.groupby(D.formula.values).transform("mean"),
                 (D.gap - D.groupby("formula").gap.transform("mean")).values)
    names = list(Ds)
    res = []
    for k in (1, 2, 3, 4):
        for cols in itertools.combinations(terms, k):
            cols = list(cols)
            r = dict(terms="+".join(cols))
            for te in names:
                tr = [d for d in names if d != te]
                w = np.linalg.lstsq(np.vstack([C[d][0][cols].values for d in tr]),
                                    np.concatenate([C[d][1] for d in tr]), rcond=None)[0]
                X, y = C[te]
                p = X[cols].values @ w
                r[te] = 1 - ((y - p) ** 2).sum() / (y ** 2).sum()
            r["min"] = min(r[d] for d in names)
            r["mean"] = np.mean([r[d] for d in names])
            res.append(r)
    R = pd.DataFrame(res).round(3).sort_values("min", ascending=False)
    R.to_csv(OUT / "channel_lodo.csv", index=False)
    L.append("\nLODO over 4 datasets, top 15 by worst case:\n" + R.head(15).to_string(index=False))
    for t in ("p", "p_shape", "p_shape+d_BX", "p_shape+d_BX+BX_offc", "BX_offc+BXB_mean", "BX_offc+BB_min",
              "p+BX_offc+BB_min", "BXB_mean+d_BX+BX_offc", "p_shape+d_BX+BX_offc+BB_min"):
        m = R[R.terms == t]
        if len(m):
            L.append("ref " + m.to_string(index=False, header=False))
    top_topo = R[R.terms.str.contains("p_shape|pw_shape|(^|\\+)p(\\+|$)", regex=True)].head(3)
    top_geo = R[~R.terms.str.contains("p_shape|pw_shape|(^|\\+)p(\\+|$)", regex=True)].head(3)
    L.append("\nbest with topology:\n" + top_topo.to_string(index=False))
    L.append("best without topology:\n" + top_geo.to_string(index=False))
    txt = "\n".join(L)
    print(txt)
    (OUT / "channel_test.txt").write_text(txt)


if __name__ == "__main__":
    main()
