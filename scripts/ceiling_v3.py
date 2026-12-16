"""Phase 14a-2: transfer ceiling of a flexible model (GBM on all centred structural terms), LODO over 5 datasets.

    python scripts/ceiling_v3.py -> results/phase14/ceiling_v3.txt
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rework_stats import centre, load_all, r2  # noqa: E402
from rework_v3 import OUT, extra, load_selfcalc  # noqa: E402

TERMS = ["p", "p_w", "p_rel", "n_ring", "bBX_mean", "bBX_offc", "CN_B", "f_bridge", "links_B", "bBXB_mean", "bBXB_min",
         "bBB_mean", "BX_offc", "BXB_min", "BXB_mean", "BB_min", "W", "W1", "dim", "cos_half"]


def main():
    warnings.simplefilter("ignore")
    Ds = load_all()
    Ds["self"] = load_selfcalc()
    Ds = {k: extra(v) for k, v in Ds.items()}
    med = pd.concat(Ds.values())[TERMS].median()
    C = {k: centre(D, TERMS, med) for k, D in Ds.items()}
    L = ["GBM on centred structural terms, leave-one-dataset-out (equal weights)"]
    res = {}
    for te in Ds:
        tr = [d for d in Ds if d != te]
        X = np.vstack([C[d][0] for d in tr])
        y = np.concatenate([C[d][1] for d in tr])
        w = np.concatenate([np.full(len(C[d][1]), 1 / len(C[d][1])) for d in tr])
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        m.fit(X, y, sample_weight=w)
        res[te] = r2(C[te][1], m.predict(C[te][0]))
    L.append(" ".join(f"{k} {v:.3f}" for k, v in res.items()) + f"  min {min(res.values()):.3f}")
    txt = "\n".join(L)
    print(txt)
    (OUT / "ceiling_v3.txt").write_text(txt)


if __name__ == "__main__":
    main()
