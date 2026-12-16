"""What does <pers>_BH1 measure?  Within-formula Spearman with geometry and the gap.

    python scripts/pers_meaning.py   -> results/phase6/pers_meaning.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from consensus_law import terms  # noqa: E402

T, y, g = terms()
geo = pd.read_csv(ROOT / "data" / "processed" / "hoip_geo.csv")
X = pd.concat([T[["<pers>_BH1"]], geo.drop(columns="id")], axis=1).assign(gap=y, formula=g)
rows = []
for col in [c for c in X.columns if c not in ("<pers>_BH1", "formula")]:
    within = []
    for f, d in X.groupby("formula"):
        if len(d) >= 4 and d[col].std() > 0 and d["<pers>_BH1"].std() > 0:
            within.append(spearmanr(d["<pers>_BH1"], d[col])[0])
    rows.append(dict(quantity=col, global_spearman=spearmanr(X["<pers>_BH1"], X[col])[0],
                     within_formula_median=np.nanmedian(within), n_formulas=len(within)))
R = pd.DataFrame(rows).sort_values("within_formula_median", key=abs, ascending=False)
R.to_csv(ROOT / "results" / "phase6" / "pers_meaning.csv", index=False)
print(R.round(3).to_string(index=False))
