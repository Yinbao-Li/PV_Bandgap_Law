"""Sanity checks of data/processed (phase 2) and the literature baselines."""
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parents[2] / "data" / "processed"
d = pd.read_csv(P / "hoip.csv")
print(d[["nC", "nH", "nN", "nO", "n_cat", "vol_fu", "gap_hse"]].describe().T[["min", "max"]])
print("B", d.B.value_counts().to_dict(), "X", d.X.value_counts().to_dict(), "formulas", d.formula.nunique())
b = pd.read_csv(P / "bartel.csv")
print("is_train", b.is_train.value_counts().to_dict(), "label", b.exp_label.value_counts().to_dict())
te = b[b.is_train != 1]
print("tau test acc", ((te.tau < 4.18) * 2 - 1 == te.exp_label).mean(),
      "| t test acc", (te.t_pred == te.exp_label).mean(),
      "| tau all acc", ((b.tau < 4.18) * 2 - 1 == b.exp_label).mean())
g = pd.read_csv(P / "expt_gap.csv")
print("expt_gap", g.shape, "gap==0:", (g.gap == 0).mean().round(3))
