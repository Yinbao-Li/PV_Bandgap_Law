"""Pull ABX3 halide perovskite candidates out of JARVIS-DFT (dft_3d) and write CIFs.

    python scripts/data/jarvis_perovskites.py
-> data/raw/jarvis/cifs/<jid>.cif, data/processed/jarvis_abx3.csv
B in {Ge, Sn, Pb}, X in {F, Cl, Br, I}, formula A1 B1 X3 per formula unit (any A).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "jarvis"
CIF = RAW / "cifs"
CIF.mkdir(parents=True, exist_ok=True)

from jarvis.core.atoms import Atoms  # noqa: E402
from jarvis.db.figshare import data  # noqa: E402

B_SET, X_SET = {"Ge", "Sn", "Pb"}, {"F", "Cl", "Br", "I"}
rows = []
for e in data("dft_3d", store_dir=str(RAW)):
    at = Atoms.from_dict(e["atoms"])
    comp = at.composition.to_dict()
    els = set(comp)
    B = els & B_SET
    X = els & X_SET
    if len(B) != 1 or len(X) != 1:
        continue
    B, X = B.pop(), X.pop()
    rest = els - {B, X}
    nB, nX = comp[B], comp[X]
    if nX != 3 * nB:
        continue
    if len(rest) == 1:                      # inorganic A
        A = rest.pop()
        if comp[A] != nB or A in B_SET | X_SET:
            continue
    elif rest and rest <= {"C", "H", "N", "O"}:
        A = "org"
    else:
        continue
    gap_mbj, gap_opt = e.get("mbj_bandgap"), e.get("optb88vdw_bandgap")
    if not isinstance(gap_opt, (int, float)):
        continue
    pm = at.pymatgen_converter()
    pm.to(filename=str(CIF / f"{e['jid']}.cif"))
    rows.append(dict(id=e["jid"], A=A, B=B, X=X, formula=f"{A}{B}{X}3" if A != "org" else pm.composition.reduced_formula,
                     nfu=int(nB), vol_fu=pm.volume / nB, spg=e.get("spg_symbol"),
                     gap_mbj=gap_mbj if isinstance(gap_mbj, (int, float)) else np.nan, gap_opt=gap_opt,
                     ehull=e.get("ehull")))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "processed" / "jarvis_abx3.csv", index=False)
print(len(df), "entries;", df.formula.nunique(), "formulas;", df.gap_mbj.notna().sum(), "with mBJ")
print(df.groupby("formula").size().value_counts().sort_index().to_string())
print(df.A.value_counts().to_string())
