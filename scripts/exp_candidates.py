"""List DFT structures of the experimental-pair formulas with space group and W (to match experimental phases)."""
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rework_stats import load_all  # noqa: E402
from rework_v3 import load_selfcalc  # noqa: E402

PATHS = {"jarvis": "data/raw/jarvis/cifs/{}.cif", "mp": "data/raw/mp/cifs/{}.cif",
         "alex": "data/raw/alexandria_sealed/cifs_pbe/{}.cif", "self": "data/raw/selfcalc_sealed/cifs/{}.cif"}
FORM = ["CsPbI3", "CsSnI3", "CsPbBr3", "CsPbCl3", "CsSnBr3", "CsSnCl3", "CsGeI3", "RbPbI3"]


def main():
    warnings.simplefilter("ignore")
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    Ds = load_all()
    Ds["self"] = load_selfcalc()
    rows = []
    for ds, D in Ds.items():
        if ds == "hoip":
            continue
        for r in D[D.formula.isin(FORM)].itertuples():
            try:
                s = Structure.from_file(str(ROOT / PATHS[ds].format(r.id)))
                sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_symbol()
            except Exception:  # noqa: BLE001
                sg = "?"
            rows.append(dict(ds=ds, id=r.id, formula=r.formula, sg=sg, natoms=r.natoms, links=round(r.links_B, 1),
                             angle=round(r.bBXB_mean, 1) if r.bBXB_mean == r.bBXB_mean else None,
                             dBX=round(r.bBX_mean, 3), W=round(r.W, 3), gap=round(r.gap, 3)))
    R = pd.DataFrame(rows).sort_values(["formula", "sg", "ds"])
    R.to_csv(ROOT / "results" / "phase14" / "exp_candidates.csv", index=False)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
