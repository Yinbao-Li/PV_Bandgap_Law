"""One featurisation pipeline for every dataset (aligned definitions).

    python scripts/unified_features.py <dataset> --jobs 12
datasets: hoip | jarvis | mp | alexandria_pbe | alexandria_pbesol
-> data/processed/unified_<dataset>.csv  (structure features, no gaps)
   data/processed/unified_<dataset>_targets.csv  (gaps; for alexandria_* written to the sealed folder)

Per structure: id, formula, A, B, X, nfu, vol_fu, EN_B, EN_X, Z_X;
ring terms p, p_w, p_rel, n_ring (B-sublattice H1 classes); bonded geometry (tol 1.40);
legacy geometry BX_offc, BXB_min, BXB_mean, BB_min.
"""
import argparse
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
SEALED = RAW / "alexandria_sealed"
B_SET, X_SET = {"Ge", "Sn", "Pb"}, {"F", "Cl", "Br", "I"}
OXIDE = __import__("os").environ.get("TOPO_CHEM") == "oxide"
if OXIDE:   # set TOPO_CHEM=oxide for the oxide generalisation (also switches topo_sr.ph_features)
    B_SET, X_SET = {"Ti", "Zr", "Hf", "Nb", "Ta", "Sn"}, {"O"}
OX_A = {"Nb": {"Li", "Na", "K", "Rb", "Cs", "Ag"}, "Ta": {"Li", "Na", "K", "Rb", "Cs", "Ag"},
        **{b: {"Mg", "Ca", "Sr", "Ba", "Pb", "Cd", "Zn"} for b in ("Ti", "Zr", "Hf", "Sn")}}


def entries(ds):
    """Yield (id, cif_path, target dict, A label)."""
    from pymatgen.core import Lattice, Structure
    if ds == "hoip":
        from topo_sr.pipeline_real import load
        df, _, _ = load("hoip")
        d = RAW / "hoip_kim2017" / "cif" / "cif_merge"
        for _, r in df.iterrows():
            yield str(r.id), str(d / f"{int(r.id):04d}.cif"), dict(gap_hse=r.gap_hse, gap_gga=r.gap_gga), "org"
    elif ds == "jarvis":
        df = pd.read_csv(PROC / "jarvis_abx3.csv")
        for _, r in df.iterrows():
            yield r.id, str(RAW / "jarvis" / "cifs" / f"{r.id}.cif"), dict(gap_opt=r.gap_opt, gap_mbj=r.gap_mbj, ehull=r.ehull), r.A
    elif ds == "mp":
        cdir = RAW / "mp" / "cifs"
        cdir.mkdir(exist_ok=True)
        for e in json.load(open(RAW / "mp" / "mp_abx3.json")):
            p = cdir / f"{e['id']}.cif"
            if not p.exists():
                Structure.from_dict(e["structure"]).to(filename=str(p))
            yield e["id"], str(p), dict(gap_pbe=e["gap_pbe"]), e["A"]
    elif ds.startswith("alexandria_"):
        db = ds.split("_")[1]
        cdir = SEALED / f"cifs_{db}"
        cdir.mkdir(exist_ok=True)
        for e in json.load(open(SEALED / f"{db}.json")):
            a = e["attributes"]
            els = set(a["elements"])
            if len(els & B_SET) != 1 or len(els & X_SET) != 1 or len(els - B_SET - X_SET) != 1:
                continue
            p = cdir / f"{e['id']}.cif"
            if not p.exists():
                Structure(Lattice(a["lattice_vectors"]), a["species_at_sites"],
                          a["cartesian_site_positions"], coords_are_cartesian=True).to(filename=str(p))
            els = set(a["elements"])
            A = (els - B_SET - X_SET).pop()
            tg = {k: a.get(k) for k in a if "gap" in k or "hull" in k}
            yield e["id"], str(p), tg, A
    elif ds == "oxide":
        od = RAW / "oxide_sealed"
        cdir = od / "cifs"
        cdir.mkdir(exist_ok=True)
        for e in json.load(open(od / "pbe.json")):
            a = e["attributes"]
            els = set(a["elements"])
            if len(els & B_SET) != 1 or els & X_SET != {"O"} or len(els - B_SET - X_SET) != 1:
                continue
            B = (els & B_SET).pop()
            A = (els - B_SET - X_SET).pop()
            if A not in OX_A[B]:
                continue
            p = cdir / f"{e['id']}.cif"
            if not p.exists():
                Structure(Lattice(a["lattice_vectors"]), a["species_at_sites"],
                          a["cartesian_site_positions"], coords_are_cartesian=True).to(filename=str(p))
            tg = {k: a.get(k) for k in a if "gap" in k or "hull" in k}
            yield e["id"], str(p), tg, A
    elif ds == "selfcalc":
        sd = RAW / "selfcalc_sealed"
        M = pd.read_csv(sd / "manifest.csv", dtype={"id": str})
        for r in M.itertuples():
            yield r.id, str(sd / "cifs" / f"{r.id}.cif"), dict(e_above_min=r.e_above_min), r.A
    elif ds == "aflow":
        sd = RAW / "aflow_sealed"
        cdir = sd / "cifs"
        cdir.mkdir(exist_ok=True)
        for r in json.load(open(sd / "aflux.json")):
            els = set(r["species"])
            if len(els & B_SET) != 1 or len(els & X_SET) != 1 or len(els - B_SET - X_SET) != 1:
                continue
            sid = r["auid"].replace(":", "_")
            p = cdir / f"{sid}.cif"
            if not p.exists():
                sp = [s for s, n in zip(r["species"], r["composition"]) for _ in range(int(n))]
                Structure(Lattice.from_parameters(*r["geometry"]), sp, r["positions_fractional"]).to(filename=str(p))
            A = (els - B_SET - X_SET).pop()
            tg = {k: r.get(k) for k in ("Egap", "Egap_type", "enthalpy_formation_atom", "spacegroup_relax", "prototype")}
            yield sid, str(p), tg, A
    else:
        raise ValueError(ds)


def feat(args):
    eid, path, A = args
    from pymatgen.core import Element, Structure
    from run_phase5 import GROUPS, _group_of
    from topo_sr import cycle_tokens as CT
    from topo_sr.geo_bonded import BONDED_NAMES, bonded_geo
    from topo_sr.geo_features import GEO_NAMES, geo
    out = dict(id=eid)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = Structure.from_file(path)
        c = s.composition.element_composition
        B = [e.symbol for e in c if e.symbol in B_SET][0]
        X = [e.symbol for e in c if e.symbol in X_SET][0]
        nfu = c[B]
        out.update(A=A, B=B, X=X, nfu=nfu, vol_fu=s.volume / nfu, EN_B=Element(B).X, EN_X=Element(X).X,
                   Z_X=Element(X).Z, formula=(f"{A}{B}{X}3" if A != "org" else s.composition.reduced_formula),
                   natoms=len(s))
        tok, _ = CT.cycles(path)
        tok = np.asarray(tok, float)
        f = {n: i for i, n in enumerate(CT.FEATS)}
        sel = _group_of(tok[None])[0] == GROUPS.index("B_H1") if len(tok) else np.zeros(0, bool)
        if sel.any():
            p, w = tok[sel, f["pers"]], np.maximum(tok[sel, f["copies"]], 1e-9)
            out.update(p=p.mean(), p_w=(p * w).sum() / w.sum(),
                       p_rel=(p / np.maximum(tok[sel, f["death"]], 1e-6)).mean(), n_ring=int(sel.sum()))
        else:
            out.update(p=np.nan, p_w=np.nan, p_rel=np.nan, n_ring=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.update(dict(zip(BONDED_NAMES, bonded_geo(s, 1.40))))
            g = dict(zip(GEO_NAMES, geo(path)))
        out.update(BX_offc=g["BX_offc"], BXB_min=g["BXB_min"], BXB_mean=g["BXB_mean"], BB_min=g["BB_min"])
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out.update(ok=False, err=str(e)[:120])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    E = list(entries(a.dataset))
    with Pool(a.jobs) as pool:
        F = pd.DataFrame(pool.map(feat, [(e[0], e[1], e[3]) for e in E], chunksize=4))
    F.to_csv(PROC / f"unified_{a.dataset}.csv", index=False)
    tgt = pd.DataFrame([dict(id=e[0], **e[2]) for e in E])
    tdir = SEALED if a.dataset.startswith("alexandria_") else ({"aflow": RAW / "aflow_sealed", "selfcalc": RAW / "selfcalc_sealed",
                                                               "oxide": RAW / "oxide_sealed"}.get(a.dataset, PROC))
    tgt.to_csv(tdir / f"unified_{a.dataset}_targets.csv", index=False)
    print(a.dataset, len(F), "structures;", int(F.ok.sum()), "ok;", F.formula.nunique(), "formulas;",
          int((F.groupby("formula").size() >= 2).sum()), "polymorph formulas")


if __name__ == "__main__":
    main()
