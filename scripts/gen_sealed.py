"""Phase 11b: generate a self-computed sealed set of ABX3 polymorphs (structures only).

    python scripts/gen_sealed.py --jobs 12
-> data/raw/selfcalc_sealed/cifs/*.cif, data/raw/selfcalc_sealed/manifest.csv

Targets: A in {Cs,Rb,K}, B in {Ge,Sn,Pb}, X in {Cl,Br,I} (27 formulas).
Templates: distinct structure prototypes (space group + Wyckoff sequence) among development structures
(JARVIS, MP, Alexandria-PBE with hull distance <= 0.1 eV/atom) with <= 20 atoms.
For each target x template: substitute A/B/X, rescale to the median bonded B-X length of that B-X pair,
relax cell+positions with MACE-MP-0 (medium); plus two rattled/strained restarts per candidate
(sigma 0.12 A, 3% strain) to find distorted minima.  Also MACE-relax the development structures of the
target formulas, used only as energy references.  Keep candidates within 0.10 eV/atom of the lowest MACE
energy of the formula (development references included), dedupe among candidates (StructureMatcher).
Duplicates of development structures are removed later by seal_selfcalc.py.  No gap is computed here.
"""
import argparse
import json
import sys
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT = RAW / "selfcalc_sealed"
CIFS = OUT / "cifs"
AS, BS, XS = ["Cs", "Rb", "K"], ["Ge", "Sn", "Pb"], ["Cl", "Br", "I"]
DEV_CIF = {"jarvis": RAW / "jarvis" / "cifs", "mp": RAW / "mp" / "cifs",
           "alexandria_pbe": RAW / "alexandria_sealed" / "cifs_pbe"}
_CALC = None


def calc():
    global _CALC
    if _CALC is None:
        import torch
        torch.set_num_threads(1)
        from mace.calculators import mace_mp
        _CALC = mace_mp(model="medium", device="cpu", default_dtype="float64")
    return _CALC


def relax(atoms, fmax=0.02, steps=400):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    atoms = atoms.copy()
    atoms.calc = calc()
    opt = FIRE(FrechetCellFilter(atoms), logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return atoms, atoms.get_potential_energy() / len(atoms), opt.nsteps < steps


def proto_key(s):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    try:
        sga = SpacegroupAnalyzer(s, symprec=0.1)
        ds = sga.get_symmetry_dataset()
        w = ds.wyckoffs if hasattr(ds, "wyckoffs") else ds["wyckoffs"]
        return f"{sga.get_space_group_number()}_{''.join(sorted(w))}_{len(s)}"
    except Exception:  # noqa: BLE001
        return None


def templates():
    rows = []
    for ds, cdir in DEV_CIF.items():
        F = pd.read_csv(PROC / f"unified_{ds}.csv", dtype={"id": str})
        F = F[F.ok & (F.natoms <= 20) & F.A.isin(["Li", "Na", "K", "Rb", "Cs", "Tl", "In", "Ag", "Cu"])]
        if ds == "alexandria_pbe":
            T = pd.read_csv(RAW / "alexandria_sealed" / "unified_alexandria_pbe_targets.csv", dtype={"id": str})
            F = F.merge(T[["id", "_alexandria_hull_distance"]], on="id")
            F = F[F._alexandria_hull_distance <= 0.1]
        for r in F.itertuples():
            rows.append(dict(ds=ds, id=r.id, A=r.A, B=r.B, X=r.X, path=str(cdir / f"{r.id}.cif"), d=r.bBX_mean))
    return pd.DataFrame(rows)


def substitute(args):
    tpath, tA, tB, tX, A, B, X, d_t, d0, seed = args
    warnings.simplefilter("ignore")
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    s = Structure.from_file(tpath)
    s.replace_species({tA: A, tB: B, tX: X})
    s.scale_lattice(s.volume * (d0 / d_t) ** 3)
    at = AseAtomsAdaptor.get_atoms(s)
    out = []
    rng = np.random.default_rng(seed)
    for k in range(3):
        a = at.copy()
        if k:
            a.positions += rng.normal(0, 0.12, a.positions.shape)
            a.set_cell(a.cell @ (np.eye(3) + rng.uniform(-0.03, 0.03, (3, 3))), scale_atoms=True)
        try:
            r, e, conv = relax(a)
            out.append((AseAtomsAdaptor.get_structure(r).as_dict(), e, conv, k))
        except Exception:  # noqa: BLE001
            pass
    return out


def ref_energy(path):
    warnings.simplefilter("ignore")
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    try:
        _, e, _ = relax(AseAtomsAdaptor.get_atoms(Structure.from_file(path)))
        return e
    except Exception:  # noqa: BLE001
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--nproto", type=int, default=15)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    CIFS.mkdir(parents=True, exist_ok=True)
    T = templates()
    T["key"] = [proto_key(Structure.from_file(p)) for p in T.path]
    T = T.dropna(subset=["key"])
    reps = T.groupby("key").head(1).copy()
    reps["n"] = reps.key.map(T.key.value_counts())
    reps = reps.sort_values("n", ascending=False).head(a.nproto)
    d0 = T.groupby(["B", "X"]).d.median().to_dict()
    print(len(T), "dev structures <=20 atoms;", len(reps), "prototypes", flush=True)
    jobs, meta = [], []
    for A in AS:
        for B in BS:
            for X in XS:
                for i, r in enumerate(reps.itertuples()):
                    jobs.append((r.path, r.A, r.B, r.X, A, B, X, r.d, d0[(B, X)], (zlib.crc32(f"{A}{B}{X}".encode()) + 7919 * i) % 2**31))
                    meta.append(dict(formula=f"{A}{B}{X}3", A=A, B=B, X=X, template=f"{r.ds}:{r.id}", proto=r.key))
    # development references of the target formulas
    refs = T[T.A.isin(AS) & T.B.isin(BS) & T.X.isin(XS)].copy()
    refs["formula"] = refs.A + refs.B + refs.X + "3"
    print(len(jobs), "substitution jobs;", len(refs), "reference relaxations", flush=True)
    with Pool(a.jobs) as pool:
        res = pool.map(substitute, jobs, chunksize=1)
        refs["e"] = pool.map(ref_energy, list(refs.path), chunksize=1)
    rows = []
    for m, rr in zip(meta, res):
        for sd, e, conv, k in rr:
            rows.append(dict(m, e_pa=e, conv=conv, restart=k, sdict=sd))
    C = pd.DataFrame(rows)
    C = C[C.conv]
    emin = pd.concat([C.groupby("formula").e_pa.min(), refs.groupby("formula").e.min()], axis=1).min(axis=1)
    C["e_above_min"] = C.e_pa - C.formula.map(emin)
    C = C[C.e_above_min <= 0.10].sort_values("e_pa")
    sm = StructureMatcher()
    keep = []
    for f_, g in C.groupby("formula"):
        uniq = []
        for idx, r in g.iterrows():
            s = Structure.from_dict(r.sdict)
            if not any(sm.fit(s, u) for u in uniq):
                uniq.append(s)
                keep.append(idx)
    C = C.loc[keep].reset_index(drop=True)
    C["id"] = [f"sc{i:04d}" for i in range(len(C))]
    for r in C.itertuples():
        Structure.from_dict(r.sdict).to(filename=str(CIFS / f"{r.id}.cif"))
    C["natoms"] = [len(s["sites"]) for s in C.sdict]
    C.drop(columns=["sdict"]).to_csv(OUT / "manifest.csv", index=False)
    refs.drop(columns=["path"]).to_csv(OUT / "mace_refs.csv", index=False)
    print(len(C), "unique candidates within 0.1 eV/atom;", C.formula.nunique(), "formulas;",
          int((C.formula.value_counts() >= 2).sum()), "with >=2", flush=True)
    print(C.groupby("formula").size().describe().round(1).to_dict(), flush=True)


if __name__ == "__main__":
    main()
