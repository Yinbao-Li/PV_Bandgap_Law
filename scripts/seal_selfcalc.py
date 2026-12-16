"""Phase 11c: dedupe the self-computed candidates against ALL development data and freeze the sealed set.

    python scripts/seal_selfcalc.py -> data/raw/selfcalc_sealed/retained_ids.txt, results/phase11/seal_selfcalc.json
Needs data/processed/unified_selfcalc.csv (run unified_features.py selfcalc first). Structure-only.
"""
import datetime
import hashlib
import json
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
SD = RAW / "selfcalc_sealed"
OUT = ROOT / "results" / "phase11"
DEV = {"jarvis": RAW / "jarvis" / "cifs", "mp": RAW / "mp" / "cifs",
       "alexandria_pbe": RAW / "alexandria_sealed" / "cifs_pbe",
       "alexandria_pbesol": RAW / "alexandria_sealed" / "cifs_pbesol", "aflow": RAW / "aflow_sealed" / "cifs"}


def main():
    warnings.simplefilter("ignore")
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    F = pd.read_csv(PROC / "unified_selfcalc.csv", dtype={"id": str})
    M = pd.read_csv(SD / "manifest.csv", dtype={"id": str})
    n0 = len(F)
    F = F[F.ok].reset_index(drop=True)
    dev = {}
    for ds, cdir in DEV.items():
        D = pd.read_csv(PROC / f"unified_{ds}.csv", dtype={"id": str})
        for r in D[D.ok].itertuples():
            dev.setdefault(r.formula, []).append(cdir / f"{r.id}.cif")
    sm = StructureMatcher()
    cache, dup = {}, []
    for r in F.itertuples():
        s = Structure.from_file(SD / "cifs" / f"{r.id}.cif")
        hit = False
        for p in dev.get(r.formula, []):
            if p not in cache:
                cache[p] = Structure.from_file(p)
            if sm.fit(s, cache[p]):
                hit = True
                break
        dup.append(hit)
    F["dup"] = dup
    K = F[~F.dup]
    K = K[K.formula.map(K.formula.value_counts()) >= 2]
    ids = sorted(K.id)
    (SD / "retained_ids.txt").write_text("\n".join(ids))
    K = K.merge(M[["id", "proto", "e_above_min", "restart"]], on="id", how="left")
    seal = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), candidates=n0, featurised_ok=len(F),
                duplicates_of_dev=int(F.dup.sum()), retained_structures=len(ids),
                retained_formulas=int(K.formula.nunique()),
                per_formula=K.formula.value_counts().describe().round(1).to_dict(),
                natoms=K.natoms.describe().round(1).to_dict(),
                conn_links_B=K.links_B.round().clip(upper=6).value_counts().sort_index().to_dict(),
                B=K.B.value_counts().to_dict(), X=K.X.value_counts().to_dict(),
                from_rattled_restart=int((K.restart > 0).sum()),
                sha256_retained_ids=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                sha256_cifs=hashlib.sha256(b"".join((SD / "cifs" / f"{i}.cif").read_bytes() for i in ids)).hexdigest())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "seal_selfcalc.json").write_text(json.dumps(seal, indent=1, default=str))
    print(json.dumps(seal, indent=1, default=str))


if __name__ == "__main__":
    main()
