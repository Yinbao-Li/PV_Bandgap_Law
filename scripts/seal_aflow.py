"""Phase 11: seal the AFLOW test set (structure-only processing; gaps are never read here).

    python scripts/seal_aflow.py -> results/phase11/seal.json
Removes AFLOW structures that match (StructureMatcher) any JARVIS, MP or Alexandria (pbe, pbesol)
structure of the same formula, keeps the pre-registered domain on structure grounds only
(featurisation ok, A in A_OK), and records counts and SHA-256 checksums of the target file and of the
retained id list.  The target file is hashed as bytes, not parsed.
"""
import datetime
import hashlib
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dev_cross import A_OK  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
SD = RAW / "aflow_sealed"
OUT = ROOT / "results" / "phase11"
OUT.mkdir(parents=True, exist_ok=True)


def dev_paths():
    d = {}
    for ds, cdir in (("jarvis", RAW / "jarvis" / "cifs"), ("mp", RAW / "mp" / "cifs"),
                     ("alexandria_pbe", RAW / "alexandria_sealed" / "cifs_pbe"),
                     ("alexandria_pbesol", RAW / "alexandria_sealed" / "cifs_pbesol")):
        F = pd.read_csv(PROC / f"unified_{ds}.csv", dtype={"id": str})
        for _, r in F[F.ok].iterrows():
            d.setdefault(r.formula, []).append(cdir / f"{r.id}.cif")
    return d


def main():
    warnings.simplefilter("ignore")
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    F = pd.read_csv(PROC / "unified_aflow.csv", dtype={"id": str})
    n0 = len(F)
    F = F[F.ok & F.A.isin(A_OK)].reset_index(drop=True)
    dev = dev_paths()
    sm = StructureMatcher()
    cache, keep = {}, []
    for r in F.itertuples():
        s = Structure.from_file(SD / "cifs" / f"{r.id}.cif")
        dup = False
        for p in dev.get(r.formula, []):
            if p not in cache:
                cache[p] = Structure.from_file(p)
            if sm.fit(s, cache[p]):
                dup = True
                break
        keep.append(not dup)
    F["keep"] = keep
    K = F[F.keep]
    K = K[K.formula.map(K.formula.value_counts()) >= 2]
    ids = sorted(K.id)
    (SD / "retained_ids.txt").write_text("\n".join(ids))
    tgt = SD / "unified_aflow_targets.csv"
    seal = dict(created=datetime.datetime.now().isoformat(timespec="seconds"),
                featurised=n0, in_domain=len(F), duplicates_of_dev=int((~F.keep).sum()),
                retained_structures=len(ids), retained_formulas=int(K.formula.nunique()),
                A=K.A.value_counts().to_dict(), B=K.B.value_counts().to_dict(),
                conn_links_B=K.links_B.round().clip(upper=6).value_counts().sort_index().to_dict(),
                sha256_targets=hashlib.sha256(tgt.read_bytes()).hexdigest(),
                sha256_retained_ids=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                target_columns=pd.read_csv(tgt, nrows=0).columns.tolist())
    (OUT / "seal.json").write_text(json.dumps(seal, indent=1, default=str))
    print(json.dumps(seal, indent=1, default=str))


if __name__ == "__main__":
    main()
