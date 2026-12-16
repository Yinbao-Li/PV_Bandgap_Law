"""Calibrate our QE-PBE gaps against Materials Project PBE gaps on development structures.

    python scripts/qe_calibrate.py --n 12 --par 4 --np 4 -> results/phase11/qe_calibration.csv
Picks MP structures with <= 20 atoms spread over B and X (development data; reading these gaps is allowed).
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topo_sr.qe_gap import run_gap  # noqa: E402

PROC, RAW = ROOT / "data" / "processed", ROOT / "data" / "raw"
OUT = ROOT / "results" / "phase11"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--np", type=int, default=4)
    a = ap.parse_args()
    F = pd.read_csv(PROC / "unified_mp.csv", dtype={"id": str}).merge(pd.read_csv(PROC / "unified_mp_targets.csv", dtype={"id": str}), on="id")
    F = F[F.ok & (F.natoms <= 20) & (F.gap_pbe > 0.05)].copy()
    F["grp"] = F.B + F.X
    pick = F.groupby("grp", group_keys=False).apply(lambda d: d.sort_values("natoms").head(2))
    pick = pick.sample(frac=1, random_state=0).head(a.n)

    def job(r):
        res = run_gap(RAW / "mp" / "cifs" / f"{r.id}.cif", ROOT / "work_qe" / "calib" / r.id, nproc=a.np)
        print(r.id, r.formula, int(r.natoms), "mp", round(r.gap_pbe, 3), "qe", res.get("gap"), res.get("seconds"),
              res.get("err", ""), flush=True)
        return dict(id=r.id, formula=r.formula, natoms=r.natoms, gap_mp=r.gap_pbe, **res)

    with ThreadPoolExecutor(a.par) as ex:
        R = pd.DataFrame(list(ex.map(job, [r for r in pick.itertuples()])))
    R.to_csv(OUT / "qe_calibration.csv", index=False)
    ok = R[R.ok]
    d = ok.gap - ok.gap_mp
    print(f"n={len(ok)}/{len(R)}  mean diff {d.mean():+.3f}  MAE {d.abs().mean():.3f}  r {np.corrcoef(ok.gap, ok.gap_mp)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
