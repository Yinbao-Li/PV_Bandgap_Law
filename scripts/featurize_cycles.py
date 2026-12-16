"""Representative-cycle tokens for all HOIP structures (phase 5).

    python scripts/featurize_cycles.py [--jobs 16] [--test]

Writes data/processed/hoip_cycles.npz: tokens (N, T, F), mask (N, T),
dist (N, T, T) minimum-image centroid distances, ids, feature names.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topo_sr import cycle_tokens as C  # noqa: E402

CIF = ROOT / "data" / "raw" / "hoip_kim2017" / "cif" / "cif_merge"
PROC = ROOT / "data" / "processed"


def work(i):
    t, d = C.cycles(CIF / f"{i:04d}.cif")
    return i, t, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    ids = pd.read_csv(PROC / "hoip.csv")["id"].astype(int).tolist()
    if a.test:
        for i in (1, 100, 500, 925, 1300):
            t0 = time.time()
            _, t, d = work(i)
            df = pd.DataFrame(t, columns=C.FEATS)
            print(i, t.shape, f"{time.time() - t0:.1f}s")
            print(df[["pers", "H1", "c_BX", "c_X", "c_B", "c_org", "c_all", "n_atoms", "d_N", "bridge_ang",
                      "copies"]].round(2).to_string())
        return
    with Pool(a.jobs) as p:
        res = sorted(p.map(work, ids, chunksize=8))
    T = max(len(r[1]) for r in res)
    tok = np.zeros((len(res), T, len(C.FEATS)), np.float32)
    mask = np.zeros((len(res), T), bool)
    dist = np.zeros((len(res), T, T), np.float32)
    for k, (_, t, d) in enumerate(res):
        tok[k, :len(t)] = t
        mask[k, :len(t)] = True
        dist[k, :len(t), :len(t)] = d
    np.savez_compressed(PROC / "hoip_cycles.npz", tokens=tok, mask=mask, dist=dist,
                        ids=np.array([r[0] for r in res]), feats=np.array(C.FEATS))
    n = mask.sum(1)
    print(f"{len(res)} structures, T={T}, tokens per structure mean {n.mean():.1f} min {n.min()} max {n.max()}")


if __name__ == "__main__":
    main()
