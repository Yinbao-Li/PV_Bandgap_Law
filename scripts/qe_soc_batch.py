"""Phase 14b: SOC robustness of within-formula gap differences on the (now unsealed) self-computed set.

    python scripts/qe_soc_batch.py --list            # show selection
    python scripts/qe_soc_batch.py --workers 4 --np 4

Selection: Cs-based Pb and Sn formulas (6), structures with <= 10 atoms, formulas keeping >= 3 such polymorphs.
Resumable; appends to data/raw/selfcalc_sealed/qe_soc.jsonl.
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SC = ROOT / "data" / "raw" / "selfcalc_sealed"
OUTF = SC / "qe_soc.jsonl"
LOCK = threading.Lock()


def selection():
    F = pd.read_csv(ROOT / "data" / "processed" / "unified_selfcalc.csv", dtype={"id": str})
    keep = set((SC / "retained_ids.txt").read_text().split())
    G = pd.DataFrame([json.loads(x) for x in (SC / "qe_gaps.jsonl").read_text().splitlines() if x.strip()])
    G["id"] = G["id"].astype(str)
    F = F[F.id.isin(keep) & F.ok].merge(G[["id", "gap"]], on="id")
    F = F[(F.A == "Cs") & F.B.isin(["Pb", "Sn"]) & (F.natoms <= 10) & (F.gap > 0)]
    F = F[F.formula.map(F.formula.value_counts()) >= 3]
    return F.sort_values(["formula", "natoms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--np", type=int, default=4)
    a = ap.parse_args()
    S = selection()
    print(len(S), "structures", S.formula.nunique(), "formulas", S.formula.value_counts().to_dict(), flush=True)
    if a.list:
        return
    from topo_sr.qe_soc import run_soc_pair
    done = set()
    if OUTF.exists():
        done = {json.loads(x)["id"] for x in OUTF.read_text().splitlines() if x.strip()}
    todo = [i for i in S.id if i not in done]
    cnt = {"n": 0, "fail": 0}

    def job(i):
        r = run_soc_pair(SC / "cifs" / f"{i}.cif", ROOT / "data" / "qe_soc_work" / i, nproc=a.np)
        with LOCK:
            with open(OUTF, "a") as fo:
                fo.write(json.dumps(dict(id=i, **r)) + "\n")
            cnt["n"] += 1
            cnt["fail"] += 0 if r["ok"] else 1
            print(f"{cnt['n']}/{len(todo)} done, {cnt['fail']} failed, last {r['seconds']} s {r.get('err', '')}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(job, todo))
    print("BATCH_DONE", cnt, flush=True)


if __name__ == "__main__":
    main()
