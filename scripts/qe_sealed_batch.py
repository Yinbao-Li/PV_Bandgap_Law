"""Phase 11d: QE-PBE gaps for the sealed self-computed set. Gaps are written, never printed.

    python scripts/qe_sealed_batch.py --par 4 --np 4
reads data/raw/selfcalc_sealed/retained_ids.txt, appends one JSON line per structure to
data/raw/selfcalc_sealed/qe_gaps.jsonl (resumable). Prints only progress counts and failures.
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topo_sr.qe_gap import run_gap  # noqa: E402

SD = ROOT / "data" / "raw" / "selfcalc_sealed"
LOCK = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--np", type=int, default=4)
    a = ap.parse_args()
    ids = (SD / "retained_ids.txt").read_text().split()
    outf = SD / "qe_gaps.jsonl"
    done = set()
    if outf.exists():
        done = {json.loads(s)["id"] for s in outf.read_text().splitlines() if s.strip()}
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} retained, {len(done)} done, {len(todo)} to run", flush=True)
    cnt = {"n": 0, "fail": 0}

    def job(i):
        r = run_gap(SD / "cifs" / f"{i}.cif", ROOT / "work_qe" / "sealed" / i, nproc=a.np)
        with LOCK:
            with open(outf, "a") as fo:
                fo.write(json.dumps(dict(id=i, **r)) + "\n")
            cnt["n"] += 1
            if not r.get("ok"):
                cnt["fail"] += 1
                print("FAIL", i, r.get("err"), flush=True)
            if cnt["n"] % 10 == 0:
                print(f"{cnt['n']}/{len(todo)} done, {cnt['fail']} failed, last {r.get('seconds')} s", flush=True)

    with ThreadPoolExecutor(a.par) as ex:
        list(ex.map(job, todo))
    print("BATCH_DONE", cnt, flush=True)


if __name__ == "__main__":
    main()
