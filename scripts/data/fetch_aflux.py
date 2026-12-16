"""Fetch ABX3 halides of Ge/Sn/Pb from AFLOW via AFLUX -> SEALED final-test set.

    python scripts/data/fetch_aflux.py
-> data/raw/aflow_sealed/aflux.json (raw AFLUX records, incl. Egap; values are not printed).
AFLUX: ',' = AND; atoms are listed grouped by `species` with counts `composition`.
"""
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "aflow_sealed"
OUT.mkdir(parents=True, exist_ok=True)
KEYS = "compound,auid,aurl,species,composition,natoms,geometry,positions_fractional,Egap,Egap_type,enthalpy_formation_atom,spacegroup_relax,prototype"


def get(url):
    for k in range(8):
        try:
            return json.load(urllib.request.urlopen(url, timeout=600))
        except Exception as e:  # noqa: BLE001
            print("retry", k, str(e)[:80], flush=True)
            time.sleep(20)
    raise RuntimeError("failed: " + url)


rows, seen = [], set()
for B in ("Ge", "Sn", "Pb"):
    for X in ("F", "Cl", "Br", "I"):
        page, got = 1, 0
        while True:
            url = f"https://aflow.org/API/aflux/?species({B},{X}),nspecies(3),{KEYS},paging({page},500),format(json)"
            d = get(url)
            recs = list(d.values()) if isinstance(d, dict) else d
            if not recs:
                break
            for r in recs:
                c = dict(zip(r.get("species", []), r.get("composition", [])))
                nb, nx = c.get(B, 0), c.get(X, 0)
                others = [v for s, v in c.items() if s not in (B, X)]
                if nb and nx == 3 * nb and len(others) == 1 and others[0] == nb and r["auid"] not in seen:
                    seen.add(r["auid"])
                    rows.append(r)
                    got += 1
            if len(recs) < 500:
                break
            page += 1
        print(B, X, got, flush=True)
(OUT / "aflux.json").write_text(json.dumps(rows))
print("total", len(rows), "| keys:", sorted({k for r in rows for k in r}), flush=True)
print("DONE", flush=True)
