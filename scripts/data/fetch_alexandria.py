"""Fetch ABX3 halides of Ge/Sn/Pb from Alexandria (OPTIMADE) -> SEALED final-test set.

    python scripts/data/fetch_alexandria.py
-> data/raw/alexandria_sealed/{pbe,pbesol}.json  (raw OPTIMADE entries)
Prints counts only; gaps are not looked at until the final evaluation.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "alexandria_sealed"
OUT.mkdir(parents=True, exist_ok=True)
FILT = ('elements HAS ANY "Ge","Sn","Pb" AND elements HAS ANY "F","Cl","Br","I" '
        'AND nelements=3 AND chemical_formula_anonymous="A3BC"')
for db in ("pbe", "pbesol"):
    url = (f"https://alexandria.icams.rub.de/{db}/v1/structures?"
           + urllib.parse.urlencode({"filter": FILT, "page_limit": 100}))
    rows = []
    while url:
        for k in range(5):
            try:
                d = json.load(urllib.request.urlopen(url, timeout=180))
                break
            except Exception as e:  # noqa: BLE001
                print("retry", k, str(e)[:80])
                time.sleep(10)
        else:
            raise SystemExit("failed")
        rows += d["data"]
        url = (d.get("links") or {}).get("next")
        if isinstance(url, dict):
            url = url.get("href")
    (OUT / f"{db}.json").write_text(json.dumps(rows))
    print(db, len(rows), "entries")
