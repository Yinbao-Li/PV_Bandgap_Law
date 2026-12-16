"""Fetch ternary ABO3 oxides (B = Ti, Zr, Hf, Nb, Ta, Sn) from Alexandria PBE (OPTIMADE).

    python scripts/data/fetch_oxide.py -> data/raw/oxide_sealed/pbe.json
Prints counts only; gaps are not looked at before the oxide pre-registration is written.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "oxide_sealed"
OUT.mkdir(parents=True, exist_ok=True)
FILT = ('elements HAS ANY "Ti","Zr","Hf","Nb","Ta","Sn" AND elements HAS "O" '
        'AND nelements=3 AND chemical_formula_anonymous="A3BC"')
url = "https://alexandria.icams.rub.de/pbe/v1/structures?" + urllib.parse.urlencode({"filter": FILT, "page_limit": 100})
rows, seen = [], set()
while url:
    for k in range(5):
        try:
            d = json.load(urllib.request.urlopen(url, timeout=180))
            break
        except Exception as e:  # noqa: BLE001
            print("retry", k, str(e)[:80], flush=True)
            time.sleep(10)
    else:
        raise SystemExit("failed")
    new = [r for r in d["data"] if r["id"] not in seen]
    if not new:
        break
    seen |= {r["id"] for r in new}
    rows += new
    if not (d.get("meta") or {}).get("more_data_available", True):
        break
    url = (d.get("links") or {}).get("next")
    if isinstance(url, dict):
        url = url.get("href")
    if len(rows) % 1000 < 100:
        print(len(rows), flush=True)
(OUT / "pbe.json").write_text(json.dumps(rows))
print("oxide", len(rows), "entries", round((OUT / "pbe.json").stat().st_size / 1e6, 1), "MB")
