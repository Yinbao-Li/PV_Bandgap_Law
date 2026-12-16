"""Fetch ABX3 halides of Ge/Sn/Pb from AFLOW (OPTIMADE) -> SEALED final-test set.

    python scripts/data/fetch_aflow.py
-> data/raw/aflow_sealed/parts/{B}{X}.json, then aflow.json (raw OPTIMADE entries).
Prints counts and attribute NAMES only. The 12 B-X queries run in parallel; finished parts are reused.
AFLOW keeps a links.next even on the last page, so paging stops on meta.more_data_available.
"""
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "aflow_sealed"
PARTS = OUT / "parts"
PARTS.mkdir(parents=True, exist_ok=True)
BASE = "https://aflow.org/API/optimade/v1/structures?"


def get(url):
    for k in range(8):
        try:
            return json.load(urllib.request.urlopen(url, timeout=300))
        except Exception as e:  # noqa: BLE001
            print("retry", k, str(e)[:80], flush=True)
            time.sleep(20)
    raise RuntimeError("failed: " + url)


def pair(bx):
    B, X = bx
    part = PARTS / f"{B}{X}.json"
    if part.exists():
        return
    filt = f'elements HAS ALL "{B}","{X}" AND nelements=3'
    url = BASE + urllib.parse.urlencode({"filter": filt, "page_limit": 100})
    rows, scanned = [], 0
    while url:
        d = get(url)
        scanned += len(d["data"])
        rows += [e for e in d["data"] if e["attributes"].get("chemical_formula_anonymous") == "A3BC"]
        nxt = (d.get("links") or {}).get("next")
        url = nxt.get("href") if isinstance(nxt, dict) else nxt
        if not d.get("meta", {}).get("more_data_available") or not d["data"]:
            url = None
    part.write_text(json.dumps(rows))
    print(B, X, len(rows), "of", scanned, flush=True)


pairs = [(b, x) for b in ("Ge", "Sn", "Pb") for x in ("F", "Cl", "Br", "I")]
with ThreadPoolExecutor(6) as ex:
    list(ex.map(pair, pairs))
rows, seen = [], set()
for b, x in pairs:
    for e in json.loads((PARTS / f"{b}{x}.json").read_text()):
        if e["id"] not in seen:
            seen.add(e["id"])
            rows.append(e)
(OUT / "aflow.json").write_text(json.dumps(rows))
names = sorted({k for e in rows for k in e["attributes"] if k.startswith("_")})
print("total", len(rows), "| vendor attribute names:", names, flush=True)
print("DONE", flush=True)
