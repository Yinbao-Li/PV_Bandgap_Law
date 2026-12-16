"""Print rows of a phase-4 results.jsonl:  python scripts/peek_phase4.py results/phase4_smoke"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase4")
for r in map(json.loads, (d / "results.jsonl").read_text().splitlines()):
    print(r["method"], r["split"], r["seed"], f"r2 {r['r2']:.3f} poly {r['r2_poly']:.3f} mae {r['mae']:.3f}",
          "ep", r.get("epochs"), f"{r['time_s']:.0f}s", r.get("expr", "")[:100])
e = d / "errors.jsonl"
if e.exists():
    for r in map(json.loads, e.read_text().splitlines()):
        print("ERR", r["method"], r["split"], r["error"].splitlines()[-1])
