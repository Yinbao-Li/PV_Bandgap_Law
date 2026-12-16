"""Print the distilled phase-6 laws:  python scripts/peek_law.py [results/phase6/law.jsonl]"""
import json
import sys

for r in sorted(map(json.loads, open(sys.argv[1] if len(sys.argv) > 1 else "results/phase6/law.jsonl")),
                key=lambda x: x["seed"]):
    print(f"--- split {r['seed']}: law r2 {r['law']['r2']:.3f} poly {r['law']['r2_poly']:.3f} | nn {r['nn']['r2']:.3f} "
          f"poly {r['nn']['r2_poly']:.3f} | nn3 {r['nn_two_groups']['r2']:.3f}/{r['nn_two_groups']['r2_poly']:.3f} "
          f"| comp-only {r['law_composition_only']['r2']:.3f}")
    print("   coef", [round(c, 3) for c in r["law_coef"]], r["law_terms"])
    for g, i in r["laws"].items():
        print(f"   {g}: {i['expr']}  (fit {i['fit_r2']:.2f}, units {i.get('units_loose')}/{i.get('units_strict')})")
