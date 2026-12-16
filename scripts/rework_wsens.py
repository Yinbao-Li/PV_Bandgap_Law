"""Phase 12b: sensitivity of the bandwidth proxy W to its fixed form (dev only).

    python scripts/rework_wsens.py -> results/phase12/w_sensitivity.txt

W = (bridges/6) * |cos theta|^m * (d/3)^-n ; textbook choice m=2, n=2.  We vary m, n and the
bridge factor to show the transfer result is not tuned to one form.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rework_stats import OUT, centre, load_all, lodo, r2  # noqa: E402


def main():
    warnings.simplefilter("ignore")
    Ds = load_all()
    rows = []
    for m in (1, 2, 4):
        for n in (0, 2, 3.5):
            for bridge in ("links", "none"):
                name = f"W_m{m}_n{n}_{bridge}"
                for D in Ds.values():
                    lk = D.links_B.fillna(0).round().clip(0, 6)
                    th = D.bBXB_mean.fillna(D.BXB_mean)
                    f = lk / 6 if bridge == "links" else (lk > 0).astype(float)
                    D[name] = np.where(lk > 0, f * np.abs(np.cos(np.radians(th))) ** m * (D.bBX_mean / 3.0) ** -n, 0.0)
                for cols in ([name], [name, "BX_offc"]):
                    med = pd.concat(Ds.values())[cols].median()
                    W = lodo(Ds, med, cols)
                    r = dict(form=name, law="+".join(cols))
                    for te, w in W.items():
                        X, y = centre(Ds[te], cols, med)
                        r[te] = r2(y, X @ w)
                    r["min"] = min(r[d] for d in Ds)
                    rows.append(r)
    R = pd.DataFrame(rows).round(3).sort_values("min", ascending=False)
    txt = R.to_string(index=False)
    print(txt)
    (OUT / "w_sensitivity.txt").write_text(txt)


if __name__ == "__main__":
    main()
