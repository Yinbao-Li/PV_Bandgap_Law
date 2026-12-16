"""Phase 2: build descriptor tables from the raw downloads (needs pymatgen).

    python scripts/data/featurize_phase2.py          # writes data/processed/*.csv

bartel.csv    576 ABX3 compounds; target exp_label (+1 perovskite / -1 not);
              primaries nA nB nX rA rB rX (Shannon radii, as in Bartel 2019) and
              elemental properties of the A, B, X sites; also tau, t and Bartel's
              own train/test flag (is_train) for reference.
hoip.csv      1,346 hybrid perovskites (Kim 2017); target HSE06 gap; B-site and
              X-site elemental properties, organic-cation atom counts, volume and
              density per formula unit.  'formula' groups polymorphs.
expt_gap.csv  4,604 compositions (matbench_expt_gap); target experimental gap;
              Magpie-style composition statistics (fraction-weighted mean, min,
              max, range, mean abs. deviation) of nine elemental properties.

Missing elemental values (a few noble gases / f-elements) are filled with
the column median and counted in the log.
"""
from __future__ import annotations

import gzip
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"


def _num(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def eprops(sym):
    e = Element(sym)
    ie = np.nan
    try:
        ie = e.ionization_energies[0]
    except Exception:
        pass
    return dict(EN=_num(e.X), Z=float(e.Z), row=float(e.row), group=float(e.group),
                mass=_num(e.atomic_mass), IE1=_num(ie), mend=_num(e.mendeleev_no),
                rat=_num(e.atomic_radius), Tm=_num(e.melting_point))


def _fill(df, cols):
    n = int(df[cols].isna().sum().sum())
    df[cols] = df[cols].fillna(df[cols].median())
    return n


# ---------------------------------------------------------------- Bartel
def bartel():
    d = pd.read_csv(RAW / "bartel2019" / "TableS1.csv")
    d = d.rename(columns={"rA (Ang)": "rA", "rB (Ang)": "rB", "rX (Ang)": "rX"})
    out = d[["ABX3", "exp_label", "is_train", "A", "B", "X", "nA", "nB", "nX",
             "rA", "rB", "rX", "t", "tau", "tau_pred", "t_pred"]].copy()
    feat = ["nA", "nB", "nX", "rA", "rB", "rX"]
    for site in "ABX":
        P = pd.DataFrame([eprops(s) for s in d[site]])
        for p in ("EN", "Z", "row", "group", "mass", "IE1", "mend"):
            out[f"{p}_{site}"] = P[p].values
            feat.append(f"{p}_{site}")
    out["nX"] = -out["nX"]          # positive anion charge magnitude (log / sqrt usable)
    nmiss = _fill(out, feat)
    return out, feat, "exp_label", nmiss


# ---------------------------------------------------------------- HOIP
_KEYS = {
    "Label": "label", "Organic cation chemical formula": "cation",
    "Atom types": "types", "Number of each atom": "counts",
    "Bandgap, HSE06 (eV)": "gap_hse", "Bandgap, GGA (eV)": "gap_gga",
    "Volume of the unit cell (A^3)": "volume", "Density (g/cm^3)": "density",
}


def _parse_cif(path):
    """Header properties; atom counts from the atom_site block (the header's
    'Number of each atom' line drops a count in 80 files, e.g. the O of NH3OH)."""
    rec, cnt = {"id": path.stem}, {}
    for line in path.read_text(errors="ignore").splitlines():
        m = re.match(r"#\s*([^:]+):\s*(.*)$", line)
        if m and m.group(1).strip() in _KEYS:
            rec[_KEYS[m.group(1).strip()]] = m.group(2).strip()
        tok = line.split()
        if len(tok) == 6 and re.fullmatch(r"[A-Z][a-z]?\d+", tok[0]):
            cnt[tok[1]] = cnt.get(tok[1], 0) + 1
    rec["cnt"] = cnt
    return rec


def hoip():
    files = sorted((RAW / "hoip_kim2017" / "cif").rglob("*.cif"))
    rows = []
    for f in files:
        r = _parse_cif(f)
        cnt = r["cnt"]
        types, counts = list(cnt), list(cnt.values())
        B = [t for t in types if t in ("Ge", "Sn", "Pb")][0]
        X = [t for t in types if t in ("F", "Cl", "Br", "I")][0]
        z = cnt[B]                                     # formula units per cell
        row = dict(id=r["id"], label=r["label"], cation=r["cation"], B=B, X=X,
                   gap_hse=float(r["gap_hse"]), gap_gga=float(r["gap_gga"]),
                   nC=cnt.get("C", 0) / z, nH=cnt.get("H", 0) / z, nN=cnt.get("N", 0) / z,
                   nO=cnt.get("O", 0) / z, n_cat=(sum(counts) - cnt[B] - cnt[X]) / z,
                   vol_fu=float(r["volume"]) / z, density=float(r["density"]))
        row["formula"] = f"{r['cation']}-{B}-{X}"
        for site, s in (("B", B), ("X", X)):
            for p, v in eprops(s).items():
                if p in ("EN", "Z", "mass", "IE1", "rat"):
                    row[f"{p}_{site}"] = v
        rows.append(row)
    out = pd.DataFrame(rows)
    feat = ["nC", "nH", "nN", "n_cat", "vol_fu", "density"] + \
           [f"{p}_{s}" for s in "BX" for p in ("EN", "Z", "mass", "IE1", "rat")]
    if out["nO"].std() > 0:
        feat.insert(3, "nO")
    nmiss = _fill(out, feat)
    return out, feat, "gap_hse", nmiss


# ---------------------------------------------------------------- matbench
def expt_gap():
    with gzip.open(RAW / "matbench_expt_gap" / "matbench_expt_gap.json.gz", "rt") as fh:
        js = json.load(fh)
    cols = js["columns"]
    df = pd.DataFrame(js["data"], columns=cols)
    cache, rows = {}, []
    props = ("EN", "Z", "row", "group", "mass", "IE1", "mend", "rat", "Tm")
    for comp in df["composition"]:
        c = Composition(comp).fractional_composition
        els = [str(e) for e in c.elements]
        w = np.array([c[e] for e in els], float)
        row = {"n_el": float(len(els))}
        for e in els:
            if e not in cache:
                cache[e] = eprops(e)
        for p in props:
            v = np.array([cache[e][p] for e in els], float)
            ok = np.isfinite(v)
            if not ok.any():
                for s in ("mean", "min", "max", "rng", "mad"):
                    row[f"{s}_{p}"] = np.nan
                continue
            vv, ww = v[ok], w[ok] / w[ok].sum()
            mu = float(ww @ vv)
            row.update({f"mean_{p}": mu, f"min_{p}": vv.min(), f"max_{p}": vv.max(),
                        f"rng_{p}": vv.max() - vv.min(), f"mad_{p}": float(ww @ np.abs(vv - mu))})
        rows.append(row)
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out = out.rename(columns={"gap expt": "gap"})
    feat = ["n_el"] + [f"{s}_{p}" for p in props for s in ("mean", "min", "max", "rng", "mad")]
    nmiss = _fill(out, feat)
    return out, feat, "gap", nmiss


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, fn in (("bartel", bartel), ("hoip", hoip), ("expt_gap", expt_gap)):
        df, feat, target, nmiss = fn()
        df.to_csv(OUT / f"{name}.csv", index=False)
        meta[name] = dict(features=feat, target=target, n=len(df), n_filled=nmiss)
        print(f"{name}: {len(df)} rows, {len(feat)} descriptors, target={target}, "
              f"filled {nmiss} missing values", flush=True)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
