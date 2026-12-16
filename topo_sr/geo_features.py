"""Non-topological structure descriptors for HOIP (phase 4 controls).

geo: hand-made crystal-chemistry descriptors that a materials scientist would
  write down for an ABX3 perovskite-like structure:
    BX_mean/min/max/std   B-X bond lengths (6 nearest X of each B)
    BX_offc               off-centering: mean of 3 longest / mean of 3 shortest
    XBX_dev               mean |cis X-B-X angle - 90| (octahedral distortion)
    BXB_mean/min          B-X-B bridge angles (octahedral tilt)
    BB_min                nearest B-B distance (pseudo-cubic lattice parameter)
    NX_min/mean           nearest N-X distance of each N (hydrogen bonding)
    HX_min/mean           nearest H-X distance of each H
    CN_B                  X within 1.2 x the shortest B-X bond
rdf: generic partial radial distribution functions (B-X, X-X, B-B, N-X,
  1.5-8 A, 0.25 A Gaussian bins), the usual structure baseline.
"""
from __future__ import annotations

import warnings

import numpy as np

from .ph_features import HALIDES, METALS

GEO_NAMES = ["BX_mean", "BX_min", "BX_max", "BX_std", "BX_offc", "XBX_dev", "BXB_mean", "BXB_min",
             "BB_min", "NX_min", "NX_mean", "HX_min", "HX_mean", "CN_B"]
RDF_PAIRS = (("B", "X"), ("X", "X"), ("B", "B"), ("N", "X"))
RDF_R = np.arange(1.5, 8.0, 0.25)


def _structure(path):
    from pymatgen.core import Structure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Structure.from_file(path)


def _kind(el):
    return "B" if el in METALS else "X" if el in HALIDES else el


def _angle(a, c, b):
    u, v = a - c, b - c
    return np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))


def geo(path):
    s = _structure(path)
    kinds = [_kind(x.specie.symbol) for x in s]
    bx, offc, dev, cn, bb = [], [], [], [], []
    for i, site in enumerate(s):
        if kinds[i] != "B":
            continue
        nb = sorted(s.get_neighbors(site, 5.0), key=lambda n: n.nn_distance)
        xs = [n for n in nb if _kind(n.specie.symbol) == "X"][:6]
        d = np.array([n.nn_distance for n in xs])
        bx += list(d)
        offc.append(d[3:].mean() / d[:3].mean())
        cn.append(int((d <= 1.2 * d.min()).sum()))
        for a in range(len(xs)):
            for b in range(a + 1, len(xs)):
                ang = _angle(xs[a].coords, site.coords, xs[b].coords)
                if ang < 135:                                  # cis pairs only
                    dev.append(abs(ang - 90))
        bs = [n.nn_distance for n in s.get_neighbors(site, 10.0) if _kind(n.specie.symbol) == "B"]
        bb.append(min(bs) if bs else 10.0)
    bxb = []
    for i, site in enumerate(s):
        if kinds[i] != "X":
            continue
        nb = sorted([n for n in s.get_neighbors(site, 5.0) if _kind(n.specie.symbol) == "B"],
                    key=lambda n: n.nn_distance)[:2]
        if len(nb) == 2:
            bxb.append(_angle(nb[0].coords, site.coords, nb[1].coords))

    def near(el):
        out = []
        for i, site in enumerate(s):
            if kinds[i] == el:
                ds = [n.nn_distance for n in s.get_neighbors(site, 6.0) if _kind(n.specie.symbol) == "X"]
                out.append(min(ds) if ds else 6.0)
        return out or [6.0]

    nx, hx = near("N"), near("H")
    bx = np.array(bx)
    return np.array([bx.mean(), bx.min(), bx.max(), bx.std(), np.mean(offc), np.mean(dev) if dev else 0.0,
                     np.mean(bxb) if bxb else 180.0, np.min(bxb) if bxb else 180.0, np.min(bb),
                     np.min(nx), np.mean(nx), np.min(hx), np.mean(hx), np.mean(cn)], float)


def rdf_names():
    return [f"rdf_{a}{b}_{r:.2f}" for a, b in RDF_PAIRS for r in RDF_R]


def rdf(path, sigma=0.15):
    s = _structure(path)
    kinds = [_kind(x.specie.symbol) for x in s]
    vol = s.lattice.volume
    out = []
    for a, b in RDF_PAIRS:
        h = np.zeros(len(RDF_R))
        na = 0
        for i, site in enumerate(s):
            if kinds[i] != a:
                continue
            na += 1
            for n in s.get_neighbors(site, RDF_R[-1] + 0.5):
                if _kind(n.specie.symbol) == b:
                    h += np.exp(-0.5 * ((RDF_R - n.nn_distance) / sigma) ** 2)
        out.append(h / max(na, 1) / (4 * np.pi * RDF_R ** 2) * vol / max(1, len(s)))
    return np.concatenate(out)
