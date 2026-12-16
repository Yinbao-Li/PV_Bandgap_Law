"""Bond-aware octahedral geometry (aligned definitions for cross-dataset work).

A B-X bond exists if d <= BOND_TOL x the shortest B-X distance of that B (and <= 4 A).
A halide is *bridging* if it is bonded to two different B sites (periodic images count).
Only true bridges enter the bridge-angle statistics, so terminal halides no longer
produce spurious ~90 degree "bridge" angles.

Descriptors (BONDED_NAMES):
  bBX_mean, bBX_offc        bonded B-X lengths, off-centring (3 longest / 3 shortest of 6 nearest)
  CN_B                      bonded X per B
  f_bridge                  fraction of halides that bridge two B
  links_B                   bridges per B (6 = 3D corner-sharing, 4 = 2D, 2 = 1D chains, 0 = isolated)
  bBXB_mean, bBXB_min       bridge angles over true bridges (180 if none)
  bBB_mean                  B-B distance across bridges (nan -> nearest B-B if none)
"""
from __future__ import annotations

import warnings

import numpy as np

from .ph_features import HALIDES, METALS

BOND_TOL = 1.25
BOND_MAX = 4.0
BONDED_NAMES = ["bBX_mean", "bBX_offc", "CN_B", "f_bridge", "links_B", "bBXB_mean", "bBXB_min", "bBB_mean"]


def _angle(a, c, b):
    u, v = a - c, b - c
    return np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))


def bonded_geo(s, tol=None):
    """s: pymatgen Structure or CIF path. Returns np.array in BONDED_NAMES order."""
    BOND_TOL = tol or globals()["BOND_TOL"]
    if isinstance(s, str):
        from pymatgen.core import Structure
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = Structure.from_file(s)
    syms = [x.specie.symbol for x in s]
    Bi = [i for i, e in enumerate(syms) if e in METALS]
    bonds_of_x = {}            # x index -> list of (B index, image-coords of B as seen from X)
    bl, offc, cn = [], [], []
    for i in Bi:
        nb = [n for n in s.get_neighbors(s[i], BOND_MAX + 0.5) if n.specie.symbol in HALIDES]
        if not nb:
            continue
        nb.sort(key=lambda n: n.nn_distance)
        d = np.array([n.nn_distance for n in nb])
        bonded = [n for n in nb if n.nn_distance <= min(BOND_TOL * d[0], BOND_MAX)]
        cn.append(len(bonded))
        bl += [n.nn_distance for n in bonded]
        six = d[:6]
        if len(six) == 6:
            offc.append(six[3:].mean() / six[:3].mean())
        for n in bonded:
            # B position as seen from this X image: X_image + (B - X_image)
            bonds_of_x.setdefault(n.index, []).append(s[i].coords - (n.coords - s[n.index].coords))
    nX = sum(e in HALIDES for e in syms)
    angles, bbd = [], []
    nbridge = 0
    for xi, bpos in bonds_of_x.items():
        # unique B positions (an X can bond the same B site through different images)
        uniq = []
        for p in bpos:
            if all(np.linalg.norm(p - q) > 0.3 for q in uniq):
                uniq.append(p)
        if len(uniq) >= 2:
            nbridge += 1
            xc = s[xi].coords
            for a in range(len(uniq)):
                for b in range(a + 1, len(uniq)):
                    angles.append(_angle(uniq[a], xc, uniq[b]))
                    bbd.append(np.linalg.norm(uniq[a] - uniq[b]))
    nB = max(len(Bi), 1)
    if bbd:
        bb = float(np.mean(bbd))
    else:
        dd = [n.nn_distance for i in Bi for n in s.get_neighbors(s[i], 10.0) if n.specie.symbol in METALS]
        bb = float(min(dd)) if dd else 10.0
    return np.array([np.mean(bl) if bl else np.nan, np.mean(offc) if offc else 1.0,
                     np.mean(cn) if cn else 0.0, nbridge / max(nX, 1), 2 * len(angles) / nB,
                     np.mean(angles) if angles else 180.0, np.min(angles) if angles else 180.0, bb], float)
