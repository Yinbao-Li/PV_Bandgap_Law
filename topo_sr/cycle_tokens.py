"""Representative-cycle tokens for the cycle Transformer (phase 5).

Each H1 loop / H2 cavity of an element-specific alpha complex is located by its
persistence pair: the birth simplex (edge / triangle) and the death simplex
(triangle / tetrahedron).  Their atoms are the cycle's representative atoms.
A token is one cycle CLASS: periodic copies and symmetry-equivalent cycles have
equal persistence but different representative simplices, so bars of the same
cloud and dimension whose persistence agrees within 0.02 A are merged, their
atom-level descriptors averaged and their number per volume kept ('copies').
Only cycles whose centroid lies R_EDGE away from the ball surface are used (no
boundary artefacts); the K_PER most persistent classes per (cloud, dim) are kept.

Token features (FEATS):
  birth, death, pers                  persistence pair (A)
  H1, H2                              dimension one-hot
  c_BX ... c_all                      element-specific cloud one-hot
  f_B, f_X, f_C, f_N, f_O             element fractions of the cycle atoms
  n_atoms, edge_mean, edge_ratio      size and regularity of the cycle
  flat                                smallest / largest covariance eigenvalue
  d_B, d_X, d_N, d_H, d_C             centroid distance to the nearest atom of
                                      each kind (all atoms, H included)
  bridge_ang, bridge_BX               for B-sublattice loops: B-X-B angle and
                                      longest bond of the X bridging the birth edge
  copies                              periodic copies per 1000 A^3
Pairwise distances between tokens (closest pair of member centroids, minimum
image) drive the attention bias.
"""
from __future__ import annotations

import warnings

import numpy as np

from .ph_features import CLOUDS, HALIDES, METALS, ORGANIC, R_BALL, R_MAX, _member

R_EDGE = 5.0
MIN_PERS = 0.1
K_PER = 6
DIMS = (1, 2)
FEATS = (["birth", "death", "pers", "H1", "H2"] + [f"c_{c}" for c in CLOUDS] +
         ["f_B", "f_X", "f_C", "f_N", "f_O", "n_atoms", "edge_mean", "edge_ratio", "flat",
          "d_B", "d_X", "d_N", "d_H", "d_C", "bridge_ang", "bridge_BX", "copies"])


def _kind(el):
    return "B" if el in METALS else "X" if el in HALIDES else el


def cycles(cif_path):
    """Returns tokens (n, len(FEATS)) and min-image centroid distances (n, n)."""
    import gudhi
    from pymatgen.core import Structure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = Structure.from_file(cif_path)
    lat = s.lattice
    c = lat.get_cartesian_coords([0.5, 0.5, 0.5])
    nb = s.get_sites_in_sphere(c, R_BALL)
    els = np.array([n.specie.symbol for n in nb])
    kinds = np.array([_kind(e) for e in els])
    xyz = np.array([n.coords for n in nb])
    vol = 4 / 3 * np.pi * (R_BALL - R_EDGE) ** 3
    toks, fracs = [], []
    for ci, cl in enumerate(CLOUDS):
        sel = np.flatnonzero([_member(e, cl) for e in els])
        if len(sel) < 5:
            continue
        pts = xyz[sel]
        st = gudhi.AlphaComplex(points=pts).create_simplex_tree(max_alpha_square=R_MAX ** 2)
        st.compute_persistence()
        found = {d: [] for d in DIMS}
        for b_s, d_s in st.persistence_pairs():
            dim = len(b_s) - 1
            if dim not in DIMS or not d_s:
                continue
            b, d = np.sqrt(st.filtration(b_s)), np.sqrt(st.filtration(d_s))
            if d - b < MIN_PERS:
                continue
            atoms = sel[sorted(set(b_s) | set(d_s))]
            cen = xyz[atoms].mean(0)
            if np.linalg.norm(cen - c) > R_BALL - R_EDGE:
                continue
            found[dim].append((d - b, b, d, atoms, cen, b_s))
        for dim in DIMS:
            # Symmetry-equivalent cycles share (almost) the same persistence but get
            # different representative simplices, so a token is a cycle CLASS:
            # bars of equal persistence (+-0.02 A); per-member descriptors are averaged.
            classes = []
            for item in sorted(found[dim], key=lambda t: -t[0]):
                if classes and abs(classes[-1][0][0] - item[0]) < 0.02:
                    classes[-1].append(item)
                else:
                    classes.append([item])
            for members in classes[:K_PER]:
                desc = [_member_desc(m, xyz, kinds, sel, cl, dim) for m in members]
                p, b, d = members[0][:3]
                t = [b, d, p, float(dim == 1), float(dim == 2)] + [float(i == ci) for i in range(len(CLOUDS))]
                t += list(np.mean(desc, 0)) + [1000 * len(members) / vol]
                toks.append(t)
                fracs.append(np.array([lat.get_fractional_coords(m[4]) for m in members]))
    toks = np.array(toks, np.float32).reshape(-1, len(FEATS))
    n = len(fracs)
    D = np.zeros((n, n), np.float32)
    for i in range(n):                                  # class distance = closest pair of members
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = lat.get_all_distances(fracs[i], fracs[j]).min()
    return toks, D


def _member_desc(m, xyz, kinds, sel, cl, dim):
    p, b, d, atoms, cen, b_s = m
    k = kinds[atoms]
    P = xyz[atoms]
    dd = np.linalg.norm(P[:, None] - P[None], axis=-1)[np.triu_indices(len(P), 1)]
    ev = np.linalg.eigvalsh(np.cov((P - P.mean(0)).T) + 1e-9 * np.eye(3))
    near = []
    for kk in ("B", "X", "N", "H", "C"):
        msk = kinds == kk
        near.append(np.linalg.norm(xyz[msk] - cen, axis=1).min() if msk.any() else 6.0)
    ang, bx = 0.0, 0.0
    if cl == "B" and dim == 1:
        e1, e2 = xyz[sel[b_s[0]]], xyz[sel[b_s[1]]]
        Xs = xyz[kinds == "X"]
        dX = np.linalg.norm(Xs[:, None] - np.stack([e1, e2])[None], axis=-1)
        j = int(np.argmin(dX.max(1)))
        v1, v2 = e1 - Xs[j], e2 - Xs[j]
        ang = float(np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1))))
        bx = float(dX[j].max())
    return ([float(np.mean(k == e)) for e in ("B", "X", "C", "N", "O")] +
            [len(atoms), dd.mean(), dd.max() / dd.min(), ev[0] / ev[-1]] + near + [ang / 180, bx])
