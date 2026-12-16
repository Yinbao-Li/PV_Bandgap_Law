"""Element-specific persistent homology of crystal structures (phase 4).

For each structure, atoms within a ball of radius R_BALL around the cell centre
(periodic images included) are split into element-specific point clouds:

    BX   metal + halide framework      X    halide sublattice
    B    metal sublattice              org  organic heavy atoms (C, N, O)
    all  every non-hydrogen atom

and the alpha-complex persistence (H0, H1, H2; filtration value = alpha radius
in angstrom, capped at R_MAX) is computed for each cloud with GUDHI.  The ball
radius is fixed, so bar counts are densities and comparable between structures.

Outputs
  summaries(): interpretable scalars per (cloud, dim), e.g. BX_H1_dmax = death
      radius of the most persistent framework loop; used by GBM and symbolic
      regression.
  tokens(): the diagram points themselves, one token per bar
      [birth, death, persistence, onehot(dim), onehot(cloud)], top T_PER bars
      per (cloud, dim) by persistence; used by the diagram Transformer.
"""
from __future__ import annotations

import warnings

import numpy as np

R_BALL = 12.0
R_MAX = 5.0
MIN_PERS = 0.05
T_PER = 24
METALS = {"Ge", "Sn", "Pb"}
HALIDES = {"F", "Cl", "Br", "I"}
ORGANIC = {"C", "N", "O"}
if __import__("os").environ.get("TOPO_CHEM") == "oxide":   # oxide perovskites: B = d0 / Sn(IV), X = O
    METALS = {"Ti", "Zr", "Hf", "Nb", "Ta", "Sn"}
    HALIDES = {"O"}
    ORGANIC = {"C", "N"}
CLOUDS = ("BX", "X", "B", "org", "all")
DIMS = (0, 1, 2)
STATS0 = ("n", "sum", "dmax", "dmean")
STATS = ("n", "sum", "pmax", "bmax", "dmax", "bmean", "dmean")


def _member(el, cloud):
    if el == "H":
        return False
    return {"BX": el in METALS | HALIDES, "X": el in HALIDES, "B": el in METALS,
            "org": el in ORGANIC, "all": True}[cloud]


def diagrams(cif_path):
    """{(cloud, dim): array (n, 2) of finite (birth, death) radii, persistence > MIN_PERS}."""
    import gudhi
    from pymatgen.core import Structure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = Structure.from_file(cif_path)
    c = s.lattice.get_cartesian_coords([0.5, 0.5, 0.5])
    nb = s.get_sites_in_sphere(c, R_BALL)
    els = np.array([n.specie.symbol for n in nb])
    xyz = np.array([n.coords for n in nb])
    out = {}
    for cl in CLOUDS:
        pts = xyz[[_member(e, cl) for e in els]]
        for d in DIMS:
            out[(cl, d)] = np.zeros((0, 2))
        if len(pts) < 4:
            continue
        st = gudhi.AlphaComplex(points=pts).create_simplex_tree(max_alpha_square=R_MAX ** 2)
        st.compute_persistence()
        for d in DIMS:
            iv = np.sqrt(np.asarray(st.persistence_intervals_in_dimension(d), float).reshape(-1, 2))
            iv = iv[np.isfinite(iv[:, 1])]
            out[(cl, d)] = iv[(iv[:, 1] - iv[:, 0]) > MIN_PERS]
    return out


def summary_names():
    return [f"{cl}_H{d}_{s}" for cl in CLOUDS for d in DIMS for s in (STATS0 if d == 0 else STATS)]


def summaries(dg):
    v = []
    for cl in CLOUDS:
        for d in DIMS:
            iv = dg[(cl, d)]
            p = iv[:, 1] - iv[:, 0] if len(iv) else np.zeros(0)
            if d == 0:
                v += [len(iv), p.sum(), iv[:, 1].max() if len(iv) else 0.0, iv[:, 1].mean() if len(iv) else 0.0]
            elif len(iv):
                j = int(np.argmax(p))
                v += [len(iv), p.sum(), p[j], iv[j, 0], iv[j, 1], iv[:, 0].mean(), iv[:, 1].mean()]
            else:
                v += [0.0] * len(STATS)
    return np.array(v, float)


TOKEN_DIM = 3 + len(DIMS) + len(CLOUDS)


def cap_tokens(tok, mask, cap):
    """Keep the `cap` most persistent bars of each (cloud, dim) group (tokens are
    stored in decreasing persistence within a group) and repack to the new max
    length.  cap=8 gives <= 120 tokens; attention cost is ~10x lower than at 24."""
    grp = tok[..., 3:3 + len(DIMS)].argmax(-1) * 100 + tok[..., 3 + len(DIMS):].argmax(-1)
    keep = np.zeros_like(mask)
    for k in range(len(tok)):
        for gv in np.unique(grp[k][mask[k]]):
            keep[k, np.flatnonzero(mask[k] & (grp[k] == gv))[:cap]] = True
    T = int(keep.sum(1).max())
    order = np.argsort(~keep, axis=1, kind="stable")[:, :T]
    return np.take_along_axis(tok, order[..., None], 1), np.take_along_axis(keep, order, 1)


def tokens(dg):
    """(T, TOKEN_DIM) float32 tokens, T <= len(CLOUDS) * len(DIMS) * T_PER."""
    rows = []
    for ci, cl in enumerate(CLOUDS):
        for d in DIMS:
            iv = dg[(cl, d)]
            if not len(iv):
                continue
            p = iv[:, 1] - iv[:, 0]
            for j in np.argsort(-p)[:T_PER]:
                t = np.zeros(TOKEN_DIM, np.float32)
                t[:3] = iv[j, 0], iv[j, 1], p[j]
                t[3 + d] = 1
                t[3 + len(DIMS) + ci] = 1
                rows.append(t)
    return np.array(rows, np.float32).reshape(-1, TOKEN_DIM)
