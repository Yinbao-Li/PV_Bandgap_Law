"""PBE vs PBE+SOC gap with the same fully-relativistic PseudoDojo NC pseudopotentials.

run_soc_pair(cif, workdir, nproc=4) -> dict(ok, gap_sr, gap_soc, nk, seconds, err)
Scalar-relativistic run uses the FR pseudopotentials with lspinorb off (j-averaged); the SOC run
uses noncolin + lspinorb.  Gaps are computed from the eigenvalues and the electron count (no
smearing-based occupation guessing), on an even Gamma-centred mesh (spacing 0.35 1/A incl. 2 pi).
"""
import math
import os
import re
import subprocess
import time
from pathlib import Path

PSEUDO = Path(os.environ.get("TOPO_PSEUDO_FR", Path(__file__).resolve().parents[1] / "data" / "pseudo_fr"))
FILES = {"Cs": "Cs-sp_r.upf", "Rb": "Rb-sp_r.upf", "K": "K-sp_r.upf", "Ge": "Ge-d_r.upf", "Sn": "Sn-d_r.upf",
         "Pb": "Pb-d_r.upf", "Cl": "Cl_r.upf", "Br": "Br_r.upf", "I": "I_r.upf"}
ECUT, ECUTRHO, KSP = 80, 320, 0.35


def _kmesh(atoms):
    rec = atoms.cell.reciprocal() * 2 * math.pi
    n = [max(1, math.ceil((rec[i] ** 2).sum() ** 0.5 / KSP)) for i in range(3)]
    return [k + (k % 2) for k in n]


def _zval(el):
    m = re.search(r'z_valence="\s*([0-9.Ee+-]+)', (PSEUDO / FILES[el]).read_text(errors="ignore")[:20000])
    return float(m.group(1))


def parse_gap(out_text, nocc):
    """Gap = min over k of band nocc+1 minus max over k of band nocc (1-based band index)."""
    blocks = re.split(r"\n\s+k =.*bands \(ev\):\s*\n", out_text.split("End of self-consistent calculation")[-1])[1:]
    vbm, cbm = -1e9, 1e9
    for b in blocks:
        b = b.split("occupation numbers")[0]
        b = re.split(r"\n\s*\n\s*(the Fermi|highest|k =)", b)[0]
        e = [float(x) for x in re.findall(r"-?\d+\.\d+", b)]
        if len(e) <= nocc:
            raise ValueError("too few bands")
        vbm, cbm = max(vbm, e[nocc - 1]), min(cbm, e[nocc])
    if not blocks:
        raise ValueError("no eigenvalue blocks")
    return max(0.0, cbm - vbm)


def _run(atoms, wd, soc, nproc, timeout):
    from ase.io import write
    wd.mkdir(parents=True, exist_ok=True)
    nel = int(round(sum(_zval(s) for s in atoms.get_chemical_symbols())))
    nocc = nel if soc else nel // 2
    nbnd = int(math.ceil(nocc * 1.2)) + (16 if soc else 8)
    sysd = dict(ecutwfc=ECUT, ecutrho=ECUTRHO, occupations="smearing", smearing="mv", degauss=0.002, nbnd=nbnd)
    if soc:
        sysd.update(noncolin=True, lspinorb=True)
    inp = dict(control=dict(calculation="scf", prefix="x", verbosity="high", outdir=str(wd / "tmp"),
                            pseudo_dir=str(PSEUDO), disk_io="none"),
               system=sysd, electrons=dict(conv_thr=1e-7 * len(atoms), mixing_beta=0.4, electron_maxstep=200))
    pp = {e: FILES[e] for e in set(atoms.get_chemical_symbols())}
    write(wd / "pw.in", atoms, format="espresso-in", input_data=inp, pseudopotentials=pp, kpts=_kmesh(atoms))
    cmd = ["mpirun", "--allow-run-as-root", "--bind-to", "none", "-np", str(nproc), "pw.x", "-nk",
           str(min(nproc, 2)), "-in", "pw.in"]
    with open(wd / "pw.out", "w") as fo:
        subprocess.run(cmd, cwd=wd, stdout=fo, stderr=subprocess.STDOUT, timeout=timeout,
                       env=dict(os.environ, OMP_NUM_THREADS="1"), check=False)
    for f in (wd / "tmp").glob("**/*") if (wd / "tmp").exists() else []:
        if f.is_file():
            f.unlink()
    o = (wd / "pw.out").read_text(errors="ignore")
    if "convergence has been achieved" not in o:
        raise RuntimeError("scf not converged" + (" (soc)" if soc else " (sr)"))
    return parse_gap(o, nocc)


def run_soc_pair(cif, workdir, nproc=4, timeout=8 * 3600):
    from ase.io import read
    t0 = time.time()
    atoms = read(cif)
    wd = Path(workdir)
    out = dict(ok=False, gap_sr=None, gap_soc=None, nk=_kmesh(atoms))
    try:
        out["gap_sr"] = _run(atoms, wd / "sr", False, nproc, timeout)
        out["gap_soc"] = _run(atoms, wd / "soc", True, nproc, timeout)
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out["err"] = str(e)[:200]
    out["seconds"] = round(time.time() - t0, 1)
    return out
