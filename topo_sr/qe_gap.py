"""PBE band gap of a crystal with Quantum ESPRESSO (SSSP-efficiency pseudopotentials, no SOC).

run_gap(cif, workdir, nproc=4) -> dict(gap, direct, ok, seconds, nk, ecut)
SCF on a Monkhorst-Pack mesh (k-spacing <= 0.25 1/A incl. 2*pi) with tiny Marzari-Vanderbilt
smearing and extra bands; the gap is taken from the SCF eigenvalues (ase.dft.bandgap).
"""
import json
import math
import os
import subprocess
import time
from pathlib import Path

PSEUDO = Path(os.environ.get("TOPO_PSEUDO", Path(__file__).resolve().parents[1] / "data" / "pseudo"))
SSSP = json.loads((PSEUDO / "sssp.json").read_text()) if (PSEUDO / "sssp.json").exists() else {}
KSPACING = 0.25  # 1/A, with 2*pi


def _kmesh(atoms):
    rec = atoms.cell.reciprocal() * 2 * math.pi
    # even Gamma-centred meshes contain the zone-boundary points (R, M, X) where perovskite gaps sit
    n = [max(1, math.ceil((rec[i] ** 2).sum() ** 0.5 / KSPACING)) for i in range(3)]
    return [k + (k % 2) for k in n]


def run_gap(cif, workdir, nproc=4, timeout=6 * 3600):
    from ase.dft.bandgap import bandgap
    from ase.io import read, write
    t0 = time.time()
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    atoms = read(cif)
    els = sorted(set(atoms.get_chemical_symbols()))
    pp = {e: SSSP[e]["filename"] for e in els}
    ecut = max(SSSP[e]["cutoff_wfc"] for e in els)
    ecutrho = max(SSSP[e]["cutoff_rho"] for e in els)
    kpts = _kmesh(atoms)
    nel_guess = len(atoms) * 12
    inp = dict(control=dict(calculation="scf", prefix="x", verbosity="high", outdir=str(wd / "tmp"), pseudo_dir=str(PSEUDO),
                            tprnfor=False, tstress=False, disk_io="none"),
               system=dict(ecutwfc=ecut, ecutrho=ecutrho, occupations="smearing", smearing="mv",
                           degauss=0.002, nbnd=None),
               electrons=dict(conv_thr=1e-7 * len(atoms), mixing_beta=0.4, electron_maxstep=200))
    inp["system"].pop("nbnd")
    write(wd / "pw.in", atoms, format="espresso-in", input_data=inp, pseudopotentials=pp, kpts=kpts)
    # extra empty bands: 20% + 8
    txt = (wd / "pw.in").read_text()
    out = dict(ok=False, gap=None, direct=None, nk=kpts, ecut=ecut)
    try:
        # first pass: get number of electrons from a dry header is awkward; set nbnd via a short helper run
        nval = sum(_zval(PSEUDO / pp[s]) for s in atoms.get_chemical_symbols())
        nbnd = int(math.ceil(nval / 2 * 1.2)) + 8
        txt = txt.replace("&SYSTEM\n", f"&SYSTEM\n   nbnd             = {nbnd}\n", 1)
        (wd / "pw.in").write_text(txt)
        env = dict(os.environ, OMP_NUM_THREADS="1")
        cmd = ["mpirun", "--allow-run-as-root", "--bind-to", "none", "-np", str(nproc), "pw.x", "-nk",
               str(min(nproc, 2)), "-in", "pw.in"]
        with open(wd / "pw.out", "w") as fo:
            subprocess.run(cmd, cwd=wd, stdout=fo, stderr=subprocess.STDOUT, timeout=timeout, env=env, check=False)
        o = (wd / "pw.out").read_text(errors="ignore")
        if "convergence has been achieved" not in o:
            out["err"] = "scf not converged"
        else:
            calc = read(wd / "pw.out", format="espresso-out").calc
            g, p1, p2 = bandgap(calc, output=None)
            out.update(ok=True, gap=float(g), direct=bool(p1 is not None and p2 is not None and p1[1] == p2[1]))
    except Exception as e:  # noqa: BLE001
        out["err"] = str(e)[:200]
    finally:
        out["seconds"] = round(time.time() - t0, 1)
        for f in (wd / "tmp").glob("**/*") if (wd / "tmp").exists() else []:
            if f.is_file():
                f.unlink()
    return out


def _zval(upf):
    import re
    head = upf.read_text(errors="ignore")[:20000]
    m = re.search(r'z_valence\s*=\s*"?\s*([0-9.Ee+-]+)', head) or re.search(r"([0-9.]+)\s+Z valence", head)
    return float(m.group(1))
