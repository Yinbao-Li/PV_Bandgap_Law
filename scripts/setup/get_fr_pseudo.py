"""Download PseudoDojo v0.4 fully-relativistic PBE NC pseudopotentials (UPF) for the SOC check."""
import re
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "data" / "pseudo_fr"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://raw.githubusercontent.com/PseudoDojo/ONCVPSP-PBE-FR-PDv0.4/master/"
FILES = ["Cs/Cs-sp_r", "Rb/Rb-sp_r", "K/K-sp_r", "Ge/Ge-d_r", "Sn/Sn-d_r", "Pb/Pb-d_r", "Cl/Cl_r", "Br/Br_r", "I/I_r"]
for f in FILES:
    p = OUT / (f.split("/")[1] + ".upf")
    p.write_bytes(urllib.request.urlopen(BASE + f + ".upf", timeout=60).read())
    t = p.read_text(errors="ignore")
    so = re.search(r'has_so="\s*([^"]+)"', t)
    zv = re.search(r'z_valence="\s*([^"]+)"', t)
    print(p.name, p.stat().st_size, "has_so", so and so.group(1), "z", zv and zv.group(1))
