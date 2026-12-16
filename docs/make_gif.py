"""README animation: how tilting, stretching and cutting B-X-B bridges lower W and open the gap.

    python docs/make_gif.py   -> figures/bandwidth_law.gif   (needs docs/data.json)

Left: schematic layer of corner-sharing BX6 octahedra (alternating tilt, a = 2 d cos(phi)).
Right: formula-centred data of all five halide datasets with the frozen law dEg = -1.03 dW;
the blue dot is the schematic structure, measured from the untilted cubic reference (W = 1).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation, font_manager  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for f in list((ROOT / "figures" / "fonts").glob("*.ttf")) + [Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")]:
    if f.exists():
        font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919"})
BLUE, LBLUE, ORANGE, INK, GREY, LGREY = "#257de0", "#b6d5f8", "#f47230", "#191919", "#666666", "#b5b5b5"

data = json.loads((ROOT / "docs" / "data.json").read_text(encoding="utf8"))
P = np.array([[p[6], p[7]] for p in data["points"]])
COEF = data["coef_P2"]


def W(z, theta, d):
    return z / 6 * np.cos(np.radians(theta)) ** 2 * (d / 3.0) ** -2


# ---- storyboard: (phi_deg, d, z_inplane_cut) keyframes, eased
def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * t)


keys = [  # phi, d, gapfrac(0 = all bridges, 1 = rows cut, 2 = rows+cols cut), hold frames, move frames
    (0, 3.0, 0, 18, 0),
    (20, 3.0, 0, 14, 34),
    (20, 3.3, 0, 14, 24),
    (20, 3.3, 1, 14, 24),
    (20, 3.3, 2, 22, 24),
    (0, 3.0, 0, 10, 30),
]
frames = []
for (a, b) in zip([keys[0]] + keys[:-1], keys):
    for i in range(b[4]):
        t = ease((i + 1) / b[4])
        frames.append(tuple(a[k] + (b[k] - a[k]) * t for k in range(3)))
    frames += [b[:3]] * b[3]

fig = plt.figure(figsize=(9.6, 4.8), dpi=90)
axL = fig.add_axes([0.0, 0.1, 0.44, 0.76])
axR = fig.add_axes([0.55, 0.13, 0.42, 0.62])
fig.text(0.02, 0.92, "Flatter, longer, fewer bridges  →  narrower bands  →  wider gap", fontsize=14,
         fontweight="bold", color=INK)

axR.scatter(P[:, 0], P[:, 1], s=5, color=LGREY, alpha=0.45, lw=0, zorder=1)
xx = np.array([-1.0, 0.8])
axR.plot(xx, COEF * xx, color=BLUE, lw=2, zorder=2)
axR.text(0.78, 1.3, "frozen law\n$\\Delta E_g = -1.03\\,\\Delta W$", color=BLUE, fontsize=9.5,
         ha="right", va="top")
axR.text(-0.98, -1.25, f"grey: {len(P):,} structures, 5 datasets\n(formula-centred)", color=GREY, fontsize=8.5, va="bottom")
axR.set_xlim(-1.0, 0.8)
axR.set_ylim(-1.35, 1.35)
axR.axhline(0, color="#e7e7e7", lw=0.8, zorder=0)
axR.axvline(0, color="#e7e7e7", lw=0.8, zorder=0)
axR.set_xlabel("$\\Delta W$  (bandwidth term)")
axR.set_ylabel("$\\Delta E_g$  (eV)")
dot, = axR.plot([], [], "o", ms=11, color=BLUE, mec="white", mew=2, zorder=5)
trail, = axR.plot([], [], "-", color=BLUE, lw=1, alpha=0.35, zorder=4)
read = axR.text(0.0, 1.04, "", transform=axR.transAxes, fontsize=10.5, va="bottom", ha="left", color=INK,
                family="monospace")

axL.set_aspect("equal")
axL.axis("off")
axL.set_xlim(-7.4, 7.4)
axL.set_ylim(-7.4, 7.4)
cap = fig.text(0.22, 0.06, "", ha="center", va="center", fontsize=11, color=INK)
N = 3  # (2N+1)^2 octahedra minus corners -> keep a 3x3 patch
art = []
hist = []


def draw(k):
    phi, d, cut = frames[k]
    for a in art:
        a.remove()
    art.clear()
    s = d * 0.62                      # drawing scale (Å -> plot units)
    a = 2 * s * np.cos(np.radians(phi))
    gr, gc = min(cut, 1.0) * 1.1, max(cut - 1, 0) * 1.1   # extra gaps between rows / columns
    for i in range(-1, 2):
        for j in range(-1, 2):
            sg = 1 if (i + j) % 2 == 0 else -1
            cx, cy = j * (a + gc), i * (a + gr)
            ang = np.radians(np.array([0, 90, 180, 270]) + sg * phi)
            vx, vy = cx + s * np.cos(ang), cy + s * np.sin(ang)
            poly = Polygon(np.c_[vx, vy], closed=True, fc=LBLUE, ec=BLUE, lw=1.6, alpha=0.9, zorder=2)
            axL.add_patch(poly)
            art.append(poly)
            art.append(axL.scatter([cx], [cy], s=70, color=INK, zorder=4))
            art.append(axL.scatter(vx, vy, s=34, color=ORANGE, ec="white", lw=0.6, zorder=5))
    th = 180 - 2 * phi
    z = 6 - 2 * cut
    w = W(z, th, d)
    dw = w - 1.0
    hist.append((dw, COEF * dw))
    if k == 0:
        hist[:] = hist[-1:]
    dot.set_data([dw], [COEF * dw])
    h = np.array(hist[-40:])
    trail.set_data(h[:, 0], h[:, 1])
    read.set_text(f"θ={th:5.1f}°  d={d:4.2f} Å  z={z:3.1f}\nW={w:4.2f}   ΔEg={abs(COEF * dw) if abs(dw) < 1e-9 else COEF * dw:+.2f} eV")
    stage = ("untilted cubic layer (θ = 180°)" if phi < 0.5 and d < 3.01 and cut < 0.01 else
             "tilt: B–X–B angle bends" if cut < 0.01 and d < 3.01 else
             "stretch: longer B–X bonds" if cut < 0.01 else
             "cut bridges: 3D → layers → chains" if phi > 19.9 else "back to the cubic layer")
    cap.set_text(stage)
    return [dot, trail, read, cap, *art]


draw(0)
fig.text(0.98, 0.015, "Schematic layer: B black, X orange.  Data: HOIP, JARVIS, MP, Alexandria, new polymorphs.",
         fontsize=8, color=GREY, ha="right")
ani = animation.FuncAnimation(fig, draw, frames=len(frames), interval=50, blit=False)
out = ROOT / "figures" / "bandwidth_law.gif"
ani.save(out, writer=animation.PillowWriter(fps=20))
print(out, len(frames), "frames", out.stat().st_size // 1024, "KB")
