"""Maize figure for the paper: real FLIR E8 pairs (infested, healthy) with relative temperature and the background-only
inputs used in the shortcut check.
    python -I make_maize_figure.py <IFR.zip> <dir holding faw_decode.py (from notebook 10)> <out png>
"""
import sys
import zipfile
import importlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

zp, moddir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(moddir))
dec = importlib.import_module("faw_decode")
z = zipfile.ZipFile(zp)
names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg") and "__MACOSX" not in n)
pick = {"infested, 8 Nov": next(n for n in names if "/FAW" in n and n.endswith("FLIR3504.jpg")),
        "healthy, 9 Nov": next(n for n in names if "/Healthy" in n and n.endswith(sys.argv[4] if len(sys.argv) > 4 else "healthy120.jpg"))}
rows = []
for lab, n in pick.items():
    o = dec.decode((n, z.read(n), 256, 320, 0.95, 100, 15.0, 0.1))
    assert o["ok"], n
    rows.append((lab, o))
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(2, 4, figsize=(6.69, 2.62))
heads = ["colour photo", "temperature − median", "background only, colour", "background only, thermal"]
for r, (lab, o) in enumerate(rows):
    col, T, m = o["col"], o["temp"].astype(np.float32), o["mask"].astype(bool)
    rel = T - np.median(T)
    ax[r, 0].imshow(col)
    im = ax[r, 1].imshow(rel, cmap="inferno", vmin=-4, vmax=4)
    bg = col.copy(); bg[m] = 0
    ax[r, 2].imshow(bg)
    relb = np.where(m, np.nan, rel)
    ax[r, 3].imshow(relb, cmap="inferno", vmin=-4, vmax=4)
    ax[r, 0].text(0.03, 0.06, lab, transform=ax[r, 0].transAxes, color="white", fontsize=7,
                  bbox=dict(facecolor="black", alpha=0.55, pad=1.2, lw=0))
    for a in ax[r]:
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    if r == 0:
        for j, h in enumerate(heads):
            ax[0, j].set_title(h, fontsize=7.5)
fig.subplots_adjust(left=0.005, right=0.93, top=0.91, bottom=0.01, wspace=0.04, hspace=0.05)
cax = fig.add_axes([0.945, 0.12, 0.012, 0.72])
cb = fig.colorbar(im, cax=cax)
cb.ax.tick_params(labelsize=6.5)
cb.set_label("°C", fontsize=7)
fig.savefig(out, dpi=260, bbox_inches="tight", pad_inches=0.02)
print("saved", out)
