"""Pipeline figure drawn from the real intermediate images in ../figures/arch (made by gen_assets.py).
Arrows connect Step 1 to both networks: the colour photo (blue) and the thermal input (orange) feed Step 2a and
Step 2b, and the ground truth (grey, dashed) is used to train and score every model. Each encoder, the gate and each
decoder carries a short label of what it does, and a key at the bottom explains the three terms.
    python make_pipeline.py      -> ../figures/fig3_pipeline.png
"""
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Rectangle, Circle
import matplotlib.patheffects as pe

HERE = Path(__file__).resolve().parents[1]
A = HERE / "figures" / "arch"
BLUE, ORANGE, GREEN, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
X0, X1, Y0, YT = -0.75, 17.4, 0.0, 14.75
fig = plt.figure(figsize=(6.9 * (X1 - X0) / 18.15, 6.9 * (YT - Y0) / 18.15))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(X0, X1)
ax.set_ylim(Y0, YT)
ax.axis("off")


def img(name, x, y, w, border=True):
    """Place image centred at (x, y) with width w (aspect kept); return its height."""
    a = np.asarray(Image.open(A / f"{name}.png").convert("RGB"))
    h = w * a.shape[0] / a.shape[1]
    ax.imshow(a, extent=(x - w / 2, x + w / 2, y - h / 2, y + h / 2), zorder=3)
    if border:
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, lw=0.4, ec=INK2, zorder=4))
    return h


def arrow(x0, y0, x1, y1, col=INK2, rad=0.0, lw=1.1, ls="-", halo=False):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=lw, color=col,
                        connectionstyle=f"arc3,rad={rad}", zorder=5, shrinkA=0, shrinkB=0, linestyle=ls)
    if halo:
        a.set_path_effects([pe.Stroke(linewidth=4, foreground="white"), pe.Normal()])
    ax.add_patch(a)


def line(xs, ys, col, lw=1.1, ls="-", z=2, halo=False):
    k = dict(path_effects=[pe.Stroke(linewidth=4, foreground="white"), pe.Normal()]) if halo else {}
    ax.plot(xs, ys, color=col, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", **k)


def band(y0, y1, face, title):
    ax.add_patch(FancyBboxPatch((0.12, y0), 17.16, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=face, ec="#bbbbbb", lw=0.6, zorder=0))
    ax.text(0.35, y1 - 0.2, title, fontsize=8.2, fontweight="bold", va="top", color=INK, zorder=6)


def label(x, y, s, size=6.8, col=INK, **k):
    ax.text(x, y, s, fontsize=size, color=col, ha=k.pop("ha", "center"), zorder=6, **k)


# ---------------------------------------------------------------- Step 1: data preparation
band(11.45, 14.65, "#fff7f2", "Step 1.  Data preparation, shared by all models")
W1, Y1 = 2.2, 12.85
xs = [1.45, 4.3, 7.15, 10.0, 12.85, 15.85]
for x, name, top, sub in [(xs[0], "rgb", "colour photo", None),
                          (xs[1], "thermal_colour", "thermal photo, stored", "colour-coded"),
                          (xs[2], "thermal_degC", "temperature (\u00b0C)", "Equation 1"),
                          (xs[3], "aligned_overlay", "aligned to colour", "warped onto colour grid"),
                          (xs[5], "truth", "ground truth", "green rice, red weed")]:
    h = img(name, x, Y1, W1)
    label(x, Y1 + h / 2 + 0.12, top, va="bottom")
    if sub:
        label(x, Y1 - h / 2 - 0.12, sub, size=6.1, col=INK2, va="top")
h = img("thermal_abs", xs[4] + 0.15, Y1 + 0.15, W1 * 0.92)
img("thermal_diff", xs[4] - 0.05, Y1 - 0.05, W1 * 0.92)
label(xs[4], Y1 + h / 2 + 0.27, "thermal input", va="bottom")
for a, b in ((1, 2), (2, 3), (3, 4)):
    arrow(xs[a] + W1 / 2 + 0.05, Y1, xs[b] - W1 / 2 - 0.08, Y1, ORANGE)
bot1 = Y1 - W1 * 385 / 594 / 2                                   # bottom edge of the Step 1 photos

# ---------------------------------------------------------------- Step 2a: traditional U-Net with early fusion
band(6.55, 10.65, "#f6f6f6", "Step 2a.  Traditional: U-Net with early fusion")
Y2 = 8.5
for k, name in enumerate(["chan_r", "chan_g", "chan_b", "thermal_abs", "thermal_diff"]):
    img(name, 1.05 + 0.17 * k, Y2 + 0.32 - 0.17 * k, 1.7)
label(1.55, 6.7, "5 channels: R, G, B\nand 2 temperature", size=6.2, va="bottom")
arrow(2.62, Y2, 3.12, Y2)
enc = [(3.45, 1.6), (4.05, 1.25), (4.65, 0.95), (5.25, 0.68), (5.85, 0.45)]
dec = [(6.45, 0.68), (7.05, 0.95), (7.65, 1.25), (8.25, 1.6)]
for x, hh in enc:
    ax.add_patch(Rectangle((x - 0.17, Y2 - hh / 2), 0.34, hh, fc="#d6e6fa", ec=BLUE, lw=0.6, zorder=3))
for x, hh in dec:
    ax.add_patch(Rectangle((x - 0.17, Y2 - hh / 2), 0.34, hh, fc="#ececec", ec=INK2, lw=0.6, zorder=3))
for (xa, ha), (xb, hb) in zip(enc[:4], dec[::-1]):
    arrow(xa, Y2 + ha / 2 + 0.05, xb, Y2 + hb / 2 + 0.05, INK2, rad=-0.25, lw=0.6)
label(5.85, 7.38, "skip links copy fine detail across", size=6.0, col=INK2)
label(4.65, 6.7, "ResNet-34 encoder:\nimage \u2192 feature maps", size=6.0, va="bottom")
label(7.35, 6.7, "U-Net decoder:\nfeature maps \u2192 labels", size=6.0, va="bottom")
arrow(8.5, Y2, 9.15, Y2)
h = img("pred_T2", 10.45, Y2, 2.35)
label(10.45, Y2 + h / 2 + 0.12, "U-Net output, photo 11", va="bottom")
label(10.45, Y2 - h / 2 - 0.12, "weed painted on rice leaves", size=6.1, col=INK2, va="top")
ax.add_patch(FancyBboxPatch((12.25, 7.75), 4.05, 1.5, boxstyle="round,pad=0,rounding_size=0.15", fc="white",
                            ec="#aaaaaa", lw=0.6, zorder=3))
label(14.27, 8.5, "Temperature joins colour\nat the input, so any camera\noffset reaches every layer.", size=6.4,
      va="center")

# ---------------------------------------------------------------- Step 2b: SCOUT-Fusion
band(0.1, 6.35, "#f2f7fd", "Step 2b.  Proposed: SCOUT-Fusion, one encoder per camera joined by gates")
Yc, Yt = 4.2, 2.1
img("rgb", 1.05, Yc, 1.6)
label(1.05, Yc - 0.65, "colour photo", size=6.1, col=INK2, va="top")
img("thermal_diff", 1.05, Yt, 1.6)
label(1.05, Yt - 0.65, "thermal input", size=6.1, col=INK2, va="top")
ax.add_patch(Polygon([[2.15, Yc + 0.7], [3.65, Yc + 0.35], [3.65, Yc - 0.35], [2.15, Yc - 0.7]], fc="#d6e6fa",
                     ec=BLUE, lw=0.7, zorder=3))
label(2.88, Yc - 0.02, "DINOv3\nConvNeXt-T", size=6.0, va="center")
label(2.9, Yc + 0.76, "colour encoder", size=6.1, col=BLUE, va="bottom")
ax.add_patch(Polygon([[2.15, Yt + 0.45], [3.35, Yt + 0.22], [3.35, Yt - 0.22], [2.15, Yt - 0.45]], fc="#fde3d6",
                     ec=ORANGE, lw=0.7, zorder=3))
label(2.72, Yt - 0.02, "small CNN", size=6.3, va="center")
label(2.75, Yt + 0.5, "thermal encoder", size=6.1, col=ORANGE, va="bottom")
arrow(1.88, Yc, 2.13, Yc, BLUE)
arrow(1.88, Yt, 2.13, Yt, ORANGE)
for k in range(3):
    img(f"feat_rgb_{k}", 4.6 + 0.15 * k, Yc + 0.12 - 0.15 * k, 1.3)
    img(f"feat_th_{k}", 4.6 + 0.15 * k, Yt + 0.12 - 0.15 * k, 1.3)
arrow(3.67, Yc, 3.92, Yc, BLUE)
arrow(3.37, Yt, 3.92, Yt, ORANGE)
label(4.75, Yc - 0.75, "colour feature maps", size=6.1, col=INK2, va="top")
label(4.75, Yt - 0.75, "thermal feature maps", size=6.1, col=INK2, va="top")
gx, gy = 8.05, 3.15
h = img("gate_thermal_s0", gx, gy, 2.35)
label(gx, gy + h / 2 + 0.12, "gate: thermal weight at each point", va="bottom")
label(gx, gy - h / 2 - 0.12, "bright = more weight on thermal", size=6.1, col=INK2, va="top")
arrow(5.55, Yc, gx - 1.2, gy + 0.3, BLUE, rad=-0.25)
arrow(5.55, Yt, gx - 1.2, gy - 0.3, ORANGE, rad=0.25)
ax.add_patch(Circle((9.75, gy), 0.22, fc="#d9f5ee", ec=GREEN, lw=0.8, zorder=4))
label(9.75, gy - 0.02, "\u00d7", size=9, va="center")
label(9.75, gy + 0.28, "weighted\nsum", size=5.8, col=INK2, va="bottom")
arrow(gx + 1.2, gy, 9.52, gy)
ax.add_patch(Polygon([[10.2, gy + 0.3], [11.45, gy + 0.7], [11.45, gy - 0.7], [10.2, gy - 0.3]], fc="#d9f5ee",
                     ec=GREEN, lw=0.7, zorder=3))
label(10.82, gy - 0.02, "decoder", size=6.1, va="center")
arrow(9.98, gy, 10.18, gy)
line([1.05, 1.05, 10.82], [Yc + 0.53, 5.35, 5.35], BLUE, lw=1.0)
arrow(10.82, 5.35, 10.82, gy + 0.72, BLUE)
label(5.9, 5.41, "edge path: two small convolutions read the colour photo at half size and keep thin leaf outlines",
      size=6.0, col=INK2, va="bottom")
arrow(11.47, gy, 11.9, gy)
h = img("pred_P1", 12.95, gy, 2.0)
label(12.8, gy + h / 2 + 0.12, "SCOUT-Fusion, photo 11", va="bottom")
label(12.95, gy - h / 2 - 0.12, "without the thermal branch:\nSCOUT-Colour", size=6.1, col=INK2, va="top")
hg = img("truth", 15.8, gy, 2.0)
label(15.5, gy + hg / 2 + 0.12, "ground truth", va="bottom")
label(8.7, 0.22, "Encoder: shrinks a photo step by step into feature maps, small images that record which patterns "
      "(edges, textures, leaf shapes) sit where.\nGate: weighs the two cameras at each point.   Decoder: enlarges the "
      "weighted maps back to full size and labels every pixel as water, rice or weed.", size=5.9, col=INK, va="bottom")

# ---------------------------------------------------------------- connections between the steps
yb, yo = 11.0, 11.2                                              # blue and orange lanes between Step 1 and Step 2a
xb, xo = -0.2, -0.5                                              # blue (inner) and orange (outer) buses on the left
line([xs[0], xs[0]], [bot1, yb], BLUE)                           # colour photo down
line([xs[0], xb, xb], [yb, yb, Yc], BLUE)
arrow(xb, Y2 + 0.45, 0.18, Y2 + 0.45, BLUE)                      # into the Step 2a stack
arrow(xb, Yc, 0.22, Yc, BLUE)                                    # into the Step 2b colour photo
th_bot = Y1 - 0.05 - W1 * 0.92 * 385 / 594 / 2
line([xs[4], xs[4]], [th_bot, yo], ORANGE)                       # thermal input down
line([xs[4], xo], [yo, yo], ORANGE, z=3, halo=True)              # passes over the blue line
line([xo, xo], [yo, Yt], ORANGE)
arrow(xo, Y2 - 0.25, 0.35, Y2 - 0.25, ORANGE, halo=True)         # into the Step 2a stack, over the blue bus
arrow(xo, Yt, 0.22, Yt, ORANGE)                                  # into the Step 2b thermal input
label(7.2, 10.73, "colour photo (blue) and thermal input (orange) feed both networks", size=6.0, col=INK2,
      va="bottom")
gt_r = xs[5] + W1 / 2
line([gt_r, 17.1, 17.1, 16.62], [Y1, Y1, gy + hg / 2 + 0.45, gy + hg / 2 + 0.45], INK2, lw=0.9, ls=(0, (3, 2)))
arrow(16.62, gy + hg / 2 + 0.45, 16.62, gy + hg / 2 + 0.02, INK2, lw=0.9)
ax.text(16.92, 8.6, "ground truth: trains and scores every model", rotation=90, fontsize=5.9, color=INK2,
        ha="center", va="center", zorder=6)
fig.savefig(HERE / "figures" / "fig3_pipeline.png", dpi=300)
print("done")
