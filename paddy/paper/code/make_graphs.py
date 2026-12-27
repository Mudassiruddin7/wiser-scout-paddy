"""Graph and map figures for the paper, from the result CSVs and prediction maps of the three rounds.
    python make_graphs.py <dataset root>      (writes into ../figures)

Figure 2  fig3_data_graphs.png      round 1 data checks (temperature gaps, view overlap, weed share)
Figure 4  fig4_round2_graphs.png    traditional CNNs against SCOUT, colour-side chain, recall by leaf width
Figure 5  fig5_maps.png             real test photos with the maps of T1, A1 and P1R
Figure 6  fig6_thermal_tests.png    every thermal test against colour only, plant-level information test
Figure 7  fig7_robustness.png       every training run, scene temperature shift, thermal gate by class
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
RES = HERE.parent / "results"
A1R = RES / "scout_iran_outputs" / "analysis"          # round 1 (notebook 07)
R2 = RES / "scout_iran_thermal_outputs"                 # round 2 (notebook 08)
R3 = RES / "scout_iran_claims_outputs"                  # round 3 (notebook 09)
OUT = HERE / "figures"
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else None
W_IN = 6.69                                             # text width (17 cm)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
                     "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#191919",
                     "text.color": "#191919", "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
BLUE, ORANGE, GREEN, YELLOW, GREY, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#666666"
CM = [f"cm{i}{j}" for i in range(3) for j in range(3)]


def weed_iou(df):
    m = df[CM].sum().to_numpy().reshape(3, 3)
    return m[2, 2] / (m[2].sum() + m[:, 2].sum() - m[2, 2])


def forest(ax, rows, xlim, band=0.02, label_dx=0.003, pos=None):
    """rows: list of (label, est, lo95, hi95, lo90, hi90, colour); 90% thick, 95% thin."""
    if band:
        ax.axvspan(-band, band, color="#ececec", zorder=0)
    ax.axvline(0, color=INK2, lw=0.7, ls=(0, (3, 2)))
    pos = list(range(len(rows))) if pos is None else pos
    for i, (lab, e, l95, h95, l90, h90, col) in zip(pos, rows):
        ax.plot([l95, h95], [i, i], color=col, lw=1.0, solid_capstyle="round")
        if l90 is not None:
            ax.plot([l90, h90], [i, i], color=col, lw=3.2, solid_capstyle="round")
        ax.plot(e, i, "o", color=col, ms=4.8, mec="white", mew=0.8, zorder=3)
        ax.text(h95 + label_dx, i, f"{e:+.3f}", va="center", fontsize=7)
    ax.set_yticks(pos, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.grid(axis="x")


# ------------------------------------------------------------------ Figure 2: evidence in the data (round 1 checks)
t = pd.read_csv(A1R / "temperature_by_class.csv").dropna()
al = pd.read_csv(A1R / "alignment_check.csv")
share = pd.read_csv(HERE / "code" / "weed_share_per_photo.csv")
fig, ax = plt.subplots(1, 3, figsize=(W_IN, 2.15), gridspec_kw={"width_ratios": [1.25, 1, 1]})
cols = [("rice_minus_water", "rice \u2212\nwater"), ("weed_minus_water", "weed \u2212\nwater"),
        ("weed_minus_rice", "weed \u2212\nrice")]
rng = np.random.default_rng(3)
for k, (c, lab) in enumerate(cols):
    v = t[c].to_numpy()
    ax[0].scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=BLUE, alpha=0.55, linewidths=0)
    m = np.median(v)
    ax[0].plot([k - 0.28, k + 0.28], [m, m], color="#191919", lw=1.6)
    ax[0].text(k + 0.31, m, f"{m:+.1f}", va="center", fontsize=7.5)
ax[0].axhline(0, color=INK2, lw=0.7, ls=(0, (3, 2)))
ax[0].set_xticks(range(3), [c[1] for c in cols])
ax[0].set_xlim(-0.5, 2.75)
ax[0].set_ylabel("temperature difference (°C)")
ax[0].grid(axis="y")
ax[0].set_title("(a) Temperature gaps per photo")
tol = [0, 3, 6, 10]
for row, col, lab, ls in ((0, GREY, "no correction", (0, (3, 2))), (1, BLUE, "fixed correction", "-")):
    y = [100 * al.iloc[row, 1 + j] for j in range(4)]
    ax[1].plot(tol, y, color=col, lw=2, ls=ls, marker="o", ms=4)
    ax[1].text(10.4, y[-1] + (3.2 if row else -3.2), lab, fontsize=7.5, va="center")
ax[1].set_xticks(tol)
ax[1].set_xlim(-0.5, 15.5)
ax[1].set_ylim(40, 100)
ax[1].set_xlabel("allowed offset (pixels)")
ax[1].set_ylabel("plant pixels matched (%)")
ax[1].grid(axis="y")
ax[1].set_title("(b) View overlap")
v = 100 * share.weed_share.to_numpy()
ax[2].hist(v, bins=np.arange(0, v.max() + 1, 1), color=BLUE, edgecolor="white", linewidth=1)
ax[2].axvline(np.median(v), color="#191919", lw=1.2)
ax[2].text(np.median(v) + 0.4, ax[2].get_ylim()[1] * 0.9, f"median {np.median(v):.1f}%", fontsize=7.5)
ax[2].set_xlabel("weed pixels in the photo (%)")
ax[2].set_ylabel("photos")
ax[2].grid(axis="y")
ax[2].set_title("(c) Weed per photo")
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT / "fig3_data_graphs.png")
plt.close(fig)

# ------------------------------------------------------------------ Figure 4: round 2, traditional CNNs against SCOUT
P2 = pd.read_csv(R2 / "analysis" / "per_photo_results.csv")
D2 = pd.read_csv(R2 / "analysis" / "differences.csv").set_index("comparison")
WR = pd.read_csv(R2 / "analysis" / "secondary_weed_recall_by_width.csv").set_index("variant")
fig, ax = plt.subplots(1, 3, figsize=(W_IN, 2.3), gridspec_kw={"width_ratios": [1.05, 1.25, 1.0]})
models = [("T1", "U-Net, colour", ORANGE), ("C1", "SCOUT-Colour, ResNet-34", BLUE), ("C2", "SCOUT-Colour, no edge path", BLUE),
          ("C0", "SCOUT-Colour", BLUE), ("F0", "original SCOUT-Fusion", GREEN)]
for i, (k, lab, col) in enumerate(models):
    s = P2[P2.variant == k]
    per_seed = [weed_iou(s[s.seed == sd]) for sd in sorted(s.seed.unique())]
    ax[0].plot([min(per_seed), max(per_seed)], [i, i], color=col, lw=1.2)
    ax[0].plot(per_seed, [i] * len(per_seed), "|", color=col, ms=7, mew=1.2)
    pooled = weed_iou(s)
    ax[0].plot(pooled, i, "o", color=col, ms=5.5, mec="white", mew=0.8, zorder=3)
    ax[0].text(max(per_seed) + 0.008, i, f"{pooled:.3f}", va="center", fontsize=7,
               fontweight="bold" if k == "C0" else "normal")
ax[0].set_yticks(range(len(models)), [m[1] for m in models])
ax[0].invert_yaxis()
ax[0].set_xlim(0.08, 0.31)
ax[0].set_xlabel("weed IoU (dot pooled, ticks per seed)")
ax[0].grid(axis="x")
ax[0].set_title("(a) Weed IoU")
chain = [("SCOUT decoder,\nsame encoder", "C1 minus T1"), ("DINOv3\nencoder", "C0 minus C1"),
         ("edge path", "C0 minus C2"), ("all parts\ntogether", None)]
rows = []
for lab, key in chain:
    r = D2.loc[key] if key else None
    if key is None:                                     # T1 minus C0, sign flipped
        r0 = D2.loc["T1 minus C0"]
        e, l95, h95, l90, h90 = -r0["weed IoU difference"], -r0["95% high"], -r0["95% low"], -r0["90% high"], -r0["90% low"]
    else:
        e, l95, h95, l90, h90 = r["weed IoU difference"], r["95% low"], r["95% high"], r["90% low"], r["90% high"]
    col = BLUE if l95 > 0 else (ORANGE if h95 < 0 else GREY)
    rows.append((lab, e, l95, h95, None, None, col))
forest(ax[1], rows, (-0.07, 0.175), band=0.0)
ax[1].set_xlabel("difference (95% interval)")
ax[1].set_title("(b) Colour-side parts")
cls = ["1", "2", "3", "4", "5"]
for k, lab, col, mk, dy in (("C0", "SCOUT-Colour", BLUE, "o", 0.045), ("F5", "fusion, 4 fixes", GREEN, "^", -0.005), ("T1", "U-Net", ORANGE, "s", -0.05)):
    y = WR.loc[k].to_numpy(dtype=float)
    ax[2].plot(range(5), y, color=col, lw=1.8 if k == "C0" else 1.3, marker=mk, ms=4)
    ax[2].text(4.3, y[-1] + dy, lab, fontsize=7, va="center")
ax[2].set_xticks(range(5), cls)
ax[2].spines["bottom"].set_bounds(0, 4)
ax[2].set_xlim(-0.3, 6.6)
ax[2].set_ylim(0, 0.55)
ax[2].set_xlabel("width class (1 thinnest)")
ax[2].set_ylabel("weed recall")
ax[2].grid(axis="y")
ax[2].set_title("(c) Recall by width")
fig.tight_layout(w_pad=0.8)
fig.savefig(OUT / "fig4_round2_graphs.png")
plt.close(fig)

# ------------------------------------------------------------------ Figure 6: every thermal test against colour only
D3 = pd.read_csv(R3 / "analysis" / "differences.csv").set_index("comparison")
PL = pd.read_csv(R3 / "analysis" / "plant_information_test.csv")
fig, ax = plt.subplots(1, 2, figsize=(W_IN, 3.0), gridspec_kw={"width_ratios": [1.55, 0.8]})
rows = []
r3 = [("SCOUT-Fusion", "F0R minus C0"), ("+ local contrast", "G1 minus C0"),
      ("+ thermal-only head", "G2 minus C0"), ("+ all changes", "G3 minus C0"), ("original SCOUT-Fusion", "F0 minus C0")]
r2 = [("original SCOUT-Fusion", "F0 minus C0"), ("no camera dropout", "F1 minus C0"),
      ("label-free alignment", "F2 minus C0"), ("pretrained thermal encoder", "F3 minus C0"),
      ("thermal edge path", "F4 minus C0"), ("all four fixes", "F5 minus C0"),
      ("+ scale-bar decoding", "F6 minus C0"), ("+ label-assisted alignment", "D1 minus C0")]
for lab, key in r3:
    r = D3.loc[key]
    rows.append((lab, r["weed IoU difference"], r["95% low"], r["95% high"], r["90% low"], r["90% high"], BLUE))
for lab, key in r2:
    r = D2.loc[key]
    rows.append((lab, r["weed IoU difference"], r["95% low"], r["95% high"], r["90% low"], r["90% high"], GREY))
pos = [i + 1 for i in range(len(r3))] + [i + len(r3) + 2 for i in range(len(r2))]
forest(ax[0], rows, (-0.125, 0.062), pos=pos)
ax[0].set_ylim(len(r3) + len(r2) + 1.6, -0.4)
ax[0].text(-0.123, 0.05, "confirmatory, 5 seeds", fontsize=6.8, color=BLUE, va="center", fontweight="bold")
ax[0].text(-0.123, len(r3) + 1.05, "exploratory, 3 seeds", fontsize=6.8, color=INK2, va="center", fontweight="bold")
ax[0].set_xlabel("weed IoU minus SCOUT-Colour (thick 90%, thin 95%)")
ax[0].set_xticks([-0.10, -0.05, 0, 0.05])
ax[0].set_title("(a) Thermal designs against colour alone")
order = ["thermal only", "thermal + shape", "colour model", "colour model + thermal", "colour model + shape",
         "colour model + shape + thermal"]
short = ["thermal", "thermal + shape", "colour", "colour + thermal", "colour + shape", "colour + shape\n+ thermal"]
pl = PL.set_index("features").loc[order]
colmap = {"thermal only": ORANGE, "thermal + shape": ORANGE, "colour model": BLUE, "colour model + shape": BLUE,
          "colour model + thermal": GREEN, "colour model + shape + thermal": GREEN}
vals = pl["plant AUC (weed vs rice)"].to_numpy()
ax[1].barh(range(len(order)), vals, color=[colmap[o] for o in order], height=0.62, edgecolor="white")
for i, v in enumerate(vals):
    ax[1].text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=7)
ax[1].set_yticks(range(len(order)), short)
ax[1].invert_yaxis()
ax[1].set_xlim(0.80, 0.99)
ax[1].set_xlabel("AUC per plant")
ax[1].grid(axis="x")
ax[1].set_title("(b) Per plant")
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT / "fig6_thermal_tests.png")
plt.close(fig)

# ------------------------------------------------------------------ Figure 7: robustness
RU3 = pd.read_csv(R3 / "analysis" / "runs_breakdown_check.csv")
P3 = pd.read_csv(R3 / "analysis" / "per_photo_results.csv")
G3 = pd.read_csv(R3 / "analysis" / "gate_by_class_summary.csv").set_index("variant")
ru2 = []
for (v, sd, f), s in P2[P2.variant == "F0"].groupby(["variant", "seed", "fold"]):
    ru2.append(weed_iou(s))
fig, ax = plt.subplots(1, 3, figsize=(W_IN, 2.45), gridspec_kw={"width_ratios": [1.25, 0.85, 1.05]})
groups = [("SCOUT-Colour", RU3[RU3.variant == "C0"]["weed IoU"], BLUE), ("SCOUT-Fusion", RU3[RU3.variant == "F0R"]["weed IoU"], BLUE),
          ("+ thermal-only head", RU3[RU3.variant == "G2"]["weed IoU"], BLUE),
          ("original SCOUT-Fusion", RU3[RU3.variant == "F0"]["weed IoU"], GREEN),
          ("original, exploratory", pd.Series(ru2), GREY)]
rng = np.random.default_rng(5)
for i, (lab, v, col) in enumerate(groups):
    v = v.to_numpy()
    ax[0].scatter(v, i + rng.uniform(-0.17, 0.17, len(v)), s=10, color=col, alpha=0.75, linewidths=0)
    ax[0].plot([np.median(v)] * 2, [i - 0.27, i + 0.27], color="#191919", lw=1.4)
lowest = min(ru2)
ax[0].annotate("broken run (seed 7, fold 5)", xy=(lowest, 4.05), xytext=(0.07, 4.62), fontsize=6.4, va="center",
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax[0].set_ylim(4.85, -0.5)
ax[0].set_yticks(range(len(groups)), [g[0] for g in groups], fontsize=6.8)
ax[0].set_xlabel("weed IoU of one training run")
ax[0].set_xlim(0.03, 0.36)
ax[0].grid(axis="x")
ax[0].set_title("(a) Every training run")
shifts = [-6, -3, 0, 3]
key = {-6: "F0@-6C", -3: "F0@-3C", 0: "F0", 3: "F0@+3C"}
y = [weed_iou(P3[P3.variant == key[s_]]) for s_ in shifts]
ax[1].plot(shifts, y, color=GREEN, lw=1.8, marker="o", ms=4.5)
for ref, col in ((weed_iou(P3[P3.variant == "C0"]), BLUE), (weed_iou(P3[P3.variant == "F0R"]), BLUE)):
    ax[1].axhline(ref, color=col, lw=0.9, ls=(0, (3, 2)))
ax[1].text(3.4, weed_iou(P3[P3.variant == "C0"]) - 0.0035, "SCOUT-Colour and\nSCOUT-Fusion", fontsize=6.4, va="top", ha="right")
ax[1].text(3.4, y[-1] - 0.0035, "original SCOUT-Fusion", fontsize=6.4, va="top", ha="right")
ax[1].set_xticks(shifts, [f"{s_:+d}" if s_ else "0" for s_ in shifts])
ax[1].set_ylim(0.20, 0.24)
ax[1].set_xlabel("whole scene shifted (°C)")
ax[1].set_ylabel("weed IoU")
ax[1].grid(axis="y")
ax[1].set_title("(b) Scene temperature")
vs = [("F0R", "SCOUT-Fusion"), ("G1", "+ local contrast"), ("G2", "+ thermal-only head"), ("G3", "+ all changes"),
      ("F0", "original")]
yy = np.arange(len(vs))
for j_, (c, lab, col) in enumerate((("gate_water", "water or soil", GREY), ("gate_rice", "rice", GREEN), ("gate_weed", "weed", ORANGE))):
    ax[2].barh(yy + (j_ - 1) * 0.26, 100 * G3.loc[[v[0] for v in vs], c].to_numpy(), height=0.25, color=col,
               edgecolor="white", linewidth=0.6, label=lab)
ax[2].set_yticks(yy, [v[1] for v in vs], fontsize=6.8)
ax[2].invert_yaxis()
ax[2].set_xlabel("thermal gate weight (%)")
ax[2].set_xlim(0, 46)
for j_, (c, lab) in enumerate((("gate_water", "water or soil"), ("gate_rice", "rice"), ("gate_weed", "weed"))):
    ax[2].text(100 * G3.loc[vs[0][0], c] + 0.8, (j_ - 1) * 0.26, lab, fontsize=6.2, va="center")
ax[2].grid(axis="x")
ax[2].set_title("(c) Thermal gate by class")
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT / "fig7_robustness.png")
plt.close(fig)

# ------------------------------------------------------------------ Figure 5: maps on real test photos
if ROOT is not None:
    PHOTOS = [97, 67, 75, 6]
    COLS = np.array([[20, 20, 20], [0, 200, 0], [230, 0, 0]], np.uint8)
    fold = {p: (p - 1) // 20 + 1 for p in range(1, 101)}

    def gt(i):
        g = np.array(Image.open(ROOT / "Ground_truth_visible" / f"Ground_truth_visible_{i}.png").convert("RGB")).astype(int)
        y = np.zeros(g.shape[:2], np.uint8)
        y[(g[..., 1] > 127) & (g[..., 0] < 128)] = 1
        y[(g[..., 0] > 127) & (g[..., 1] < 128)] = 2
        return y

    def temp(i):
        im = Image.open(ROOT / "termal" / f"termal_{i}.png")
        lo, hi = (float(v) for v in str(im.info["Comment"]).strip().split("_"))
        h = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2HSV_FULL)[..., 0].astype(np.float32)
        h = np.where(h > 213, 0, h)
        return lo + np.clip((170.7 - h) / 170.7, 0, 1) * (hi - lo)

    def wiou(p, y):
        return ((p == 2) & (y == 2)).sum() / max(((p == 2) | (y == 2)).sum(), 1)

    heads = ["colour photo", "temperature (°C)", "ground truth", "U-Net (colour)", "SCOUT-Colour", "SCOUT-Fusion"]
    fig, ax = plt.subplots(len(PHOTOS), 6, figsize=(W_IN, 0.205 * W_IN * len(PHOTOS) * 385 / 594 * 1.0 + 0.35))
    for r, p in enumerate(PHOTOS):
        f = fold[p]
        y = gt(p)
        maps = {"T1": np.load(R2 / "maps" / f"T1_fold{f}.npz")[str(p)],
                "A1": np.load(R3 / "maps" / f"C0_s7_f{f}.npz")[str(p)],
                "P1R": np.load(R3 / "maps" / f"F0R_s7_f{f}.npz")[str(p)]}
        T = temp(p)
        ax[r, 0].imshow(np.array(Image.open(ROOT / "visible" / f"visible_{p}.png").convert("RGB")))
        im = ax[r, 1].imshow(T, cmap="inferno")
        ax[r, 2].imshow(COLS[y])
        for j, k in enumerate(("T1", "A1", "P1R")):
            ax[r, 3 + j].imshow(COLS[maps[k]])
            ax[r, 3 + j].text(0.03, 0.05, f"weed IoU {wiou(maps[k], y):.2f}", transform=ax[r, 3 + j].transAxes, fontsize=6.2,
                              color="white", va="bottom", bbox=dict(facecolor="black", alpha=0.55, pad=1.2, lw=0))
        ax[r, 0].text(0.03, 0.05, f"photo {p}", transform=ax[r, 0].transAxes, fontsize=6.2, color="white", va="bottom",
                      bbox=dict(facecolor="black", alpha=0.55, pad=1.2, lw=0))
        ax[r, 1].text(0.03, 0.05, f"{T.min():.0f} to {T.max():.0f} °C", transform=ax[r, 1].transAxes, fontsize=6.2,
                      color="white", va="bottom", bbox=dict(facecolor="black", alpha=0.55, pad=1.2, lw=0))
        for a in ax[r]:
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        if r == 0:
            for j, h in enumerate(heads):
                ax[0, j].set_title(h, fontsize=7, loc="center", fontweight="normal")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.005, wspace=0.03, hspace=0.04)
    fig.savefig(OUT / "fig5_maps.png", dpi=220)
    plt.close(fig)
print("done")
