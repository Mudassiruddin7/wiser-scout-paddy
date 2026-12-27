"""Plant-level information test: does thermal tell weed from rice beyond what the colour model (C0) already knows?
Uses the numbered plant outlines (same plant number in the colour and thermal views), so no alignment is needed.
Out-of-fold logistic regression over the notebook's 5 folds; AUC; photo-group bootstrap for AUC differences.
    python -I plant_info.py <dataset root> <08 maps dir>"""
import sys
import numpy as np
import cv2
from pathlib import Path
from PIL import Image

R, MAPS = Path(sys.argv[1]), Path(sys.argv[2])
OVER = [[2, 3], [10, 11], [17, 19], [38, 39]]


def rd(folder, i, mode=None):
    im = Image.open(R / folder / f"{folder}_{i}.png")
    return np.array(im.convert(mode) if mode else im)


def classes(folder, i):
    g = rd(folder, i, "RGB").astype(np.int16)
    y = np.zeros(g.shape[:2], np.uint8)
    y[(g[..., 1] > 127) & (g[..., 0] < 128)] = 1
    y[(g[..., 0] > 127) & (g[..., 1] < 128)] = 2
    return y


def temp(i):
    im = Image.open(R / "termal" / f"termal_{i}.png")
    lo, hi = (float(v) for v in str(im.info["Comment"]).strip().split("_"))
    h = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2HSV_FULL)[..., 0].astype(np.float32)
    h = np.where(h > 213, 0, h)
    return lo + np.clip((170.7 - h) / 170.7, 0, 1) * (hi - lo)


folds = np.array_split(np.arange(1, 101), 5)
fold_of = {int(p): f for f, ps in enumerate(folds) for p in ps}
c0 = {}
for f in range(5):
    z = np.load(MAPS / f"C0_fold{f + 1}.npz")
    c0 |= {int(k): z[k] for k in z.files}

rows = []
for i in range(1, 101):
    rgb = rd("visible", i, "RGB").astype(np.float32)
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    chrom = rgb / (rgb.sum(-1, keepdims=True) + 1e-6)
    exg = 2 * chrom[..., 1] - chrom[..., 0] - chrom[..., 2]
    lv, lt = rd("label_visible", i), rd("label_termal", i)
    yv, yt = classes("Ground_truth_visible", i), classes("Ground_truth_termal", i)
    T = temp(i)
    med = np.median(T)
    plants_t = yt > 0
    pred = c0[i]
    for k in np.intersect1d(np.unique(lv), np.unique(lt)):
        if k == 0:
            continue
        mv, mt = lv == k, lt == k
        if mv.sum() < 20 or mt.sum() < 20:
            continue
        gv, gt = np.bincount(yv[mv], minlength=3), np.bincount(yt[mt], minlength=3)
        if gv[1] + gv[2] == 0 or gt[1] + gt[2] == 0:
            continue
        cv_, ct_ = (1 if gv[1] >= gv[2] else 2), (1 if gt[1] >= gt[2] else 2)
        if cv_ != ct_:
            continue                                  # the two label views disagree on this plant
        others = plants_t & ~mt
        hw = cv2.distanceTransform(mv.astype(np.uint8), cv2.DIST_L2, 5)[mv]
        pp = np.bincount(pred[mv], minlength=3) / mv.sum()
        tp = T[mt]
        rows.append({
            "photo": i, "fold": fold_of[i], "weed": int(cv_ == 2),
            # colour model belief (out of sample: C0 seed 7, model of this photo's test fold)
            "c0_weed": pp[2], "c0_rice": pp[1],
            # hand-crafted colour and shape
            "exg": exg[mv].mean(), "g": chrom[..., 1][mv].mean(), "r": chrom[..., 0][mv].mean(),
            "hue": hsv[..., 0][mv].mean(), "sat": hsv[..., 1][mv].mean(), "val": hsv[..., 2][mv].mean(),
            "val_sd": hsv[..., 2][mv].std(), "log_area": np.log(mv.sum()), "half_width": hw.mean(),
            # thermal (thermal view)
            "t_rel": tp.mean() - med,
            "t_vs_plants": tp.mean() - (np.median(T[others]) if others.any() else med),
            "t_sd": tp.std(), "t_abs": tp.mean(),
        })

import pandas as pd
D = pd.DataFrame(rows)
print(f"plants used: {len(D)} ({D.weed.sum()} weed, {(1 - D.weed).sum()} rice) from {D.photo.nunique()} photos")
print("median thermal features by class:\n", D.groupby("weed")[["t_rel", "t_vs_plants", "t_sd", "t_abs", "half_width"]].median().round(3))


def logreg(X, y, lam=1.0, iters=200):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):                                    # Newton steps, L2 on the slopes
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + lam * np.r_[0, w[1:]]
        Hs = (Z * (p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(Hs, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return lambda Xn: 1 / (1 + np.exp(-(np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w)))


def auc(s, y):
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


SETS = {
    "C0 belief": ["c0_weed", "c0_rice"],
    "C0 belief + thermal": ["c0_weed", "c0_rice", "t_rel", "t_vs_plants", "t_sd"],
    "C0 belief + shape": ["c0_weed", "c0_rice", "log_area", "half_width"],
    "C0 belief + shape + thermal": ["c0_weed", "c0_rice", "log_area", "half_width", "t_rel", "t_vs_plants", "t_sd"],
    "hand colour + shape": ["exg", "g", "r", "hue", "sat", "val", "val_sd", "log_area", "half_width"],
    "hand colour + shape + thermal": ["exg", "g", "r", "hue", "sat", "val", "val_sd", "log_area", "half_width",
                                      "t_rel", "t_vs_plants", "t_sd"],
    "thermal + shape": ["t_rel", "t_vs_plants", "t_sd", "log_area", "half_width"],
    "thermal only": ["t_rel", "t_vs_plants", "t_sd"],
    "thermal + absolute T": ["t_rel", "t_vs_plants", "t_sd", "t_abs"],
}
y = D.weed.to_numpy()
oof = {}
for name, cols in SETS.items():
    s = np.zeros(len(D))
    for f in range(5):
        te = (D.fold == f).to_numpy()
        model = logreg(D.loc[~te, cols].to_numpy(float), y[~te])
        s[te] = model(D.loc[te, cols].to_numpy(float))
    oof[name] = s

group = {p: p for p in range(1, 101)}
for g in OVER:
    for p in g:
        group[p] = g[0]
D["group"] = D.photo.map(group)
gids = D.group.unique()
idx_by_g = {g: np.flatnonzero(D.group.to_numpy() == g) for g in gids}
rng = np.random.default_rng(3)
boots = [np.concatenate([idx_by_g[g] for g in rng.choice(gids, len(gids))]) for _ in range(2000)]


def ci_diff(a, b):
    d = [auc(oof[a][ix], y[ix]) - auc(oof[b][ix], y[ix]) for ix in boots]
    return np.percentile(d, [2.5, 97.5])


print("\nplant-level AUC (weed vs rice), out of fold:")
for name in SETS:
    print(f"  {name:32s} {auc(oof[name], y):.3f}")
for a, b in [("C0 belief + thermal", "C0 belief"), ("C0 belief + shape + thermal", "C0 belief + shape"),
             ("hand colour + shape + thermal", "hand colour + shape"), ("thermal + absolute T", "thermal only")]:
    lo, hi = ci_diff(a, b)
    print(f"  {a} minus {b}: {auc(oof[a], y) - auc(oof[b], y):+.3f} (95% {lo:+.3f} to {hi:+.3f})")

# how many C0 mistakes could thermal fix? plants C0 calls wrongly (majority of plant pixels)
call = np.where(D.c0_weed > D.c0_rice, 1, 0)
wrong = call != y
print(f"\nC0 plant calls wrong: {wrong.sum()} of {len(y)} ({wrong.mean():.0%}); weed plants missed: {((call == 0) & (y == 1)).sum()} "
      f"of {y.sum()}; rice called weed: {((call == 1) & (y == 0)).sum()} of {(y == 0).sum()}")
for name in ("C0 belief", "C0 belief + thermal", "C0 belief + shape", "C0 belief + shape + thermal"):
    thr = np.quantile(oof[name], 1 - y.mean())                # same number of weed calls as true weeds
    c = (oof[name] >= thr).astype(int)
    print(f"  {name:32s} plant calls wrong at matched rate: {(c != y).sum()}")
