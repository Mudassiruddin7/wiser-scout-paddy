"""Checks asked for by the review: decoding sensitivity (against the camera's own colour bar), width matching details,
validation photos per fold, scene overlap between photos.   python review_checks.py <dataset root> <readme image6.jpeg>"""
import sys, itertools, json
import numpy as np, cv2
from pathlib import Path
from PIL import Image

R, BAR = Path(sys.argv[1]), sys.argv[2]
out = {}

# ---------------------------------------------------------------- colour bar from the readme figure (32 C bottom, 42 C top)
bar_img = np.array(Image.open(BAR).convert("RGB")).astype(np.float32)
col = bar_img[:, 610:622].mean(1)                              # average across the bar width
sat = cv2.cvtColor(col[None].astype(np.uint8), cv2.COLOR_RGB2HSV)[0, :, 1]
top, bot = 40, 302                                            # bar ends, read from the figure
pal = col[top:bot + 1][::-1]                                   # index 0 = coldest (bottom)
pal_lab = cv2.cvtColor(pal[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
frac = np.linspace(0, 1, len(pal))
out["bar_rows"] = [int(top), int(bot), len(pal)]


def tags(i):
    im = Image.open(R / "termal" / f"termal_{i}.png")
    lo, hi = (float(v) for v in str(im.info["Comment"]).strip().split("_"))
    return np.array(im.convert("RGB")), lo, hi


def decode_hue(rgb, lo, hi):
    h = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL)[..., 0].astype(np.float32)
    h = np.where(h > 213, 0, h)
    return lo + np.clip((170.7 - h) / 170.7, 0, 1) * (hi - lo)


# lookup table over a 32^3 RGB grid for speed: nearest bar colour in Lab
grid = np.stack(np.meshgrid(*[np.arange(4, 256, 8)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.uint8)
glab = cv2.cvtColor(grid[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
d2 = ((glab[:, None, :] - pal_lab[None]) ** 2).sum(-1)
LUT_F = frac[d2.argmin(1)].reshape(32, 32, 32)
LUT_D = np.sqrt(d2.min(1)).reshape(32, 32, 32)


def decode_bar(rgb, lo, hi):
    q = (rgb // 8).astype(np.int32)
    f = LUT_F[q[..., 0], q[..., 1], q[..., 2]]
    dist = LUT_D[q[..., 0], q[..., 1], q[..., 2]]
    return lo + f * (hi - lo), dist


def gt(folder, i):
    g = np.array(Image.open(R / folder / f"{folder}_{i}.png").convert("RGB")).astype(int)
    return (g[..., 1] > 127) & (g[..., 0] < 128), (g[..., 0] > 127) & (g[..., 1] < 128)


BINS = [(0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5), (5, 1e9)]
MINPX = 30


def gaps(T, rice, weed):
    water = ~(rice | weed)
    r = {"rice_minus_water": np.median(T[rice]) - np.median(T[water]),
         "weed_minus_rice": np.median(T[weed]) - np.median(T[rice])}
    hw = {k: cv2.dilate(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5), np.ones((9, 9), np.uint8))
          for k, m in (("rice", rice), ("weed", weed))}
    num, den, used = 0.0, 0, 0
    for b in BINS:
        rr = rice & (hw["rice"] >= b[0]) & (hw["rice"] < b[1])
        ww = weed & (hw["weed"] >= b[0]) & (hw["weed"] < b[1])
        if rr.sum() >= MINPX and ww.sum() >= MINPX:
            num += (np.median(T[ww]) - np.median(T[rr])) * ww.sum(); den += ww.sum(); used += ww.sum()
    r["width_matched"] = num / den if den else np.nan
    r["weed_px_used"] = used / max(weed.sum(), 1)
    return r


variants = {"hue": [], "bar": [], "range_+1C": [], "range_-1C": [], "hue_gamma_0.8": [], "hue_gamma_1.25": []}
pix_diff, nonpal, txt = [], [], []
for i in range(1, 101):
    rgb, lo, hi = tags(i)
    rice, weed = gt("Ground_truth_termal", i)
    if not (rice.any() and weed.any()):
        continue
    Th = decode_hue(rgb, lo, hi)
    Tb, dist = decode_bar(rgb, lo, hi)
    pix_diff.append(np.median(np.abs(Th - Tb)))
    nonpal.append((dist > 20).mean())
    t = (Th - lo) / (hi - lo)
    variants["hue"].append(gaps(Th, rice, weed))
    variants["bar"].append(gaps(Tb, rice, weed))
    variants["range_+1C"].append(gaps(lo - 0.5 + t * (hi - lo + 1), rice, weed))
    variants["range_-1C"].append(gaps(lo + 0.5 + t * (hi - lo - 1), rice, weed))
    variants["hue_gamma_0.8"].append(gaps(lo + t ** 0.8 * (hi - lo), rice, weed))
    variants["hue_gamma_1.25"].append(gaps(lo + t ** 1.25 * (hi - lo), rice, weed))

rng = np.random.default_rng(0)
summ = {}
for k, v in variants.items():
    a = {m: np.array([x[m] for x in v]) for m in v[0]}
    wm = a["width_matched"]
    bs = [np.median(rng.choice(wm, len(wm))) for _ in range(2000)]
    summ[k] = {"rice_minus_water": round(float(np.median(a["rice_minus_water"])), 2),
               "weed_minus_rice": round(float(np.median(a["weed_minus_rice"])), 2),
               "weed_warmer_share": round(float((a["weed_minus_rice"] > 0).mean()), 2),
               "width_matched": round(float(np.median(wm)), 2),
               "width_ci": [round(float(x), 2) for x in np.percentile(bs, [2.5, 97.5])],
               "width_warmer_share": round(float((wm > 0).mean()), 2),
               "weed_px_used_median": round(float(np.median(a["weed_px_used"])), 3),
               "photos": len(wm)}
out["decoding"] = summ
out["hue_vs_bar_median_abs_C"] = round(float(np.median(pix_diff)), 2)
out["hue_vs_bar_p90_of_photo_medians_C"] = round(float(np.percentile(pix_diff, 90)), 2)
out["non_palette_pixel_share_median"] = round(float(np.median(nonpal)), 4)
out["non_palette_pixel_share_max"] = round(float(np.max(nonpal)), 4)

# ---------------------------------------------------------------- validation photos per fold (rule of the notebook)
folds = np.array_split(np.arange(100), 5)
val = {}
for f, te in enumerate(folds):
    rest = np.setdiff1d(np.arange(100), te)
    step = max(1, len(rest) // 12)
    val[f + 1] = [int(x) + 1 for x in rest[::step][:12]]
out["validation_photos"] = val

import os
if os.environ.get('SKIP_OVERLAP'):
    print(json.dumps(out, indent=1)); sys.exit()
# ---------------------------------------------------------------- scene overlap between photos (ORB + RANSAC)
orb = cv2.ORB_create(3000)
feats = []
for i in range(1, 101):
    g = cv2.cvtColor(np.array(Image.open(R / "visible" / f"visible_{i}.png").convert("RGB")), cv2.COLOR_RGB2GRAY)
    feats.append(orb.detectAndCompute(g, None))
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
pairs = []
for a, b in itertools.combinations(range(100), 2):
    ka, da = feats[a]; kb, db = feats[b]
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        continue
    m = [x for x, y in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
    if len(m) < 12:
        continue
    src = np.float32([ka[x.queryIdx].pt for x in m]); dst = np.float32([kb[x.trainIdx].pt for x in m])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    n = int(inl.sum()) if inl is not None else 0
    pairs.append((a + 1, b + 1, n, len(m)))
pairs.sort(key=lambda x: -x[2])
fold_of = {i + 1: f + 1 for f, te in enumerate(folds) for i in te}
out["overlap_top10"] = pairs[:10]
inl = np.array([p[2] for p in pairs])
out["overlap_inlier_percentiles_50_99_max"] = [int(np.percentile(inl, 50)), int(np.percentile(inl, 99)), int(inl.max())]
for thr in (30, 60):
    flagged = [p for p in pairs if p[2] >= thr]
    out[f"pairs_ge_{thr}_inliers"] = {"total": len(flagged),
                                      "across_folds": sum(fold_of[p[0]] != fold_of[p[1]] for p in flagged),
                                      "adjacent_ids": sum(abs(p[0] - p[1]) == 1 for p in flagged)}
cross = [p for p in pairs if fold_of[p[0]] != fold_of[p[1]]]
out["max_inliers_across_folds"] = cross[0] if cross else None
out["pairs_ge_20"] = [p for p in pairs if p[2] >= 20]
print(json.dumps({k: out[k] for k in out if k != "decoding"}, indent=None))
