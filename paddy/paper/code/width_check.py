import sys, numpy as np, cv2
from pathlib import Path
from PIL import Image
R = Path(sys.argv[1])
def temp(i):
    im = Image.open(R/"termal"/f"termal_{i}.png"); lo, hi = map(float, str(im.info["Comment"]).strip().split("_"))
    h = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2HSV_FULL)[...,0].astype(np.float32); h = np.where(h > 213, 0, h)
    return lo + np.clip((170.7-h)/170.7, 0, 1)*(hi-lo)
bins = [(0,1.5),(1.5,2.5),(2.5,3.5),(3.5,5),(5,99)]
D = {b: [] for b in bins}; allp = []; wid = {1: [], 2: []}; matched = []
for i in range(1, 101):
    T = temp(i); g = np.array(Image.open(R/"Ground_truth_termal"/f"Ground_truth_termal_{i}.png").convert("RGB")).astype(int)
    rice = (g[...,1] > 127) & (g[...,0] < 128); weed = (g[...,0] > 127) & (g[...,1] < 128)
    if not weed.any() or not rice.any(): continue
    dt = {k: cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) for k, m in ((1, rice), (2, weed))}
    # local half-width: the largest distance value within reach, carried to every pixel of the leaf
    hw = {k: cv2.dilate(d, np.ones((9, 9), np.uint8)) for k, d in dt.items()}
    wid[1].append(np.median(hw[1][rice])); wid[2].append(np.median(hw[2][weed]))
    allp.append(np.median(T[weed]) - np.median(T[rice]))
    w = []; n = []
    for b in bins:
        r = rice & (hw[1] >= b[0]) & (hw[1] < b[1]); q = weed & (hw[2] >= b[0]) & (hw[2] < b[1])
        if r.sum() >= 30 and q.sum() >= 30:
            d = np.median(T[q]) - np.median(T[r]); D[b].append(d); w.append(d*q.sum()); n.append(q.sum())
    if n: matched.append(sum(w)/sum(n))
print("photos", len(allp), "unmatched weed-rice median %.2f, warmer in %.0f%%" % (np.median(allp), 100*np.mean(np.array(allp) > 0)))
print("median local half-width px: rice %.1f weed %.1f" % (np.median(wid[1]), np.median(wid[2])))
for b in bins:
    v = np.array(D[b]); print(b, "photos", len(v), "median diff %.2f" % np.median(v) if len(v) else "", "warmer %.0f%%" % (100*np.mean(v > 0)) if len(v) else "")
m = np.array(matched); rng = np.random.default_rng(0)
bs = [np.median(rng.choice(m, len(m))) for _ in range(2000)]
print("width-matched: photos %d, median %.2f (95%% CI %.2f to %.2f), warmer in %.0f%%" % (len(m), np.median(m), *np.percentile(bs, [2.5, 97.5]), 100*np.mean(m > 0)))
