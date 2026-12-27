"""Every number the paper quotes from rounds 2 (notebook 08) and 3 (notebook 09), computed from the result CSVs.
    python paper_numbers.py   (run from anywhere; paths are relative to this file)"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
R2 = HERE / "results" / "scout_iran_thermal_outputs" / "analysis"
R3 = HERE / "results" / "scout_iran_claims_outputs" / "analysis"
CM = [f"cm{i}{j}" for i in range(3) for j in range(3)]
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def scores(P):
    out = []
    for v, s in P.groupby("variant", sort=False):
        m = s[CM].sum().to_numpy().reshape(3, 3).astype(float)
        tp = np.diag(m)
        iou = tp / (m.sum(0) + m.sum(1) - tp)
        f1w = 2 * tp[2] / (m[2].sum() + m[:, 2].sum())
        seeds = [s[s.seed == k][CM].sum().to_numpy().reshape(3, 3) for k in sorted(s.seed.unique())]
        seed_w = [np.diag(c)[2] / (c.sum(0)[2] + c.sum(1)[2] - c[2, 2]) for c in seeds]
        folds = {f: s[s.fold == f][CM].sum().to_numpy().reshape(3, 3) for f in sorted(s.fold.unique())}
        fold_w = {f: c[2, 2] / (c.sum(0)[2] + c.sum(1)[2] - c[2, 2]) for f, c in folds.items()}
        out.append({"variant": v, "accuracy %": 100 * tp.sum() / m.sum(), "mIoU": iou.mean(), "rice IoU": iou[1],
                    "weed IoU": iou[2], "weed F1": f1w,
                    "weed precision": tp[2] / m[:, 2].sum(), "weed recall": tp[2] / m[2].sum(),
                    "weed plants as weed %": 100 * s.weed_plants_as_weed.sum() / s.weed_plants.sum(),
                    "rice plants as weed %": 100 * s.rice_plants_as_weed.sum() / s.rice_plants.sum(),
                    "seed min": min(seed_w), "seed max": max(seed_w),
                    **{f"fold {f}": w for f, w in fold_w.items()}})
    return pd.DataFrame(out)


for name, d in (("ROUND 2 (notebook 08, 3 seeds)", R2), ("ROUND 3 (notebook 09, 5 seeds)", R3)):
    P = pd.read_csv(d / "per_photo_results.csv")
    print(f"\n===== {name}")
    print(scores(P).round(4).to_string(index=False))
    r = pd.read_csv(d / "results_by_variant.csv")
    keep = [c for c in ("variant", "spray patch precision", "rice false targets per photo", "weed plants reached by spray",
                        "params_M", "ms_per_image") if c in r.columns]
    print(r[keep].round(3).to_string(index=False))

print("\n===== class shares and photo counts (round 3 C0 truth)")
P = pd.read_csv(R3 / "per_photo_results.csv")
c0 = P[(P.variant == "C0") & (P.seed == 7)]
tr = np.array([c0[[f"cm{i}{j}" for j in range(3)]].sum(1).to_numpy() for i in range(3)])
tot = tr.sum()
print("water/rice/weed %", (100 * tr.sum(1) / tot).round(2), "photos", c0.photo.nunique())
print("\n===== round 2 fit and round 3 fit")
print(pd.read_csv(R2 / "fit_summary.csv").round(3).to_string(index=False))
print(pd.read_csv(R3 / "fit_summary.csv").round(3).to_string(index=False))
