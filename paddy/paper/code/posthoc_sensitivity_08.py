"""Post-hoc sensitivity checks on notebook 08 results (same two-level grouped bootstrap as the notebook)."""
import sys
import numpy as np
import pandas as pd

P = pd.read_csv(sys.argv[1])
CM = [f"cm{i}{j}" for i in range(3) for j in range(3)]
OVER = [[2, 3], [10, 11], [17, 19], [38, 39]]
B = 4000


def iou_from(cm):
    cm = np.asarray(cm, np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2) - tp
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan)


def setup(P, seeds, photos):
    gof = {p: p for p in photos}
    for g in OVER:
        for p in g:
            if p in gof:
                gof[p] = g[0]
    groups = sorted({gof[p] for p in photos})
    gsel = [[i for i, p in enumerate(photos) if gof[p] == g] for g in groups]
    rng = np.random.default_rng(11)
    WG = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=B).astype(float)
    WS = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=B).astype(float)

    def tensor(v):
        out = np.zeros((len(seeds), len(groups), 3, 3))
        t = P[P.variant == v]
        for si, s in enumerate(seeds):
            ts = t[t.seed == s].groupby("photo")[CM].sum().reindex(photos).fillna(0).to_numpy().reshape(-1, 3, 3)
            for gi, idx in enumerate(gsel):
                out[si, gi] = ts[idx].sum(0)
        return out

    def diff(a, b):
        Ta, Tb = tensor(a), tensor(b)
        da = iou_from(np.einsum("bs,bg,sgij->bij", WS, WG, Ta))[:, 2]
        db = iou_from(np.einsum("bs,bg,sgij->bij", WS, WG, Tb))[:, 2]
        d = da - db
        est = iou_from(Ta.sum((0, 1)))[2] - iou_from(Tb.sum((0, 1)))[2]
        return est, np.percentile(d, [5, 95]), np.percentile(d, [2.5, 97.5])
    return diff


def show(label, diff, pairs):
    print(f"\n== {label}")
    for a, b in pairs:
        est, ci90, ci95 = diff(a, b)
        eq = ci90[0] > -0.02 and ci90[1] < 0.02
        print(f"  {a:7s} - {b}: {est:+.4f}  90% [{ci90[0]:+.4f}, {ci90[1]:+.4f}]  95% [{ci95[0]:+.4f}, {ci95[1]:+.4f}]  "
              f"equivalent(±0.02)={eq}")


ALL = sorted(P.photo.unique())
PAIRS = [("F0", "C0"), ("F0-off", "C0"), ("F1", "C0"), ("F3", "C0"), ("F4", "C0"), ("F5", "C0"), ("F6", "C0"), ("C2", "C0")]
show("as run (all 3 seeds, all photos) - should match the notebook", setup(P, [7, 1007, 2007], ALL), PAIRS)
show("seeds 1007 and 2007 only (drops the seed with the broken F0 run)", setup(P, [1007, 2007], ALL), PAIRS)
fold = pd.read_csv(sys.argv[2])
f14 = sorted(fold[(fold.role == "test") & (fold.fold != 5)].photo.unique())
show("folds 1-4 only (drops the coldest test fold)", setup(P[P.photo.isin(f14)], [7, 1007, 2007], f14), PAIRS)

# false-alarm check: predicted weed pixels / true weed pixels, per run, fold 5
print("\n== predicted-to-true weed pixel ratio per run (fold 5; ~1 is sane)")
r = P.assign(pred=P.cm02 + P.cm12 + P.cm22, true=P.cm20 + P.cm21 + P.cm22)
r = r[(r.fold == 5) & r.variant.isin(["C0", "F0", "F0-off", "F1", "F2", "F3", "F4", "F5", "F6", "D1"])]
t = r.groupby(["variant", "seed"])[["pred", "true"]].sum()
print((t.pred / t.true).unstack().round(2).to_string())
r_all = P.assign(pred=P.cm02 + P.cm12 + P.cm22, true=P.cm20 + P.cm21 + P.cm22).groupby(["variant", "seed", "fold"])[["pred", "true"]].sum()
q = (r_all.pred / r_all.true)
print("\nruns with ratio > 3:", q[q > 3].round(2).to_dict())
