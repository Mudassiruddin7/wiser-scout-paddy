"""Independent checks of the maize fall-armyworm numbers: are the 0.99 AUCs real held-out results, is there leakage,
and how easy is the task for trivial, non-learned methods?
Usage: python -I verify_maize.py <IFR.zip> <dir with faw_decode.py> <results dir>"""
import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

ZIP, CODE, RES = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(CODE))
import faw_decode


def roc_auc_score(y, p):
    """Mann-Whitney AUC with average ranks for ties."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    order = np.argsort(p, kind="mergesort"); r = np.empty(len(p)); sp = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sp[j + 1] == sp[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logreg_fit_predict(Xtr, ytr, Xte, lam=1e-2, it=50):
    """L2 logistic regression by Newton steps on standardised features."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd]; B = np.c_[np.ones(len(Xte)), (Xte - mu) / sd]
    w = np.zeros(A.shape[1])
    for _ in range(it):
        q = 1 / (1 + np.exp(-A @ w)); g = A.T @ (q - ytr) + lam * np.r_[0, w[1:]]
        H = A.T @ (A * (q * (1 - q))[:, None]) + lam * np.eye(len(w)); w -= np.linalg.solve(H, g)
    return 1 / (1 + np.exp(-B @ w))


def jobs():
    zf = zipfile.ZipFile(ZIP)
    names = sorted(n for n in zf.namelist() if n.lower().endswith(".jpg") and "__MACOSX" not in n)
    return [(n, zf.read(n), 256, 320, 0.95, 100, 15.0, 0.1) for n in names]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    meta = pd.read_csv(RES / "analysis/photo_metadata.csv")
    oof = pd.read_csv(RES / "analysis/out_of_fold_predictions.csv")
    rep = pd.read_csv(RES / "analysis/auc_by_task_scope_modality.csv")

    print("== 1. AUC recomputed from the saved held-out predictions (sklearn), against the reported values")
    for (task, scope, mod), g in oof.groupby(["task", "scope", "modality"]):
        per_seed = [roc_auc_score(s.label, s.prob) for _, s in g.groupby("seed")]
        mean_prob = g.groupby("image").agg(label=("label", "first"), prob=("prob", "mean"))
        r = rep[(rep.task == task) & (rep.scope == scope) & (rep.modality == mod)]
        print(f"{task:4s} {scope:10s} {mod:8s} per-seed AUC {np.mean(per_seed):.3f} (min {min(per_seed):.3f})"
              f"  seed-averaged {roc_auc_score(mean_prob.label, mean_prob.prob):.3f}"
              f"  reported {r.iloc[0, 3] if len(r) else float('nan'):.3f}")

    print("\n== 2. fold integrity (faw task)")
    f = oof[oof.task == "faw"]
    folds_per_group = f.groupby("group").fold.nunique()
    print("bursts in more than one fold:", int((folds_per_group > 1).sum()), "of", len(folds_per_group))
    cnt = f.groupby(["scope", "modality", "seed", "image"]).size()
    print("predictions per photo per model and seed: min", cnt.min(), "max", cnt.max(),
          "| photos covered:", f.image.nunique())
    fold_of = f.drop_duplicates("image").set_index("image").fold.sort_index()
    lab = f.drop_duplicates("image").set_index("image").label.sort_index().to_numpy()

    print("\n== decoding the 632 photos again for the trivial baselines ...")
    with ProcessPoolExecutor() as ex:
        out = [o for o in ex.map(faw_decode.decode, jobs(), chunksize=4) if o["ok"]]
    assert [o["name"] for o in out] == meta.name.tolist(), "photo order differs from the notebook"
    col = np.stack([o["col"] for o in out]).astype(np.float32) / 255          # [n, H, W, 3]
    tmp = np.stack([o["temp"] for o in out]).astype(np.float32)               # [n, H, W]
    leaf = np.stack([o["mask"] for o in out]).astype(bool)
    folds = fold_of.to_numpy()

    def cv_auc(X):
        p = np.zeros(len(X))
        for k in np.unique(folds):
            te = folds == k
            p[te] = logreg_fit_predict(X[~te], lab[~te], X[te])
        return roc_auc_score(lab, p)

    def masked_mean(a, m):
        return np.array([x[mm].mean(0) if mm.any() else x.reshape(-1, *x.shape[2:]).mean(0) for x, mm in zip(a, m)])

    print("\n== 3. trivial non-learned baselines, same five folds (logistic regression on a few numbers)")
    feats = {
        "mean colour of the whole photo (3 numbers)": col.mean((1, 2)),
        "mean colour of the background only (3 numbers)": masked_mean(col, ~leaf),
        "mean + spread of temperature, whole photo (2)": np.c_[tmp.mean((1, 2)), tmp.std((1, 2))],
        "mean temperature of the background only (1)": masked_mean(tmp[..., None], ~leaf),
        "mean temperature of the leaves only (1)": masked_mean(tmp[..., None], leaf),
        "leaf share of the photo (1)": leaf.mean((1, 2))[:, None],
    }
    for k, X in feats.items():
        print(f"{k:50s} AUC {cv_auc(np.asarray(X).reshape(len(X), -1)):.3f}")

    print("\n== 4. nearest-neighbour check on 16 x 20 thumbnails (no training at all)")
    import cv2
    th = np.stack([cv2.resize(c, (20, 16), interpolation=cv2.INTER_AREA).ravel() for c in col])
    th = (th - th.mean(1, keepdims=True)) / (th.std(1, keepdims=True) + 1e-6)
    sim = th @ th.T / th.shape[1]
    np.fill_diagonal(sim, -9)
    other = folds[:, None] != folds[None, :]
    s_other = np.where(other, sim, -9)
    nn = s_other.argmax(1)
    print("label of the most similar photo in another fold agrees with the true label:",
          f"{(lab[nn] == lab).mean():.3f}")
    score = np.array([s_other[i][lab == 1].max() - s_other[i][lab == 0].max() for i in range(len(lab))])
    print(f"AUC of 'more similar to an infested photo in another fold': {roc_auc_score(lab, score):.3f}")
    best = s_other.max(1)
    print(f"closest photo in another fold: median similarity {np.median(best):.3f}, share above 0.95 "
          f"{(best > 0.95).mean():.3f}, above 0.98 {(best > 0.98).mean():.3f}")

    print("\n== 5. full-photo models split by healthy day (seed-averaged held-out probabilities)")
    day = meta.day.to_numpy()
    for mod in ("colour", "thermal", "fusion"):
        g = f[(f.scope == "full") & (f.modality == mod)].groupby("image").prob.mean().sort_index().to_numpy()
        for d in sorted(set(day[lab == 0])):
            keep = (lab == 1) | (day == d)
            print(f"{mod:8s} infested (8 Nov) vs healthy {d}: AUC {roc_auc_score(lab[keep], g[keep]):.3f}")
    acc = {mod: ((f[(f.scope == 'full') & (f.modality == mod)].groupby('image').prob.mean().sort_index().to_numpy() > 0.5)
                 == lab).mean() for mod in ("colour", "thermal", "fusion")}
    print("accuracy at 0.5, seed-averaged:", {k: round(v, 3) for k, v in acc.items()})
