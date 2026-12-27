# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.20",
#     "torch>=2.7",
#     "torchvision>=0.22",
#     "timm>=1.0.20",
#     "numpy>=1.26",
#     "pandas>=2.0",
#     "matplotlib>=3.8",
#     "pillow>=10",
#     "requests>=2.31",
#     "opencv-python-headless>=4.9",
# ]
# ///
"""SCOUT-NB10-MAIZE-FAW. SCOUT on maize leaves with and without fall armyworm (FAW): colour alone, thermal alone and
both, on 632 radiometric FLIR E8 images (Sandhya et al. 2025, Figshare 28388018), each carrying its own colour photo.
The classes were captured on different days (FAW 8 Nov 2023; healthy 9 and 11 Nov), so the notebook also measures how
much of any result can come from the capture session instead of the insect (day detector, background-only input,
metadata baselines). All tests and decision rules are fixed below, before the run.

GPU use: up to 8 helper processes train runs side by side on one GPU; every process keeps the whole dataset on the GPU
and augments there (no data loader), with bf16, channels-last and fused AdamW; results are written by a background
thread; image decoding uses all CPU cores; a monitor logs GPU utilisation every 5 s.

molab:     open the notebook, choose "Run all" once (about 45-75 minutes on an RTX PRO 6000).
terminal:  python 10_maize_faw_thermal.py   (SCOUT_MODE=smoke for a quick CPU check)
"""

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")    # public downloads need no token; hide the "no token" notice
    import io
    import json
    import logging
    import platform
    import subprocess
    import sys
    import threading
    import time
    import traceback
    import zipfile
    import contextlib
    import importlib
    import concurrent.futures as cf
    import multiprocessing
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2
    import requests
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    T_START = time.time()
    return (F, Path, T_START, cf, contextlib, cv2, importlib, io, json, mo, multiprocessing, nn, np, os, pd,
            platform, plt, requests, subprocess, sys, threading, time, timm, torch, traceback, zipfile)


@app.cell
def _(mo):
    mo.md(r"""
    # SCOUT on maize: does thermal help detect fall armyworm?

    Our paddy study found that thermal adds nothing to *weed* mapping, because temperature tells little about a
    leaf's shape. Insect feeding is different: it changes how a leaf transpires, so temperature could carry real
    signal. This notebook trains the SCOUT network on **colour alone**, **thermal alone** and **both** (gated fusion,
    Equations 2-4 of the paper) to classify maize leaves as healthy or infested by fall armyworm.

    **Data.** 632 radiometric FLIR E8 photos (325 infested, 307 healthy). Each file holds the raw 320 x 240 thermal
    readings, the camera's calibration constants and the camera's own 640 x 480 colour photo, so the pairs are exact.
    Temperatures are recomputed with an emissivity of 0.95 (the camera was set to 0.25), and the network sees only
    temperature relative to the photo median plus local contrast, never the absolute level.

    **The confound.** Every infested photo was taken on 8 November 2023 (10:05-11:07) and every healthy photo on
    9 and 11 November (11:03-11:59). A network can therefore score well by recognising the day (light, air temperature,
    soil, camera position) instead of the insect. The notebook measures this directly.

    | Test (fixed before the run) | Rule |
    |---|---|
    | **Thermal signal** | thermal-only AUC on the full photo: 95% interval above 0.5 |
    | **Thermal gain** | fusion minus colour AUC on the full photo: 95% interval above 0 |
    | **Shortcut check** | a modality's result counts as evidence of FAW detection only if its *day detector* (healthy 9 Nov vs healthy 11 Nov, full photo) and its *background-only* FAW model both stay below AUC 0.75 (95% upper bound) |
    | **Metadata baselines** | AUC of capture hour, camera settings and mean leaf temperature alone, reported for context |

    **Runs.** FAW task: 3 inputs (full photo, leaf pixels, background only) x 3 modalities x 5 seeds x 5 folds.
    Day detector: full photo x 3 modalities x 3 seeds x 5 folds. The leaf mask is made from colour alone (green or
    cyan hue, or high greenness); it misses some pale, sun-lit leaves, and in the masked inputs the thermal model
    sees a colour-derived shape, so the full photo is the primary input and the masked ones are secondary. Folds keep
    photos taken within 20 s of each other together. Intervals: two-level bootstrap over photo groups and seeds.
    """)
    return


@app.cell
def _(Path, json, mo, os, pd, torch):
    GPU = torch.cuda.is_available()
    MODE = os.environ.get("SCOUT_MODE", "full" if GPU else "smoke")
    SMOKE = MODE == "smoke"
    WORKER = os.environ.get("SCOUT_WORKER")
    DEVICE = "cuda" if GPU else "cpu"
    AMP = torch.bfloat16 if (GPU and torch.cuda.is_bf16_supported()) else None
    if GPU:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if WORKER is not None:
        torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    DATA_DIR = Path(os.environ.get("SCOUT_DATA", "scout_faw_data")).resolve()
    OUT_DIR = Path(os.environ.get("SCOUT_OUT", "scout_maize_faw_outputs")).resolve()
    ADIR, FDIR, RDIR, LDIR, CDIR = (OUT_DIR / "analysis", OUT_DIR / "figures", OUT_DIR / "runs", OUT_DIR / "logs",
                                    OUT_DIR / "cache")
    for _d in (DATA_DIR, ADIR, FDIR, RDIR, LDIR, CDIR):
        _d.mkdir(parents=True, exist_ok=True)
    CFG = dict(
        figshare_article=28388018, figshare_file=52260368,          # IFR.zip: radiometric FLIR E8 originals (95 MB)
        n_per_class=20 if SMOKE else 0,
        folds=2 if SMOKE else 5, val_share=0.15, burst_gap_s=20,
        seeds=[7] if SMOKE else [7, 1007, 2007, 3007, 4007], day_seeds=[7] if SMOKE else [7, 1007, 2007],
        modalities=["colour", "thermal", "fusion"],
        scopes=["full", "leaf", "background"],
        workers=2 if SMOKE else 8,
        epochs=1 if SMOKE else 40, patience=10, batch=8 if SMOKE else 32, size=[256, 320],
        lr=3e-4, enc_mult=0.1, weight_decay=0.05, label_smoothing=0.05,
        colour_encoder="tiny" if SMOKE else "convnext_tiny.dinov3_lvd1689m",
        thermal_encoder="tiny" if SMOKE else "resnet18.a1_in1k", pretrained=not SMOKE,
        emissivity=0.95, local_sigma=8.0, ecc_iters=100, ecc_max_shift_px=15.0, ecc_max_scale=0.1,
        shortcut_auc=0.75, alpha=0.05, boot=300 if SMOKE else 3000, gpu_poll_s=5,
    )
    CFG.update(json.loads(os.environ.get("SCOUT_CFG", "{}")))
    _gpu = torch.cuda.get_device_name(0) if GPU else "none (CPU)"
    mo.vstack([mo.md(f"### Settings\nMode **{MODE}** on **{_gpu}**; results in `{OUT_DIR}`."),
               mo.ui.table(pd.DataFrame({"setting": list(CFG), "value": [str(v) for v in CFG.values()]}),
                           selection=None, page_size=8)])
    return ADIR, AMP, CDIR, CFG, DATA_DIR, DEVICE, FDIR, GPU, LDIR, MODE, OUT_DIR, RDIR, SMOKE, WORKER


@app.cell
def _(CDIR, CFG, DATA_DIR, Path, WORKER, cf, importlib, mo, multiprocessing, np, os, pd, requests, sys, time, zipfile):
    # ================================ data: download, decode the radiometric FLIR files on all CPU cores, cache ==========
    DECODER = r'''
import io, struct
import numpy as np, cv2
from PIL import Image

def flir_records(b):
    i, f = 2, b""
    while i < len(b) - 4 and b[i] == 0xFF:
        m = b[i + 1]
        if m == 0xDA:
            break
        L = struct.unpack(">H", b[i + 2:i + 4])[0]
        seg = b[i + 4:i + 2 + L]
        if m == 0xE1 and seg[:5] == b"FLIR\x00":
            f += seg[8:]
        i += 2 + L
    if f[:4] != b"FFF\x00":
        return None
    _v, off, n = struct.unpack(">III", f[20:32])
    rec = {}
    for k in range(n):
        typ, _s, _v2, _i, o, ln = struct.unpack(">HHIIII", f[off + 32 * k: off + 32 * k + 20])
        if typ:
            rec[typ] = f[o:o + ln]
    return rec

def decode(args):
    """FLIR E8 radiometric JPEG -> temperature (C), aligned colour crop, leaf mask, metadata."""
    name, b, H, W, E, iters, max_shift, max_scale = args
    rec = flir_records(b)
    if rec is None or not all(k in rec for k in (1, 14, 32, 42)):
        return {"name": name, "ok": False}
    raw = rec[1]
    a = np.array(Image.open(io.BytesIO(raw[32:]))).astype(np.uint16)
    if raw[32:36] == b"\x89PNG":
        a = (a >> 8) | ((a & 0xFF) << 8)
    ci = rec[32]
    f = lambda o: struct.unpack("<f", ci[o:o + 4])[0]
    R1, B, Fp, R2 = f(0x58), f(0x5c), f(0x60), f(0x30c)
    O = struct.unpack("<i", ci[0x308:0x30c])[0]
    e_cam, dist, t_refl, t_atm, rh = f(0x20), f(0x24), f(0x28), f(0x2c), f(0x3c)
    rr = R1 / (R2 * (np.exp(B / t_refl) - Fp)) - O
    ro = (a.astype(np.float64) - (1 - E) * rr) / E
    T = (B / np.log(R1 / (R2 * (ro + O)) + Fp) - 273.15).astype(np.float32)
    vis = np.array(Image.open(io.BytesIO(rec[14][32:])).convert("RGB"))
    pip = rec[42]
    r2i = struct.unpack("<f", pip[0:4])[0]
    ox, oy = struct.unpack("<hh", pip[4:8])
    vh, vw = vis.shape[:2]
    th, tw = T.shape
    cw, ch = vw / r2i, vh / r2i
    cx, cy = vw / 2 + r2i * ox, vh / 2 + r2i * oy          # offsets scaled by real2ir: best fit in the pilot check
    M = np.float32([[cw / tw, 0, cx - cw / 2], [0, ch / th, cy - ch / 2]])
    col = cv2.warpAffine(vis, M, (tw, th), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    def norm(x):
        x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 2.0)
        return (x - x.mean()) / (x.std() + 1e-6)
    cf_ = col.astype(np.float32) / (col.astype(np.float32).sum(-1, keepdims=True) + 1e-6)
    exg = 2 * cf_[..., 1] - cf_[..., 0] - cf_[..., 2]
    veg, cold = norm(exg), norm(-(T - np.median(T)))
    c0 = float(np.corrcoef(veg.ravel(), cold.ravel())[0, 1])
    refined, c1 = False, c0
    try:
        Wm = np.eye(2, 3, dtype=np.float32)
        _cc, Wm = cv2.findTransformECC(cold, veg, Wm, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5), None, 5)
        sc = np.sqrt(abs(np.linalg.det(Wm[:, :2])))
        if np.linalg.norm(Wm[:, 2]) <= max_shift and abs(sc - 1) <= max_scale:
            col2 = cv2.warpAffine(col, Wm, (tw, th), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
            cf2 = col2.astype(np.float32) / (col2.astype(np.float32).sum(-1, keepdims=True) + 1e-6)
            exg2 = 2 * cf2[..., 1] - cf2[..., 0] - cf2[..., 2]
            c1 = float(np.corrcoef(norm(exg2).ravel(), cold.ravel())[0, 1])
            if c1 > c0 + 0.005:
                col, exg, refined = col2, exg2, True
            else:
                c1 = c0
    except cv2.error:
        pass
    g = np.clip((exg + 0.5) * 255, 0, 255).astype(np.uint8)
    thr, mask = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask.mean() < 0.05 or mask.mean() > 0.95:
        mask = (exg > 0.05).astype(np.uint8)
    hsv = cv2.cvtColor(col, cv2.COLOR_RGB2HSV).astype(int)
    hue_leaf = (hsv[..., 0] >= 18) & (hsv[..., 0] <= 100) & ((hsv[..., 1] >= 20) | (hsv[..., 2] >= 170))
    mask = (mask.astype(bool) | hue_leaf).astype(np.uint8)    # colour-only rule: leaves green or cyan, soil purple
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    col = cv2.resize(col, (W, H), interpolation=cv2.INTER_AREA)
    T = cv2.resize(T, (W, H), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    ex = Image.open(io.BytesIO(b)).getexif()
    dt = ex.get_ifd(0x8769).get(36867) or ex.get(306) or ""
    leaf = mask.astype(bool)
    return {"name": name, "ok": True, "col": col, "temp": T.astype(np.float16), "mask": mask.astype(np.uint8),
            "meta": {"time": str(dt), "emissivity_camera": e_cam, "distance_m": dist, "t_reflected_C": t_refl - 273.15,
                     "t_atmosphere_C": t_atm - 273.15, "humidity": rh, "real2ir": r2i, "align_corr": c1,
                     "align_refined": refined, "leaf_share": float(leaf.mean()),
                     "mean_leaf_T": float(T[leaf].mean()) if leaf.any() else float("nan"),
                     "mean_background_T": float(T[~leaf].mean()) if (~leaf).any() else float("nan")}}
'''
    _mod = CDIR / "faw_decode.py"
    if not _mod.exists() or _mod.read_text() != DECODER:
        _mod.write_text(DECODER)
    if str(CDIR) not in sys.path:
        sys.path.insert(0, str(CDIR))
    os.environ["PYTHONPATH"] = str(CDIR) + os.pathsep + os.environ.get("PYTHONPATH", "")
    faw_decode = importlib.import_module("faw_decode")
    CACHE = CDIR / f"dataset_n{CFG['n_per_class']}.npz"

    def get_zip():
        zp = DATA_DIR / "IFR.zip"
        if zp.exists() and zipfile.is_zipfile(zp):
            return zp
        env = os.environ.get("SCOUT_FAW_ZIP", "")
        if env and Path(env).is_file():
            return Path(env)
        url = f"https://ndownloader.figshare.com/files/{CFG['figshare_file']}"
        for attempt in range(4):
            try:
                with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "research-notebook"}) as r:
                    r.raise_for_status()
                    with open(zp, "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                zipfile.ZipFile(zp).testzip()
                return zp
            except Exception as e:
                print(f"download attempt {attempt + 1} failed: {e!r}")
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("Figshare download failed; put IFR.zip in the data folder and run again")

    def build_cache():
        zp = get_zip()
        zf = zipfile.ZipFile(zp)
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".jpg") and "__MACOSX" not in n)
        cls = [1 if "/FAW" in n else 0 for n in names]
        if CFG["n_per_class"]:
            pick = []
            for c in (1, 0):
                idx = [i for i, k in enumerate(cls) if k == c]
                pick += idx[::max(1, len(idx) // CFG["n_per_class"])][:CFG["n_per_class"]]
            names = [names[i] for i in sorted(pick)]
        H, W = CFG["size"]
        jobs = [(n, zf.read(n), H, W, CFG["emissivity"], CFG["ecc_iters"], CFG["ecc_max_shift_px"], CFG["ecc_max_scale"])
                for n in names]
        t0 = time.time()
        try:                                                   # all CPU cores; the decoder lives in an importable module
            ctx = multiprocessing.get_context("fork" if os.name == "posix" else "spawn")
            with cf.ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2)), mp_context=ctx) as ex:
                out = list(ex.map(faw_decode.decode, jobs, chunksize=4))
            how = f"{os.cpu_count()} processes"
        except Exception as e:
            print("process pool unavailable, using threads:", repr(e)[:120])
            with cf.ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2))) as ex:
                out = list(ex.map(faw_decode.decode, jobs))
            how = "threads"
        ok = [o for o in out if o["ok"]]
        print(f"decoded {len(ok)}/{len(out)} radiometric files in {time.time() - t0:.1f} s with {how}")
        meta = pd.DataFrame([{"name": o["name"], "label": 1 if "/FAW" in o["name"] else 0} | o["meta"] for o in ok])
        np.savez_compressed(CACHE, col=np.stack([o["col"] for o in ok]), temp=np.stack([o["temp"] for o in ok]),
                            mask=np.stack([o["mask"] for o in ok]))
        meta.to_csv(CDIR / f"meta_n{CFG['n_per_class']}.csv", index=False)
        return [o["name"] for o in out if not o["ok"]]

    SKIPPED = []
    if not CACHE.exists():
        if WORKER is not None:
            raise RuntimeError("helper started before the cache was built")
        SKIPPED = build_cache()
    _z = np.load(CACHE)
    COL, TEMP, MASK = _z["col"], _z["temp"].astype(np.float32), _z["mask"]
    META = pd.read_csv(CDIR / f"meta_n{CFG['n_per_class']}.csv")
    META["dt"] = pd.to_datetime(META.time.str.replace(":", "-", n=2), errors="coerce")
    META["day"] = META.dt.dt.strftime("%Y-%m-%d")
    META["hour"] = META.dt.dt.hour + META.dt.dt.minute / 60
    LABEL = META.label.to_numpy()
    N = len(META)
    mo.md(f"**{N} pairs** ({int(LABEL.sum())} infested, {int((1 - LABEL).sum())} healthy); skipped without raw data: "
          f"{len(SKIPPED) if SKIPPED else 'see cache'}. Capture days by class: "
          + "; ".join(f"{'FAW' if c else 'healthy'} {dict(META[META.label == c].day.value_counts().sort_index())}"
                      for c in (1, 0)))
    return COL, LABEL, MASK, META, N, TEMP


@app.cell
def _(CFG, LABEL, META, N, np, pd):
    # ================================ capture bursts, grouped stratified folds, day-detector folds ======================
    def bursts(meta):
        g, gid, last = np.zeros(len(meta), int), -1, None
        order = meta.sort_values(["label", "dt"]).index
        prev_label = None
        for i in order:
            t, lab = meta.dt[i], meta.label[i]
            if last is None or lab != prev_label or pd.isna(t) or (t - last).total_seconds() > CFG["burst_gap_s"]:
                gid += 1
            g[i], last, prev_label = gid, t, lab
        return g

    GROUP = bursts(META)

    def grouped_folds(groups, labels, k, seed=0):
        """Assign whole groups to k folds, balancing the class counts (greedy, largest groups first)."""
        rng = np.random.default_rng(seed)
        ug = np.unique(groups)
        rng.shuffle(ug)
        info = sorted(((int((groups == g).sum()), g, int(labels[groups == g].sum())) for g in ug), reverse=True)
        load = np.zeros((k, 2))
        fold_of = {}
        for size, g, pos in info:
            neg = size - pos
            f = int(np.argmin(load[:, 0] + load[:, 1] + 0.5 * np.abs(load[:, 1] + pos - load[:, 0] - neg)))
            fold_of[g] = f
            load[f] += (neg, pos)
        return np.array([fold_of[g] for g in groups])

    FOLD = grouped_folds(GROUP, LABEL, CFG["folds"])
    _healthy = np.flatnonzero(LABEL == 0)
    _days = sorted(META.day[_healthy].dropna().unique())
    DAY_IDX = _healthy[META.day.to_numpy()[_healthy] != "nan"]
    DAY_LABEL = (META.day.to_numpy()[DAY_IDX] == (_days[-1] if _days else "")).astype(int)
    DAY_FOLD = grouped_folds(GROUP[DAY_IDX], DAY_LABEL, CFG["folds"], seed=1)
    print(f"{len(np.unique(GROUP))} capture bursts; fold sizes {np.bincount(FOLD).tolist()}; "
          f"day detector: {len(DAY_IDX)} healthy photos, days {_days}")
    return DAY_FOLD, DAY_IDX, DAY_LABEL, FOLD, GROUP


@app.cell
def _(AMP, CFG, DEVICE, F, contextlib, nn, timm, torch):
    # ================================ the SCOUT classifier: colour, thermal or gated fusion ===========================
    def autocast():
        return torch.autocast("cuda", dtype=AMP) if AMP is not None else contextlib.nullcontext()

    def _blk(cin, cout, s):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class SmallEnc(nn.Module):
        def __init__(self, cin, chs=(32, 64, 96, 128)):
            super().__init__()
            self.stem = nn.Sequential(_blk(cin, chs[0] // 2, 2), _blk(chs[0] // 2, chs[0], 2))
            self.l2, self.l3, self.l4 = _blk(chs[0], chs[1], 2), _blk(chs[1], chs[2], 2), _blk(chs[2], chs[3], 2)
            self.channels = list(chs)

        def forward(self, x):
            a = self.stem(x)
            b = self.l2(a)
            c = self.l3(b)
            return [a, b, c, self.l4(c)]

    class TimmEnc(nn.Module):
        def __init__(self, name, in_chans, pretrained):
            super().__init__()
            red = timm.create_model(name, pretrained=False, features_only=True).feature_info.reduction()
            idx = tuple(i for i, r in enumerate(red) if r in (4, 8, 16, 32))
            self.m = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=idx, in_chans=in_chans)
            self.channels = self.m.feature_info.channels()

        def forward(self, x):
            return self.m(x)

    class ScoutClassifier(nn.Module):
        """SCOUT encoders, per-scale projections and (for fusion) the per-point softmax gates of Equations 2-4, a
        feature-pyramid merge, then global pooling and a linear head with two outputs (healthy, infested)."""
        def __init__(self, modality, dims=(64, 96, 128, 192)):
            super().__init__()
            self.modality = modality
            self.enc = nn.ModuleDict()
            if modality in ("colour", "fusion"):
                self.enc["rgb"] = (SmallEnc(3) if CFG["colour_encoder"] == "tiny"
                                   else TimmEnc(CFG["colour_encoder"], 3, CFG["pretrained"]))
            if modality in ("thermal", "fusion"):
                self.enc["thermal"] = (SmallEnc(2) if CFG["thermal_encoder"] == "tiny"
                                       else TimmEnc(CFG["thermal_encoder"], 2, CFG["pretrained"]))
            self.layers = list(self.enc.keys())
            self.proj = nn.ModuleList([nn.ModuleDict({m: nn.Sequential(nn.Conv2d(self.enc[m].channels[l], dims[l], 1, bias=False),
                                                                        nn.BatchNorm2d(dims[l]), nn.ReLU(inplace=True))
                                                      for m in self.layers}) for l in range(4)])
            self.gate = nn.ModuleList([nn.ModuleDict({m: nn.Conv2d(dims[l], 1, 1) for m in self.layers}) for l in range(4)])
            self.lat = nn.ModuleList([nn.Conv2d(dims[l], dims[0], 1) for l in range(4)])
            self.smooth = _blk(dims[0], dims[0], 1)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dims[0] + dims[3], 2))

        def forward(self, rgb, th):
            src = {"rgb": rgb, "thermal": th}
            feats = {m: self.enc[m](src[m]) for m in self.layers}
            fused, gates = [], []
            for l in range(4):
                ref = feats[self.layers[0]][l].shape[-2:]
                ps, gl = [], []
                for m in self.layers:
                    f = feats[m][l]
                    if f.shape[-2:] != ref:
                        f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
                    p = self.proj[l][m](f)
                    ps.append(p)
                    gl.append(self.gate[l][m](p))
                if len(ps) == 1:
                    y, g = ps[0], None
                else:
                    g = torch.softmax(torch.cat(gl, 1), 1)
                    y = g[:, :1] * ps[0] + g[:, 1:2] * ps[1]
                fused.append(y)
                gates.append(g)
            p = self.lat[3](fused[3])
            for l in (2, 1, 0):
                p = F.interpolate(p, size=fused[l].shape[-2:], mode="bilinear", align_corners=False) + self.lat[l](fused[l])
            p = self.smooth(p)
            z = torch.cat([p.mean((2, 3)), fused[3].mean((2, 3))], 1)
            return self.head(z), gates

    def build(modality):
        return ScoutClassifier(modality).to(DEVICE).to(memory_format=torch.channels_last)

    return autocast, build


@app.cell
def _(CFG, COL, DEVICE, F, LABEL, MASK, TEMP, autocast, build, cv2, np, time, torch):
    # ================================ GPU-resident data and GPU augmentation; one training run ==========================
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def thermal_channels(temp):
        med = np.median(temp.reshape(len(temp), -1), axis=1)[:, None, None]
        rel = (temp - med) / 3.0
        loc = np.stack([t - cv2.GaussianBlur(t, (0, 0), CFG["local_sigma"]) for t in temp]) / 1.5
        return np.stack([rel, loc], 1).astype(np.float16)

    G_COL = torch.from_numpy(COL).permute(0, 3, 1, 2).contiguous().to(DEVICE)              # uint8, whole set on the GPU
    G_TH = torch.from_numpy(thermal_channels(TEMP)).to(DEVICE)                              # float16
    G_MASK = torch.from_numpy(MASK).unsqueeze(1).to(DEVICE)                                 # uint8
    G_Y = torch.from_numpy(LABEL.astype(np.int64)).to(DEVICE)

    def batch(idx, scope, train, gen):
        """Select, mask, normalise and (when training) augment a batch, entirely on the GPU."""
        rgb = G_COL[idx].float().div_(255)
        th = G_TH[idx].float()
        m = G_MASK[idx].float()
        if train:
            b = len(idx)
            s = torch.empty(b, device=DEVICE).uniform_(0.75, 1.0, generator=gen)
            fx = torch.where(torch.rand(b, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
            fy = torch.where(torch.rand(b, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
            tx = torch.empty(b, device=DEVICE).uniform_(-1, 1, generator=gen) * (1 - s)
            ty = torch.empty(b, device=DEVICE).uniform_(-1, 1, generator=gen) * (1 - s)
            theta = torch.zeros(b, 2, 3, device=DEVICE)
            theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = s * fx, s * fy, tx, ty
            grid = F.affine_grid(theta, list(rgb.shape), align_corners=False)
            rgb = F.grid_sample(rgb, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            th = F.grid_sample(th, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            m = F.grid_sample(m, grid, mode="nearest", padding_mode="reflection", align_corners=False)
            bri = torch.empty(b, 1, 1, 1, device=DEVICE).uniform_(0.85, 1.15, generator=gen)
            con = torch.empty(b, 1, 1, 1, device=DEVICE).uniform_(0.85, 1.15, generator=gen)
            mu = rgb.mean((1, 2, 3), keepdim=True)
            rgb = ((rgb - mu) * con + mu).mul_(bri).clamp_(0, 1)
            th = th + torch.empty(b, 2, 1, 1, device=DEVICE).uniform_(-0.05, 0.05, generator=gen)
        rgb = (rgb - MEAN) / STD
        if scope == "leaf":
            rgb, th = rgb * m, th * m
        elif scope == "background":
            rgb, th = rgb * (1 - m), th * (1 - m)
        return rgb.contiguous(memory_format=torch.channels_last), th.contiguous(memory_format=torch.channels_last)

    def auc(score, y):
        y = np.asarray(y)
        r = np.argsort(np.argsort(score, kind="mergesort"), kind="mergesort").astype(float) + 1
        n1, n0 = y.sum(), len(y) - y.sum()
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")

    @torch.no_grad()
    def predict(model, idx, scope, y=None):
        model.eval()
        out = []
        for k in range(0, len(idx), 128):
            rgb, th = batch(idx[k:k + 128], scope, False, None)
            with autocast():
                lg, _g = model(rgb, th)
            out.append(lg.float().softmax(1)[:, 1])
        return torch.cat(out).cpu().numpy()

    def train_run(modality, scope, tr, va, te, labels, seed):
        """AdamW (fused on GPU) + warm-up and cosine decay, label-smoothed cross-entropy, bf16; validation AUC picks the
        epoch; stop after `patience` epochs without a strict gain."""
        torch.manual_seed(seed)
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(seed)
        model = build(modality)
        y_all = torch.as_tensor(labels, device=DEVICE)
        pre = [p for n, p in model.named_parameters() if n.startswith("enc.") and ".m." in n]
        rest = [p for n, p in model.named_parameters() if not (n.startswith("enc.") and ".m." in n)]
        groups = [{"params": rest, "lr": CFG["lr"]}] + ([{"params": pre, "lr": CFG["lr"] * CFG["enc_mult"]}] if pre else [])
        opt = torch.optim.AdamW(groups, weight_decay=CFG["weight_decay"], fused=DEVICE == "cuda")
        bs = min(CFG["batch"], len(tr))
        steps = max(1, len(tr) // bs)
        total = CFG["epochs"] * steps
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.1)
        tr_t = torch.as_tensor(tr, device=DEVICE)
        best, best_state, since, hist, t0 = -1.0, None, 0, [], time.time()
        for ep in range(CFG["epochs"]):
            model.train()
            perm = tr_t[torch.randperm(len(tr_t), device=DEVICE, generator=gen)]
            for k in range(steps):
                idx = perm[k * bs:(k + 1) * bs]
                rgb, th = batch(G_INDEX[idx], scope, True, gen)
                with autocast():
                    lg, _g = model(rgb, th)
                    loss = F.cross_entropy(lg.float(), y_all[idx], label_smoothing=CFG["label_smoothing"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            v = auc(predict(model, G_INDEX[torch.as_tensor(va, device=DEVICE)], scope), labels[va])
            hist.append(v)
            if v > best or best_state is None:
                best, since = v, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                since += 1
                if since >= CFG["patience"]:
                    break
        model.load_state_dict(best_state)
        p = predict(model, G_INDEX[torch.as_tensor(te, device=DEVICE)], scope)
        fit = {"best_epoch": int(np.argmax(hist)) + 1, "epochs_run": len(hist), "val_auc": best,
               "train_s": round(time.time() - t0, 1)}
        del model, opt
        return p, fit

    G_INDEX = torch.arange(len(LABEL), device=DEVICE)                # identity map; tasks pass dataset indices
    return auc, train_run


@app.cell
def _(CFG, DATA_DIR, DAY_FOLD, DAY_IDX, DAY_LABEL, DEVICE, FOLD, GROUP, LABEL, LDIR, META, MODE, OUT_DIR, RDIR,
      WORKER, cf, json, mo, np, os, pd, subprocess, sys, threading, time, torch, traceback, train_run, Path):
    # ================================ the experiment: many helper processes on one GPU, claim files, GPU monitor ========
    def split(task, fold, seed):
        if task == "faw":
            idx, lab, fo, grp = np.arange(len(LABEL)), LABEL, FOLD, GROUP
        else:
            idx, lab, fo, grp = DAY_IDX, DAY_LABEL, DAY_FOLD, GROUP[DAY_IDX]
        te = np.flatnonzero(fo == fold)
        rest = np.flatnonzero(fo != fold)
        rng = np.random.default_rng(seed + 31 * fold)
        rg = np.unique(grp[rest])
        rng.shuffle(rg)
        va_g, cnt, target = set(), 0, CFG["val_share"] * len(rest)
        for g in rg:                                           # whole groups until the share is reached with both classes
            both = len(set(lab[rest][np.isin(grp[rest], list(va_g))])) == 2
            if (cnt >= target and both) or cnt >= 0.35 * len(rest):
                break
            va_g.add(g)
            cnt += int((grp[rest] == g).sum())
        va = rest[np.isin(grp[rest], list(va_g))]
        tr = rest[~np.isin(grp[rest], list(va_g))]
        if len(tr) < 2 or len(set(lab[va])) < 2:               # tiny data: fall back to a random image split
            perm = rng.permutation(rest)
            k = max(2, int(round(CFG["val_share"] * len(rest))))
            va, tr = perm[:k], perm[k:]
        return idx, lab, tr, va, te

    def job_list():
        jobs = []
        for sc in CFG["scopes"]:
            jobs += [("faw", sc, m, s, f) for m in CFG["modalities"] for s in CFG["seeds"] for f in range(CFG["folds"])]
            if sc == "full":
                jobs += [("day", sc, m, s, f) for m in CFG["modalities"] for s in CFG["day_seeds"] for f in range(CFG["folds"])]
        return jobs

    JOBS = job_list()

    def out_path(task, scope, modality, seed, fold):
        return RDIR / f"{task}_{scope}_{modality}_s{seed}_f{fold + 1}.json"

    WRITER = cf.ThreadPoolExecutor(max_workers=1)               # results are written while the GPU keeps training

    def write_async(path, rec):
        def _w():
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(rec, default=float))
            os.replace(tmp, path)
        return WRITER.submit(_w)

    def run_job(task, scope, modality, seed, fold):
        idx, lab, tr, va, te = split(task, fold, seed)
        p, fit = train_run(modality, scope, idx[tr], idx[va], idx[te], _labels_full(task), seed + 100 * fold)
        rows = [{"task": task, "scope": scope, "modality": modality, "seed": seed, "fold": fold + 1,
                 "image": int(i), "group": int(GROUP[i]), "label": int(lab[np.flatnonzero(idx == i)[0]]),
                 "prob": float(q)} for i, q in zip(idx[te], p)]
        return write_async(out_path(task, scope, modality, seed, fold),
                           {"rows": rows, "fit": {"task": task, "scope": scope, "modality": modality, "seed": seed,
                                                  "fold": fold + 1} | fit})

    def _labels_full(task):
        if task == "faw":
            return LABEL
        full = np.full(len(LABEL), -1)
        full[DAY_IDX] = DAY_LABEL
        return full

    def run_jobs(claim):
        pend = []
        for j in JOBS:
            if out_path(*j).exists():
                continue
            if claim:
                try:
                    os.close(os.open(str(out_path(*j).with_suffix(".claim")), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError:
                    continue
            try:
                print(f"{j[0]} {j[1]} {j[2]} seed {j[3]} fold {j[4] + 1}", flush=True)
                pend.append(run_job(*j))
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                traceback.print_exc()
                print("  failed; left out", flush=True)
        for fut in pend:
            fut.result()

    def find_self():
        cands = []
        if globals().get("__file__"):
            cands.append(Path(globals()["__file__"]))
        dirs = [Path.cwd()]
        try:
            if mo.notebook_dir():
                dirs.insert(0, Path(mo.notebook_dir()))
        except Exception:
            pass
        for d in dirs:
            cands += sorted(d.glob("*.py"))
        for c in cands:
            try:
                if c.is_file() and "SCOUT-NB10-MAIZE-FAW" in c.read_text(encoding="utf-8", errors="ignore"):
                    return c.resolve()
            except OSError:
                pass
        return None

    GPU_LOG = []

    def gpu_monitor(stop):
        while not stop.is_set():
            try:
                q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                u, mu, mt, pw = [float(x) for x in q.stdout.strip().splitlines()[0].split(",")]
                GPU_LOG.append({"t": round(time.time() - T0, 1), "util_pct": u, "mem_used_MB": mu, "mem_total_MB": mt,
                                "power_W": pw})
            except Exception:
                return
            stop.wait(CFG["gpu_poll_s"])

    def run_parallel():
        for c in RDIR.glob("*.claim"):
            c.unlink()
        todo = [j for j in JOBS if not out_path(*j).exists()]
        nb, nw = find_self(), min(CFG["workers"], len(todo))
        print(f"{len(JOBS) - len(todo)}/{len(JOBS)} runs already saved; {len(todo)} to train", flush=True)
        stop = threading.Event()
        mon = threading.Thread(target=gpu_monitor, args=(stop,), daemon=True)
        mon.start()
        if nw > 1 and nb is not None:
            threads = max(1, (os.cpu_count() or 4) // nw)
            procs = []
            for k in range(nw):
                env = dict(os.environ, SCOUT_WORKER=str(k), SCOUT_MODE=MODE, SCOUT_DATA=str(DATA_DIR),
                           SCOUT_OUT=str(OUT_DIR), SCOUT_CFG=json.dumps(CFG), OMP_NUM_THREADS=str(threads),
                           MKL_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
                log = open(LDIR / f"helper{k + 1}.log", "a", encoding="utf-8")
                procs.append((subprocess.Popen([sys.executable, str(nb)], env=env, stdout=log, stderr=subprocess.STDOUT,
                                               cwd=str(nb.parent)), log))
                time.sleep(1)
            print(f"{nw} helper processes started; logs in {LDIR.name}/", flush=True)
            last, t_last = -1, 0.0
            while any(p.poll() is None for p, _l in procs):
                time.sleep(10)
                done = sum(out_path(*j).exists() for j in JOBS)
                if done != last and time.time() - t_last > 60:
                    util = np.mean([g["util_pct"] for g in GPU_LOG[-12:]]) if GPU_LOG else float("nan")
                    rate = (done - (len(JOBS) - len(todo))) / max(time.time() - T0, 1)
                    eta = (len(JOBS) - done) / rate / 60 if rate > 0 else float("nan")
                    print(f"  {done}/{len(JOBS)} runs, {(time.time() - T0) / 60:.0f} min, about {eta:.0f} min left, "
                          f"GPU busy {util:.0f}% (last minute)", flush=True)
                    last, t_last = done, time.time()
            for k, (p, log) in enumerate(procs):
                log.close()
                if p.returncode != 0:
                    tail = (LDIR / f"helper{k + 1}.log").read_text(encoding="utf-8", errors="ignore").splitlines()[-12:]
                    print(f"helper {k + 1} stopped with code {p.returncode}:\n  " + "\n  ".join(tail))
        elif nw > 1:
            print("helper processes could not start; training here, one run at a time", flush=True)
        for c in RDIR.glob("*.claim"):
            c.unlink()
        run_jobs(claim=False)
        stop.set()
        mon.join(timeout=15)
        pd.DataFrame(GPU_LOG).to_csv(LDIR / "gpu_utilisation.csv", index=False)

    T0 = time.time()
    if WORKER is not None:
        run_jobs(claim=True)
        WRITER.shutdown(wait=True)
        sys.stdout.flush()
        os._exit(0)

    run_parallel()
    WRITER.shutdown(wait=True)
    _rows, _fits = [], []
    for _j in JOBS:
        _p = out_path(*_j)
        if _p.exists():
            _r = json.loads(_p.read_text())
            _rows += _r["rows"]
            _fits.append(_r["fit"])
    PRED, FIT = pd.DataFrame(_rows), pd.DataFrame(_fits)
    GPU_USE = pd.DataFrame(GPU_LOG)
    print(f"{len(FIT)}/{len(JOBS)} runs available; {(time.time() - T0) / 60:.1f} min")
    return FIT, GPU_USE, PRED


@app.cell
def _(ADIR, CFG, FIT, GPU_USE, GROUP, LABEL, LDIR, META, PRED, auc, json, mo, np, pd):
    # ================================ statistics: AUC with two-level bootstrap, the fixed tests, shortcut checks =========
    def weighted_auc(scores, y, w):
        """Mann-Whitney AUC with per-image weights; scores [n], y [n], w [B, n] -> [B]."""
        o = np.argsort(scores + 1e-9 * np.arange(len(scores)), kind="mergesort")   # softmax scores: ties are negligible
        yy, ww = y[o], w[:, o]
        neg_cum = np.cumsum(ww * (yy == 0), axis=1) - ww * (yy == 0)              # negatives scored below each image
        num = (neg_cum * ww * (yy == 1)).sum(1)
        pos, neg = (ww * (yy == 1)).sum(1), (ww * (yy == 0)).sum(1)
        return num / np.maximum(pos * neg, 1e-9)

    def table(pred, seeds):
        """Out-of-fold probabilities as [seed, image] for one task/scope/modality."""
        imgs = np.sort(pred.image.unique())
        P = np.full((len(seeds), len(imgs)), np.nan)
        pos = {im: k for k, im in enumerate(imgs)}
        for si, s in enumerate(seeds):
            sub = pred[pred.seed == s]
            P[si, [pos[i] for i in sub.image]] = sub.prob.to_numpy()
        lab = pred.drop_duplicates("image").set_index("image").label.reindex(imgs).to_numpy()
        return imgs, lab, P

    RNG = np.random.default_rng(11)

    def boot_weights(groups, n_seeds, B):
        ug, inv = np.unique(groups, return_inverse=True)
        wg = RNG.multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=B).astype(float)
        ws = RNG.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=B).astype(float)
        return wg[:, inv], ws

    def summarise(task, scope, modality, W=None):
        sub = PRED[(PRED.task == task) & (PRED.scope == scope) & (PRED.modality == modality)]
        if not len(sub):
            return None
        seeds = sorted(sub.seed.unique())
        imgs, lab, P = table(sub, seeds)
        if W is None or W[0].shape[1] != len(imgs) or W[1].shape[1] != len(seeds):
            W = boot_weights(GROUP[imgs], len(seeds), CFG["boot"])
        wi, ws = W
        per_seed = np.stack([weighted_auc(np.nan_to_num(P[si], nan=0.5), lab, wi) for si in range(len(seeds))], 1)
        draws = (per_seed * ws).sum(1) / ws.sum(1)
        point = float(np.mean([auc(np.nan_to_num(P[si], nan=0.5), lab) for si in range(len(seeds))]))
        return {"task": task, "scope": scope, "modality": modality, "AUC": point,
                "95% low": float(np.percentile(draws, 2.5)), "95% high": float(np.percentile(draws, 97.5)),
                "accuracy": float(np.mean([((P[si] > 0.5) == lab).mean() for si in range(len(seeds))])),
                "_draws": draws, "_imgs": imgs}

    def analyse():
        res, draws = [], {}
        for task in ("faw", "day"):
            for scope in CFG["scopes"]:
                sub = PRED[(PRED.task == task) & (PRED.scope == scope)]
                if not len(sub):
                    continue
                seeds = sorted(sub.seed.unique())
                imgs = np.sort(sub.image.unique())
                W = boot_weights(GROUP[imgs], len(seeds), CFG["boot"])                # same draws for every modality: paired
                for m in CFG["modalities"]:
                    r = summarise(task, scope, m, W)
                    if r:
                        draws[(task, scope, m)] = r.pop("_draws")
                        r.pop("_imgs")
                        res.append(r)
        RES = pd.DataFrame(res)

        def diff(a, b):
            if a not in draws or b not in draws:
                return None
            d = draws[a] - draws[b]
            ra = RES[(RES.task == a[0]) & (RES.scope == a[1]) & (RES.modality == a[2])].AUC.iloc[0]
            rb = RES[(RES.task == b[0]) & (RES.scope == b[1]) & (RES.modality == b[2])].AUC.iloc[0]
            return {"comparison": f"{a[2]} minus {b[2]} ({a[0]}, {a[1]})", "AUC difference": float(ra - rb),
                    "95% low": float(np.percentile(d, 2.5)), "95% high": float(np.percentile(d, 97.5)),
                    "one-sided p": float((d <= 0).mean())}

        DIFF = pd.DataFrame([x for x in (diff(("faw", s, "fusion"), ("faw", s, "colour")) for s in CFG["scopes"]) if x] +
                            [x for x in (diff(("faw", s, "thermal"), ("faw", s, "colour")) for s in CFG["scopes"]) if x])

        # metadata baselines (grouped by the same folds): capture hour, camera settings, mean absolute temperatures
        def logreg_oof(X, y, folds, lam=1.0):
            s = np.full(len(y), np.nan)
            for f in np.unique(folds):
                te, tr = folds == f, folds != f
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
                Z = np.c_[np.ones(tr.sum()), (X[tr] - mu) / sd]
                w = np.zeros(Z.shape[1])
                L = lam * np.diag(np.r_[0, np.ones(Z.shape[1] - 1)])
                for _i in range(50):
                    p = 1 / (1 + np.exp(-Z @ w))
                    step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + L, Z.T @ (p - y[tr]) + L @ w)
                    w -= step
                    if np.abs(step).max() < 1e-8:
                        break
                s[te] = 1 / (1 + np.exp(-(np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ w)))
            return s

        from_folds = PRED[(PRED.task == "faw")].drop_duplicates("image").set_index("image").fold
        fo = from_folds.reindex(range(len(LABEL))).fillna(1).to_numpy()
        feats = {"capture hour": ["hour"], "camera settings (emissivity, reflected and air temperature, humidity, distance)":
                 ["emissivity_camera", "t_reflected_C", "t_atmosphere_C", "humidity", "distance_m"],
                 "mean absolute leaf temperature": ["mean_leaf_T"], "mean absolute background temperature": ["mean_background_T"],
                 "leaf share of the photo": ["leaf_share"]}
        meta_rows = []
        for name, cols in feats.items():
            X = META[cols].astype(float).fillna(META[cols].astype(float).median()).to_numpy()
            if np.all(X.std(0) < 1e-9):
                meta_rows.append({"baseline": name, "AUC": float("nan"), "note": "constant across photos"})
                continue
            meta_rows.append({"baseline": name, "AUC": auc(logreg_oof(X, LABEL.astype(float), fo), LABEL), "note": ""})
        METAB = pd.DataFrame(meta_rows)

        # the fixed tests
        def get(task, scope, m):
            r = RES[(RES.task == task) & (RES.scope == scope) & (RES.modality == m)]
            return r.iloc[0] if len(r) else None

        VERDICT = {}
        th = get("faw", "full", "thermal")
        if th is not None:
            VERDICT["thermal_signal"] = {"AUC": th.AUC, "95%": [th["95% low"], th["95% high"]], "shown": bool(th["95% low"] > 0.5)}
        dg = DIFF[DIFF.comparison == "fusion minus colour (faw, full)"]
        if len(dg):
            r = dg.iloc[0]
            VERDICT["thermal_gain"] = {"AUC difference": r["AUC difference"], "95%": [r["95% low"], r["95% high"]],
                                       "shown": bool(r["95% low"] > 0)}
        VERDICT["shortcut"] = {}
        for m in CFG["modalities"]:
            d, bkg = get("day", "full", m), get("faw", "background", m)
            dh = None if d is None else float(d["95% high"])
            bh = None if bkg is None else float(bkg["95% high"])
            ok = dh is not None and bh is not None and dh < CFG["shortcut_auc"] and bh < CFG["shortcut_auc"]
            VERDICT["shortcut"][m] = {"day detector AUC": None if d is None else float(d.AUC), "day 95% high": dh,
                                      "background-only AUC": None if bkg is None else float(bkg.AUC),
                                      "background 95% high": bh,
                                      "FAW result interpretable as pest detection": bool(ok)}
        VERDICT["metadata_baselines"] = {r["baseline"]: r["AUC"] for r in METAB.to_dict("records")}
        if len(GPU_USE):
            busy = GPU_USE[GPU_USE.util_pct > 0]
            VERDICT["gpu"] = {"mean_util_pct": float(GPU_USE.util_pct.mean()), "median_util_pct": float(GPU_USE.util_pct.median()),
                              "mean_util_pct_when_busy": float(busy.util_pct.mean()) if len(busy) else 0.0,
                              "peak_mem_GB": float(GPU_USE.mem_used_MB.max() / 1024), "samples": int(len(GPU_USE))}
        FITSUM_ = FIT.groupby(["task", "scope", "modality"])[["best_epoch", "epochs_run", "val_auc", "train_s"]].mean().reset_index() if len(FIT) else pd.DataFrame()
        return RES, DIFF, METAB, VERDICT, FITSUM_

    RES, DIFF, METAB, VERDICT, FITSUM = analyse()
    for _n, _d in [("auc_by_task_scope_modality", RES), ("differences", DIFF), ("metadata_baselines", METAB),
                   ("fit_summary", FITSUM), ("out_of_fold_predictions", PRED), ("photo_metadata", META)]:
        _d.to_csv(ADIR / f"{_n}.csv", index=False)
    (ADIR / "verdict.json").write_text(json.dumps(VERDICT, indent=2, default=float))
    mo.vstack([mo.md("## Results: AUC (area under the ROC curve; 0.5 = chance, 1 = perfect)"),
               mo.ui.table(RES.round(3), selection=None), mo.md("**Differences** (paired two-level bootstrap)"),
               mo.ui.table(DIFF.round(4), selection=None), mo.md("**Metadata baselines** (grouped folds)"),
               mo.ui.table(METAB.round(3), selection=None)])
    return DIFF, METAB, RES, VERDICT


@app.cell
def _(COL, CFG, FDIR, GPU_USE, LABEL, MASK, META, RES, TEMP, mo, np, plt):
    # ================================ figures ================================
    def figs():
        made = []
        ex = [int(np.flatnonzero(LABEL == c)[k]) for c in (1, 0) for k in (0, len(np.flatnonzero(LABEL == c)) // 2)]
        fig, ax = plt.subplots(len(ex), 4, figsize=(9.5, 1.9 * len(ex)))
        for r, i in enumerate(ex):
            t = TEMP[i]
            ax[r, 0].imshow(COL[i]); ax[r, 0].set_title(f"{'infested' if LABEL[i] else 'healthy'} {META.day[i]}", fontsize=8)
            im = ax[r, 1].imshow(t - np.median(t), cmap="inferno"); ax[r, 1].set_title("temperature minus median (°C)", fontsize=8)
            fig.colorbar(im, ax=ax[r, 1], fraction=0.03)
            ax[r, 2].imshow(MASK[i], cmap="gray"); ax[r, 2].set_title("leaf mask (from colour)", fontsize=8)
            ov = COL[i].copy()
            import cv2 as _c
            e = _c.Canny(((t - t.min()) / (np.ptp(t) + 1e-6) * 255).astype(np.uint8), 40, 100) > 0
            ov[e] = (255, 0, 255)
            ax[r, 3].imshow(ov); ax[r, 3].set_title("thermal edges on colour (alignment)", fontsize=8)
            for a in ax[r]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(FDIR / "fig_examples_alignment.png", dpi=130)
        plt.close(fig)
        made.append("fig_examples_alignment.png")
        if len(RES):
            cols = {"colour": "#257de0", "thermal": "#f47230", "fusion": "#00b894"}
            panels = [("faw", "full", "FAW vs healthy, full photo"), ("faw", "leaf", "FAW vs healthy, leaf pixels"),
                      ("faw", "background", "FAW vs healthy, background only"), ("day", "full", "Day detector (healthy 9 vs 11 Nov)")]
            fig, ax = plt.subplots(1, len(panels), figsize=(11, 2.6), sharey=True)
            for k, (task, scope, title) in enumerate(panels):
                sub = RES[(RES.task == task) & (RES.scope == scope)]
                for j, m in enumerate(CFG["modalities"]):
                    r = sub[sub.modality == m]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    ax[k].bar(j, r.AUC, color=cols[m], width=0.6)
                    ax[k].plot([j, j], [r["95% low"], r["95% high"]], color="#191919", lw=1.2)
                    ax[k].text(j, r["95% high"] + 0.02, f"{r.AUC:.2f}", ha="center", fontsize=7.5)
                ax[k].axhline(0.5, color="#666666", lw=0.8, ls=(0, (3, 2)))
                ax[k].axhline(CFG["shortcut_auc"], color="#bbbbbb", lw=0.8)
                ax[k].set_xticks(range(3), CFG["modalities"], fontsize=8)
                ax[k].set_ylim(0.3, 1.08)
                ax[k].set_title(title, fontsize=8.5, loc="left")
                ax[k].spines[["top", "right"]].set_visible(False)
            ax[0].set_ylabel("AUC (95% interval)")
            fig.tight_layout()
            fig.savefig(FDIR / "fig_auc.png", dpi=170)
            plt.close(fig)
            made.append("fig_auc.png")
        if len(GPU_USE):
            fig, ax = plt.subplots(figsize=(7, 2.2))
            ax.plot(GPU_USE.t / 60, GPU_USE.util_pct, color="#257de0", lw=1)
            ax.set_xlabel("minutes"); ax.set_ylabel("GPU busy (%)"); ax.set_ylim(0, 105)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(FDIR / "fig_gpu_utilisation.png", dpi=150)
            plt.close(fig)
            made.append("fig_gpu_utilisation.png")
        return made

    _figs = figs()
    mo.vstack([mo.md("## Figures")] + [mo.image(str(FDIR / p)) for p in _figs])
    return


@app.cell
def _(ADIR, CFG, DIFF, METAB, RES, VERDICT, mo):
    # ================================ findings ================================
    def findings():
        out = []
        for task, scope in (("faw", "full"), ("faw", "leaf"), ("faw", "background"), ("day", "full")):
            sub = RES[(RES.task == task) & (RES.scope == scope)]
            if len(sub):
                out.append(f"[{'FAW' if task == 'faw' else 'day detector'}, {scope}] " + "; ".join(
                    f"{r['modality']} AUC {r['AUC']:.3f} ({r['95% low']:.3f} to {r['95% high']:.3f})" for r in sub.to_dict("records")))
        t = VERDICT.get("thermal_signal")
        if t:
            out.append(f"[Thermal signal] thermal-only AUC {t['AUC']:.3f}, 95% {t['95%'][0]:.3f} to {t['95%'][1]:.3f}: "
                       + ("above chance." if t["shown"] else "not shown above chance."))
        g = VERDICT.get("thermal_gain")
        if g:
            out.append(f"[Thermal gain] fusion minus colour {g['AUC difference']:+.3f}, 95% {g['95%'][0]:+.3f} to "
                       f"{g['95%'][1]:+.3f}: " + ("gain shown." if g["shown"] else "no gain shown."))
        for m, v in VERDICT.get("shortcut", {}).items():
            fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
            out.append(f"[Shortcut check, {m}] day detector AUC {fmt(v['day detector AUC'])}, background-only AUC "
                       f"{fmt(v['background-only AUC'])}: " + ("FAW result interpretable as pest detection."
                                                         if v["FAW result interpretable as pest detection"]
                                                         else f"confounded (an upper bound reaches {CFG['shortcut_auc']}); "
                                                              "cannot be attributed to the insect."))
        for r in METAB.to_dict("records"):
            out.append(f"[Metadata baseline] {r['baseline']}: AUC {r['AUC']:.3f}" if r["AUC"] == r["AUC"]
                       else f"[Metadata baseline] {r['baseline']}: {r['note']}")
        gp = VERDICT.get("gpu")
        if gp:
            out.append(f"[GPU] mean utilisation {gp['mean_util_pct']:.0f}% over {gp['samples']} samples "
                       f"({gp['mean_util_pct_when_busy']:.0f}% while busy), peak memory {gp['peak_mem_GB']:.1f} GB.")
        return out

    FINDINGS = findings()
    (ADIR / "findings.md").write_text("# Findings, notebook 10 (maize fall armyworm)\n\n" +
                                      "\n".join(f"- {s}" for s in FINDINGS) + "\n", encoding="utf-8")
    mo.md("## Findings\n\n" + "\n".join(f"- {s}" for s in FINDINGS))
    return (FINDINGS,)


@app.cell
def _(ADIR, CFG, DEVICE, FINDINGS, MODE, OUT_DIR, Path, T_START, VERDICT, json, mo, platform, time, timm, torch,
      zipfile):
    # ================================ results zip + download ================================
    def write_run_info():
        info = {"notebook": "10_maize_faw_thermal", "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                "minutes_total": round((time.time() - T_START) / 60, 1), "mode": MODE, "device": DEVICE,
                "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
                "python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                "marimo": mo.__version__, "config": CFG, "verdict": VERDICT, "findings": FINDINGS}
        (ADIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    def results_zip():
        zp = OUT_DIR.parent / f"scout_results_maize_faw_{time.strftime('%Y%m%d-%H%M')}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if (p.is_file() and p.suffix not in {".pt", ".claim", ".npz"} and ".tmp" not in p.name
                        and p.name != "faw_decode.py"):
                    z.write(p, Path("scout_maize_faw_outputs") / p.relative_to(OUT_DIR))
        return zp

    write_run_info()
    RESULTS_ZIP = results_zip()
    mo.vstack([mo.md(f"## Download results\n`{RESULTS_ZIP.name}` ({RESULTS_ZIP.stat().st_size / 1e6:.1f} MB): "
                     "out-of-fold predictions, verdicts, tables, figures, helper logs and the GPU utilisation log. "
                     "Press the button once; then on the PC run `python 08_Code_Notebooks/tools/fetch_results.py`."),
               mo.download(data=RESULTS_ZIP.read_bytes(), filename=RESULTS_ZIP.name, mimetype="application/zip",
                           label="Download results (zip)")])
    return (RESULTS_ZIP,)


if __name__ == "__main__":
    app.run()
