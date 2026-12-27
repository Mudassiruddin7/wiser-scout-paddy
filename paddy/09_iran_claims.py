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
"""SCOUT-NB09-CLAIMS. Second round on the Iran visible-thermal rice set (Mendeley 9xg52j8tmw) after notebook 08.

Claim 1: colour-only SCOUT is equivalent (within 0.02 weed IoU) to SCOUT-Fusion once the fusion model gets
scene-relative temperature instead of absolute temperature (the cause of the one broken run in notebook 08).
Claim 2: a thermal gain, tested with three new fixes aimed at the weed signal (Holm), plus a bound: if no fix gains,
is every fusion design's gain below 0.02 (one-sided 95% upper bound)? 6 variants x 5 seeds x 5 folds = 150 training
runs, trained 4 at a time on one GPU by helper processes; finished runs are saved, so "Run all" resumes.

molab:     open the notebook, choose "Run all" once (about 1 to 1.5 hours on an RTX PRO 6000).
terminal:  python 09_iran_claims.py   (SCOUT_MODE=smoke for a quick CPU check; SCOUT_CFG='{"workers": 1}' etc.)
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
    import time
    import traceback
    import zipfile
    import contextlib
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
    from PIL import Image
    import timm
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    T_START = time.time()
    return (F, Image, Path, T_START, contextlib, cv2, io, json, mo, nn, np, os, pd, platform, plt, requests,
            subprocess, sys, time, timm, torch, traceback, zipfile)


@app.cell
def _(mo):
    mo.md(r"""
    # SCOUT, second round: the two claims

    Notebook 08 left two open points. **Claim 1** (colour-only is as good as SCOUT-Fusion) failed only because one of
    fifteen fusion runs broke down on the coldest photos: that model reads absolute temperature, and fold 5's photos
    are 3 to 8 °C colder than the photos it trained on. **Claim 2** (thermal gives a measurable gain) found no gain from
    five fixes. A plant-level check on the laptop then showed why: thermal alone separates weed from rice plants well
    (AUC 0.85), but once the colour model's call and the leaf width are known, thermal adds almost nothing (+0.001).

    This round fixes the tests **before** the run:

    | Claim | Test | Shown when |
    |---|---|---|
    | **H1** colour-only (C0) is equivalent to SCOUT-Fusion with scene-relative temperature (F0R) | F0R − C0, weed IoU | the 90% interval lies inside ±0.02 |
    | **H2** a new fix gives a measurable thermal gain | G1, G2, G3 − C0 | Holm-adjusted one-sided p < 0.05 over the three fixes and 95% interval above 0 |
    | **H2-bound** no fusion design gains 0.02 or more | F0, F0R, G1, G2, G3 − C0 | every one-sided 95% upper bound is below +0.02 |

    | Key | Model |
    |---|---|
    | C0 | SCOUT network, colour only (DINOv3 ConvNeXt-Tiny encoder) |
    | F0R | published SCOUT-Fusion design, but the thermal input is only temperature relative to the photo's median |
    | G1 | F0R plus a local temperature-contrast channel (each pixel minus its blurred surroundings): weeds read warmer than nearby plants |
    | G2 | G1 plus an extra thermal-only output head during training, so the thermal encoder must learn weed cues itself |
    | G3 | G2 plus the notebook 08 fixes: no camera dropout, ImageNet-pretrained thermal encoder, thermal in the edge path, label-free per-pair alignment |
    | F0 | SCOUT-Fusion as published (relative and absolute temperature), to measure how often it breaks |

    Each variant: 5 seeds × 5 folds (folds and validation photos as in notebooks 07 and 08). Intervals resample photo
    groups (overlapping pairs kept together) **and** seeds. Also reported: how many runs of each variant break down
    (more than six times as many weed pixels as there are); F0 tested with the whole scene made 6 °C and 3 °C colder or
    3 °C warmer; and the plant-level information test, now inside the notebook.

    One change to the training recipe of notebooks 07 and 08: the validation score that picks the best epoch is now
    computed with the network in evaluation mode. Before, its BatchNorm layers stayed in training mode during
    validation, so the validation photos slightly shifted the layer statistics. Every variant here uses the same recipe,
    so the comparisons stay fair.

    Training runs four at a time in helper processes on the same GPU (about 1 to 1.5 hours in all). If the helpers
    cannot start, the notebook trains one run at a time instead (about 2.5 hours).
    """)
    return


@app.cell
def _(Path, json, mo, os, pd, torch):
    GPU = torch.cuda.is_available()
    MODE = os.environ.get("SCOUT_MODE", "full" if GPU else "smoke")
    SMOKE = MODE == "smoke"
    WORKER = os.environ.get("SCOUT_WORKER")             # set only inside the helper processes this notebook starts
    DEVICE = "cuda" if GPU else "cpu"
    AMP = torch.bfloat16 if (GPU and torch.cuda.is_bf16_supported()) else None
    if GPU:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    if WORKER is not None:
        torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    DATA_DIR = Path(os.environ.get("SCOUT_DATA", "scout_iran_data")).resolve()
    OUT_DIR = Path(os.environ.get("SCOUT_OUT", "scout_iran_claims_outputs")).resolve()
    ADIR, FDIR, RDIR, MDIR, LDIR = (OUT_DIR / "analysis", OUT_DIR / "figures", OUT_DIR / "runs", OUT_DIR / "maps",
                                    OUT_DIR / "logs")
    for _d in (DATA_DIR, ADIR, FDIR, RDIR, MDIR, LDIR, OUT_DIR / "alignment"):
        _d.mkdir(parents=True, exist_ok=True)
    CFG = dict(
        mendeley_id="9xg52j8tmw", mendeley_version=3,
        n_images=12 if SMOKE else 0,
        folds=2 if SMOKE else 5, val_images=2 if SMOKE else 12,
        seeds=[7, 1007] if SMOKE else [7, 1007, 2007, 3007, 4007],
        # run order = priority: the H1 pair first
        variants=["C0", "F0R", "G1", "G2", "G3", "F0"],
        workers=2 if SMOKE else 4,
        epochs=1 if SMOKE else 60, patience=20, batch=4 if SMOKE else 8, crop=256 if SMOKE else 384,
        lr=3e-4, enc_mult=0.1, thermal_drop=0.25, aux_weight=0.3, local_sigma=12.0,
        scout_encoder="tiny" if SMOKE else "convnext_tiny.dinov3_lvd1689m",
        thermal_pretrained_name="resnet18.a1_in1k", thermal_pretrained=not SMOKE,
        ransac_px=15.0, ecc_iters=200, ecc_max_shift_px=20.0, ecc_max_scale=0.1,
        stress_offsets=[-6.0, -3.0, 3.0],
        plant_min_share=0.2, spray_min_px=20, spray_weed_share=0.3, failure_ratio=6.0,
        overlap_groups=[[2, 3], [10, 11], [17, 19], [38, 39]],
        equivalence_margin=0.02, alpha=0.05, practical_gain=0.02,
        boot=500 if SMOKE else 4000,
    )
    CFG.update(json.loads(os.environ.get("SCOUT_CFG", "{}")))
    _gpu = torch.cuda.get_device_name(0) if GPU else "none (CPU)"
    mo.vstack([mo.md(f"### Settings\nMode **{MODE}** on **{_gpu}**; results in `{OUT_DIR}`. Smoke mode (CPU) uses 12 "
                     "images, small models and 1 epoch only to test the code."),
               mo.ui.table(pd.DataFrame({"setting": list(CFG), "value": [str(v) for v in CFG.values()]}), selection=None,
                           page_size=8)])
    return ADIR, AMP, CFG, DATA_DIR, DEVICE, FDIR, LDIR, MDIR, MODE, OUT_DIR, RDIR, WORKER


@app.cell
def _(CFG, DATA_DIR, Image, Path, mo, np, os, requests, time, zipfile, cv2):
    # ================================ data: download (or local zip), labels, thermal decoding ================================
    def find_root():
        hits = sorted(DATA_DIR.rglob("visible_1.png"))
        return hits[0].parent.parent if hits else None

    def safe_extract(zp):
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if not (DATA_DIR / n).resolve().is_relative_to(DATA_DIR):
                    raise RuntimeError(f"unsafe path in zip: {n}")
            z.extractall(DATA_DIR)

    def local_zips():
        try:
            nb = Path(mo.notebook_dir())
        except Exception:
            nb = Path.cwd()
        env = os.environ.get("SCOUT_IRAN_ZIP", "")
        cands = [Path(env)] if env else []
        for d in (DATA_DIR, nb, nb / "data", nb.parent):
            cands += sorted(d.glob("Visible-thermal*.zip")) + sorted(d.glob("9xg52j8tmw*.zip"))
        return [c for c in cands if c.is_file()]

    def download():
        url = f"https://data.mendeley.com/public-api/zip/{CFG['mendeley_id']}/download/{CFG['mendeley_version']}"
        zp = DATA_DIR / f"{CFG['mendeley_id']}.zip"
        for attempt in range(4):
            try:
                with requests.get(url, stream=True, timeout=120, allow_redirects=True) as r:
                    r.raise_for_status()
                    with open(zp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                zipfile.ZipFile(zp).testzip()
                return zp
            except Exception as e:
                print(f"download attempt {attempt + 1} failed: {e!r}")
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("Mendeley download failed 4 times; put the dataset zip next to the notebook and run again")

    ROOT = find_root()
    if ROOT is None:
        _z = local_zips()
        safe_extract(_z[0] if _z else download())
        ROOT = find_root()
        for _inner in DATA_DIR.rglob("*.zip"):
            if ROOT is None:
                safe_extract(_inner)
                ROOT = find_root()
    assert ROOT is not None, "dataset not found"

    IDS = sorted(int(p.stem.split("_")[-1]) for p in (ROOT / "visible").glob("visible_*.png"))
    if CFG["n_images"]:
        IDS = IDS[:CFG["n_images"]]
    N = len(IDS)

    def read(folder, i, mode=None):
        im = Image.open(ROOT / folder / f"{folder}_{i}.png")
        return np.array(im.convert(mode) if mode else im)

    def gt_classes(folder, i):
        g = read(folder, i, "RGB").astype(np.int16)
        y = np.zeros(g.shape[:2], np.uint8)
        y[(g[..., 1] > 127) & (g[..., 0] < 128)] = 1     # green = rice (inferred reading)
        y[(g[..., 0] > 127) & (g[..., 1] < 128)] = 2     # red = weed
        return y

    def tags(i):
        im = Image.open(ROOT / "termal" / f"termal_{i}.png")
        try:
            lo, hi = (float(v) for v in str(im.info.get("Comment", "")).strip().split("_"))
        except ValueError:
            lo, hi = 30.0, 40.0
        return np.array(im.convert("RGB")), lo, hi

    def decode_hue(rgb, lo, hi):
        h = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL)[..., 0].astype(np.float32)
        h = np.where(h > 213, 0, h)
        return (lo + np.clip((170.7 - h) / 170.7, 0, 1) * (hi - lo)).astype(np.float32)

    RGB = np.stack([read("visible", i, "RGB") for i in IDS])
    H, W = RGB.shape[1:3]
    TEMP = np.stack([decode_hue(*tags(i)) for i in IDS])            # thermal view, degrees C
    Y_V = np.stack([gt_classes("Ground_truth_visible", i) for i in IDS])
    Y_T = np.stack([gt_classes("Ground_truth_termal", i) for i in IDS])
    LAB_V = np.stack([read("label_visible", i) for i in IDS])
    LAB_T = np.stack([read("label_termal", i) for i in IDS])
    mo.md(f"**Loaded {N} pairs** of {W} × {H} pixels.")
    return H, IDS, LAB_T, LAB_V, N, RGB, TEMP, W, Y_T, Y_V


@app.cell
def _(CFG, H, LAB_T, LAB_V, N, RGB, TEMP, W, cv2, np):
    # ================================ alignment and thermal input channels ================================
    def plant_pairs(n):
        s, d = [], []
        lv, lt = LAB_V[n], LAB_T[n]
        for k in np.intersect1d(np.unique(lv), np.unique(lt)):
            if k == 0:
                continue
            yv, xv = np.nonzero(lv == k)
            yt, xt = np.nonzero(lt == k)
            s.append((xt.mean(), yt.mean()))
            d.append((xv.mean(), yv.mean()))
        return np.float32(s).reshape(-1, 2), np.float32(d).reshape(-1, 2)

    PAIRS = [plant_pairs(n) for n in range(N)]

    def calibrate(idx):
        """Fixed homography thermal -> colour from the numbered plants of the training photos (RANSAC)."""
        s = np.concatenate([PAIRS[n][0] for n in idx])
        d = np.concatenate([PAIRS[n][1] for n in idx])
        if len(s) < 8:
            return np.eye(3)
        M, _inl = cv2.findHomography(s, d, cv2.RANSAC, CFG["ransac_px"])
        return M if M is not None else np.eye(3)

    def _norm(a):
        a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 2.0)
        return ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)

    _rgbf = RGB.astype(np.float32)
    _chrom = _rgbf / (_rgbf.sum(-1, keepdims=True) + 1e-6)
    VEG = np.stack([_norm(2 * c[..., 1] - c[..., 0] - c[..., 2]) for c in _chrom])
    COLD = np.stack([_norm(-(t - np.median(t))) for t in TEMP])

    def _ecc(template, moving):
        Wm = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, CFG["ecc_iters"], 1e-5)
        try:
            _cc, Wm = cv2.findTransformECC(template, moving, Wm, cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            return None
        sc = np.sqrt(abs(np.linalg.det(Wm[:, :2])))
        if np.linalg.norm(Wm[:, 2]) > CFG["ecc_max_shift_px"] or abs(sc - 1) > CFG["ecc_max_scale"]:
            return None
        return np.vstack([Wm, [0, 0, 1]]).astype(np.float64)

    def _corr(a, b):
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    def refine_label_free(n, M0):
        """From the images alone: ECC between colour greenness and thermal coldness, started from the fold's fixed
        homography; kept only if the correlation rises and the change stays small."""
        moving = cv2.warpPerspective(COLD[n], M0, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Wm = _ecc(VEG[n], moving)
        if Wm is None:
            return M0, False
        after = cv2.warpPerspective(moving, Wm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
        if _corr(VEG[n], after) <= _corr(VEG[n], moving) + 0.005:
            return M0, False
        return np.linalg.inv(Wm) @ M0, True

    def warp_temp(temp, mats):
        return np.stack([cv2.warpPerspective(temp[n], mats[n], (W, H), flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REPLICATE) for n in range(N)])

    TH_CH = {"abs": 2, "rel": 1, "rel_local": 2}

    def thermal_channels(temp, kind):
        """abs = published input: (T - photo median) / 3 and (T - 35) / 5. rel = only the first. rel_local = the first
        plus local contrast (T minus its Gaussian-blurred surroundings, sigma local_sigma px) / 1.5."""
        temp = temp.astype(np.float32)
        med = np.median(temp.reshape(len(temp), -1), axis=1)[:, None, None]
        ch = [(temp - med) / 3.0]
        if kind == "abs":
            ch.append((temp - 35.0) / 5.0)
        elif kind == "rel_local":
            ch.append(np.stack([t - cv2.GaussianBlur(t, (0, 0), CFG["local_sigma"]) for t in temp]) / 1.5)
        return np.stack(ch, 1).astype(np.float16)

    return TH_CH, calibrate, refine_label_free, thermal_channels, warp_temp


@app.cell
def _(AMP, CFG, DEVICE, F, H, W, contextlib, nn, time, timm, torch):
    # ================================ model ================================
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def autocast():
        return torch.autocast("cuda", dtype=AMP) if AMP is not None else contextlib.nullcontext()

    def _blk(cin, cout, s):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class SmallEnc(nn.Module):
        def __init__(self, cin, chs=(32, 64, 128, 256)):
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
        def __init__(self, name, in_chans=3, pretrained=True):
            super().__init__()
            red = timm.create_model(name, pretrained=False, features_only=True).feature_info.reduction()
            idx = tuple(i for i, r in enumerate(red) if r in (4, 8, 16, 32))
            self.m = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=idx, in_chans=in_chans)
            self.channels = self.m.feature_info.channels()

        def forward(self, x):
            return self.m(x)

    class ScoutFusion(nn.Module):
        """SCOUT-Fusion of notebooks 07 and 08 (per-scale gates, FPN decoder, half-size edge path) with switches:
        use_thermal; th_ch (thermal input channels); thermal_encoder 'small' (random start) or 'pretrained'
        (ResNet-18, ImageNet); thermal_edge (thermal also in the edge path); aux_thermal (extra thermal-only head,
        training only)."""
        def __init__(self, n_out, encoder, use_thermal=True, th_ch=2, thermal_encoder="small", thermal_edge=False,
                     aux_thermal=False, enc_pretrained=True, dims=(64, 96, 128, 192)):
            super().__init__()
            self.th_ch = th_ch
            self.thermal_edge = use_thermal and thermal_edge
            self.enc = nn.ModuleDict({"rgb": SmallEnc(3) if encoder == "tiny" else TimmEnc(encoder, 3, enc_pretrained)})
            if use_thermal:
                self.enc["thermal"] = (TimmEnc(CFG["thermal_pretrained_name"], th_ch, CFG["thermal_pretrained"])
                                       if thermal_encoder == "pretrained" else SmallEnc(th_ch, chs=(32, 64, 96, 128)))
            self.layers = list(self.enc.keys())
            self.proj = nn.ModuleList([nn.ModuleDict({m: nn.Sequential(nn.Conv2d(self.enc[m].channels[l], dims[l], 1, bias=False),
                                                                        nn.BatchNorm2d(dims[l]), nn.ReLU(inplace=True))
                                                      for m in self.layers}) for l in range(4)])
            self.gate = nn.ModuleList([nn.ModuleDict({m: nn.Conv2d(dims[l], 1, 1) for m in self.layers}) for l in range(4)])
            self.lat = nn.ModuleList([nn.Conv2d(dims[l], dims[0], 1) for l in range(4)])
            self.smooth = _blk(dims[0], dims[0], 1)
            self.detail = nn.Sequential(_blk(4 if self.thermal_edge else 3, 32, 2), _blk(32, 32, 1))
            self.head = nn.Sequential(_blk(dims[0] + 32, 48, 1), nn.Conv2d(48, n_out, 1))
            self.aux = (nn.Sequential(_blk(self.enc["thermal"].channels[0], 32, 1), nn.Conv2d(32, n_out, 1))
                        if use_thermal and aux_thermal else None)

        def forward(self, rgb, thermal, present):
            flag = {"rgb": present[:, 0], "thermal": present[:, 1]}
            src = {"rgb": rgb, "thermal": thermal}
            feats = {m: self.enc[m](src[m]) for m in self.layers}
            fused, gates = [], []
            for l in range(4):
                ref = feats["rgb"][l].shape[-2:]
                ps, gl = [], []
                for m in self.layers:
                    f = feats[m][l]
                    if f.shape[-2:] != ref:
                        f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
                    w = flag[m].view(-1, 1, 1, 1)
                    p = self.proj[l][m](f) * w
                    ps.append(p)
                    gl.append(self.gate[l][m](p) + torch.log(w.clamp_min(1e-4)))
                if len(ps) == 1:
                    y, g = ps[0], None
                else:
                    g = torch.softmax(torch.cat(gl, 1), 1)
                    y = sum(g[:, k:k + 1] * ps[k] for k in range(len(ps)))
                fused.append(y)
                gates.append(g)
            p = self.lat[3](fused[3])
            for l in (2, 1, 0):
                p = F.interpolate(p, size=fused[l].shape[-2:], mode="bilinear", align_corners=False) + self.lat[l](fused[l])
            p = self.smooth(p)
            dx = torch.cat([rgb, thermal[:, :1] * flag["thermal"].view(-1, 1, 1, 1)], 1) if self.thermal_edge else rgb
            d = self.detail(dx)
            p = torch.cat([F.interpolate(p, size=d.shape[-2:], mode="bilinear", align_corners=False), d], 1)
            logits = F.interpolate(self.head(p), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            aux = None
            if self.aux is not None and self.training:
                aux = F.interpolate(self.aux(feats["thermal"][0]), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            return {"logits": logits, "gates": gates, "aux": aux}

    def n_params(m):
        return sum(p.numel() for n_, p in m.named_parameters() if not n_.startswith("aux.")) / 1e6

    @torch.no_grad()
    def latency_ms(model, runs=20):
        model.eval().to(DEVICE)
        ph, pw = -(-H // 32) * 32, -(-W // 32) * 32
        x = (torch.zeros(1, 3, ph, pw, device=DEVICE), torch.zeros(1, model.th_ch, ph, pw, device=DEVICE),
             torch.ones(1, 2, device=DEVICE))
        for _w in range(3):
            with autocast():
                model(*x)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _r in range(runs):
            with autocast():
                model(*x)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / runs * 1000

    return MEAN, STD, ScoutFusion, autocast, latency_ms, n_params


@app.cell
def _(CFG, DEVICE, F, H, MEAN, STD, W, autocast, cv2, np, time, torch):
    # ================================ training and scoring (recipe of notebooks 07 and 08) ================================
    def tensors(D, idx, rng=None, crop=None, aug=False, drop=0.0):
        idx = np.asarray(idx)
        rgb = torch.from_numpy(np.ascontiguousarray(D["rgb"][idx])).permute(0, 3, 1, 2).float().div_(255)
        th = torch.from_numpy(np.ascontiguousarray(D["th"][idx]).astype(np.float32))
        y = torch.from_numpy(np.ascontiguousarray(D["y"][idx]).astype(np.int64))
        if crop:
            ys = rng.integers(0, H - crop + 1, len(idx))
            xs = rng.integers(0, W - crop + 1, len(idx))
            rgb = torch.stack([rgb[k, :, ys[k]:ys[k] + crop, xs[k]:xs[k] + crop] for k in range(len(idx))])
            th = torch.stack([th[k, :, ys[k]:ys[k] + crop, xs[k]:xs[k] + crop] for k in range(len(idx))])
            y = torch.stack([y[k, ys[k]:ys[k] + crop, xs[k]:xs[k] + crop] for k in range(len(idx))])
        if aug:
            for k in range(len(idx)):
                if rng.random() < 0.5:
                    rgb[k], th[k], y[k] = rgb[k].flip(-1), th[k].flip(-1), y[k].flip(-1)
                if rng.random() < 0.5:
                    rgb[k], th[k], y[k] = rgb[k].flip(-2), th[k].flip(-2), y[k].flip(-2)
            b_ = torch.empty(len(idx), 1, 1, 1).uniform_(0.85, 1.15)
            c_ = torch.empty(len(idx), 1, 1, 1).uniform_(0.85, 1.15)
            m_ = rgb.mean((1, 2, 3), keepdim=True)
            rgb = (((rgb - m_) * c_ + m_) * b_).clamp_(0, 1)
            th = th + torch.empty(len(idx), th.shape[1], 1, 1).uniform_(-0.1, 0.1)
        pr = torch.ones(len(idx), 2)
        if drop:
            pr[:, 1] = (torch.rand(len(idx)) > drop).float()
        rgb = (rgb.to(DEVICE, non_blocking=True) - MEAN) / STD
        return rgb, th.to(DEVICE), pr.to(DEVICE), y.to(DEVICE)

    def class_weights(D, idx):
        f = np.bincount(D["y"][idx].ravel(), minlength=3).astype(np.float64)
        f = f / f.sum()
        return torch.tensor(np.clip((f.max() / np.maximum(f, 1e-6)) ** 0.5, 1, 6), dtype=torch.float32, device=DEVICE)

    def dice_loss(logits, y):
        p = logits.softmax(1)[:, 1:]
        t = F.one_hot(y, 3).permute(0, 3, 1, 2)[:, 1:].float()
        inter = (p * t).sum((0, 2, 3))
        return (1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)).mean()

    @torch.no_grad()
    def predict(model, D, n, present=(1.0, 1.0), abs_shift=0.0):
        """abs_shift is added to the absolute-temperature channel (channel 1 of the 'abs' input): a whole-scene
        temperature change of 5 * abs_shift degrees C. The relative channel does not change with it."""
        rgb, th, _pr, _y = tensors(D, [n])
        if abs_shift:
            th[:, 1] += abs_shift
        ph, pw = -(-H // 32) * 32 - H, -(-W // 32) * 32 - W
        rgb = F.pad(rgb, (0, pw, 0, ph), mode="reflect")
        th = F.pad(th, (0, pw, 0, ph), mode="reflect")
        pr = torch.tensor([present], device=DEVICE, dtype=torch.float32)
        if present[1] == 0:
            th = torch.zeros_like(th)
        with autocast():
            out = model(rgb, th, pr)
        pred = out["logits"].float()[0, :, :H, :W].argmax(0).cpu().numpy().astype(np.uint8)
        g0 = out["gates"][0] if out["gates"] else None
        gate = g0[0, 1, :-(-H // 4), :-(-W // 4)].float().cpu().numpy() if g0 is not None and g0.shape[1] > 1 else None
        return pred, gate

    def confusion(pred, y):
        return np.bincount(y.astype(np.int64).ravel() * 3 + pred.astype(np.int64).ravel(), minlength=9).reshape(3, 3)

    def iou_from(cm):
        cm = np.asarray(cm, np.float64)
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        return tp / np.maximum(cm.sum(-2) + cm.sum(-1) - tp, 1)

    def plant_calls(lab, y, pred):
        out = []
        for k in np.unique(lab):
            if k == 0:
                continue
            m = lab == k
            gy = np.bincount(y[m], minlength=3)
            if gy[1] + gy[2] == 0:
                continue
            pc = np.bincount(pred[m], minlength=3)
            call = 0 if pc[1] + pc[2] < CFG["plant_min_share"] * m.sum() else (1 if pc[1] >= pc[2] else 2)
            out.append((1 if gy[1] >= gy[2] else 2, call))
        return np.array(out).reshape(-1, 2)

    def spray(pred, y, lab):
        """Every 8-connected predicted-weed patch of >= spray_min_px pixels is sprayed. Hit: >= spray_weed_share true
        weed; otherwise a rice false target if rice outweighs background, else a background false target. A numbered
        weed plant is reached if >= 20% of its area is sprayed."""
        k, comp, stats, _c = cv2.connectedComponentsWithStats((pred == 2).astype(np.uint8), connectivity=8)
        sprayed = np.zeros(pred.shape, bool)
        hit = rice = bg = 0
        for c in range(1, k):
            if stats[c, cv2.CC_STAT_AREA] < CFG["spray_min_px"]:
                continue
            m = comp == c
            sprayed |= m
            yy = np.bincount(y[m], minlength=3)
            if yy[2] >= CFG["spray_weed_share"] * m.sum():
                hit += 1
            elif yy[1] >= yy[0]:
                rice += 1
            else:
                bg += 1
        reached = total = 0
        for p in np.unique(lab):
            if p == 0:
                continue
            m = lab == p
            gy = np.bincount(y[m], minlength=3)
            if gy[2] > gy[1]:
                total += 1
                reached += int(sprayed[m].mean() >= 0.2)
        return {"patches": hit + rice + bg, "hits": hit, "rice_false": rice, "background_false": bg,
                "weed_plants": total, "weed_plants_reached": reached}

    def score_set(model, D, idx):
        cm = sum(confusion(predict(model, D, n)[0], D["y"][n]) for n in idx)
        i = iou_from(cm)
        return (i[1] + i[2]) / 2

    def train(model, D, tr, va, seed, drop=0.0, log=print):
        """AdamW + one-cycle, weighted cross-entropy + Dice (plus the thermal-only head's loss, weight aux_weight, when
        the model has one); validation plant mIoU picks the epoch; stop after `patience` epochs without a new best."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model.to(DEVICE)
        bs = max(2, min(CFG["batch"], len(tr)))
        steps = max(1, (2 * len(tr)) // bs)
        pre = [p for n, p in model.named_parameters() if n.startswith("enc.rgb.m.")]
        rest = [p for n, p in model.named_parameters() if not n.startswith("enc.rgb.m.")]
        groups = [{"params": rest, "lr": CFG["lr"]}] + ([{"params": pre, "lr": CFG["lr"] * CFG["enc_mult"]}] if pre else [])
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                    total_steps=CFG["epochs"] * steps, pct_start=0.2)
        cw = class_weights(D, tr)
        chk = np.sort(np.random.default_rng(seed + 1).permutation(tr)[:8])
        best, best_state, hist, since, t0 = -1.0, None, [], 0, time.time()
        for ep in range(CFG["epochs"]):
            model.train()
            order = np.concatenate([rng.permutation(tr), rng.permutation(tr)])
            tot = 0.0
            for k in range(steps):
                rgb, th, pr, y = tensors(D, order[k * bs:(k + 1) * bs], rng, CFG["crop"], True, drop)
                with autocast():
                    out = model(rgb, th, pr)
                    lg = out["logits"].float()
                    loss = F.cross_entropy(lg, y, weight=cw) + dice_loss(lg, y)
                    if out.get("aux") is not None:
                        la = out["aux"].float()
                        loss = loss + CFG["aux_weight"] * (F.cross_entropy(la, y, weight=cw) + dice_loss(la, y))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item()
            model.eval()
            v = score_set(model, D, va)
            t = score_set(model, D, chk)
            hist.append({"epoch": ep + 1, "train_loss": tot / steps, "train_score": t, "val_score": v})
            if v > best or best_state is None:
                best, since = v, 0
                best_state = {k: v_.detach().cpu().clone() for k, v_ in model.state_dict().items()}
            else:
                since += 1
                if since >= CFG["patience"]:
                    break
        model.load_state_dict(best_state)
        b = max(hist, key=lambda h: h["val_score"])
        model.fit = {"best_epoch": b["epoch"], "epochs_run": len(hist), "train_score": b["train_score"],
                     "val_score": b["val_score"], "gap": b["train_score"] - b["val_score"],
                     "train_s": round(time.time() - t0, 1)}
        log(f"    best epoch {b['epoch']}/{len(hist)}, val plant mIoU {b['val_score']:.3f} ({time.time() - t0:.0f}s)")
        return model.eval()

    return confusion, iou_from, plant_calls, predict, spray, train


@app.cell
def _(CFG, DEVICE, IDS, LAB_V, LDIR, MDIR, MODE, N, OUT_DIR, RDIR, RGB, ADIR, DATA_DIR, ScoutFusion, TEMP, TH_CH,
      WORKER, Y_V, calibrate, confusion, json, mo, np, os, pd, plant_calls, predict, refine_label_free, spray,
      subprocess, sys, thermal_channels, time, torch, traceback, train, warp_temp, Path):
    # ================================ the experiment: 150 runs, trained by helper processes, saved run by run ================
    # key: (description, alignment, camera dropout, model options, thermal input)
    SPECS = {
        "C0": ("colour only", "fixed", 0.0, dict(use_thermal=False), "rel"),
        "F0R": ("published design, scene-relative temperature only", "fixed", CFG["thermal_drop"], dict(), "rel"),
        "G1": ("F0R + local temperature contrast", "fixed", CFG["thermal_drop"], dict(), "rel_local"),
        "G2": ("G1 + thermal-only training head", "fixed", CFG["thermal_drop"], dict(aux_thermal=True), "rel_local"),
        "G3": ("G2 + no dropout, pretrained thermal encoder, thermal edge path, label-free alignment", "label_free", 0.0,
               dict(aux_thermal=True, thermal_encoder="pretrained", thermal_edge=True), "rel_local"),
        "F0": ("SCOUT-Fusion as published (relative + absolute temperature)", "fixed", CFG["thermal_drop"], dict(), "abs"),
    }

    def build(key):
        return ScoutFusion(3, CFG["scout_encoder"], th_ch=TH_CH[SPECS[key][4]], **SPECS[key][3])

    folds = np.array_split(np.arange(N), CFG["folds"])
    fold_cache = {}

    def fold_setup(f):
        """Training/validation split and alignments of fold f; the alignments are cached on disk for the helpers."""
        if f in fold_cache:
            return fold_cache[f]
        te = folds[f]
        rest = np.setdiff1d(np.arange(N), te)
        step = max(1, len(rest) // CFG["val_images"])
        va = rest[::step][:CFG["val_images"]]
        tr = np.setdiff1d(rest, va)
        cache = OUT_DIR / "alignment" / f"fold{f + 1}_n{N}.npz"
        if cache.exists():
            z = np.load(cache)
            M0, lf, ok = z["M0"], z["lf"], z["ok"]
        else:
            M0 = calibrate(rest)
            res = [refine_label_free(n, M0) for n in range(N)]
            lf, ok = np.stack([m for m, _o in res]), np.array([o for _m, o in res])
            tmp = cache.with_name(cache.stem + f".tmp{os.getpid()}.npz")
            np.savez(tmp, M0=M0, lf=lf, ok=ok)
            os.replace(tmp, cache)
        fold_cache[f] = {"te": te, "va": va, "tr": tr, "M0": M0, "pairs_refined": int(ok.sum()),
                         "mats": {"fixed": [M0] * N, "label_free": list(lf)}}
        return fold_cache[f]

    def data_for(fs, mode, kind):
        return {"rgb": RGB, "th": thermal_channels(warp_temp(TEMP, fs["mats"][mode]), kind), "y": Y_V, "lab": LAB_V}

    def evaluate(key, m, D, fs, f, seed):
        rows, gates, maps = [], [], {}
        tests = [("", (1.0, 1.0), 0.0)]
        if key in ("F0", "F0R", "G3"):
            tests.append(("-off", (1.0, 0.0), 0.0))
        if key == "F0":
            tests += [(f"@{o:+g}C", (1.0, 1.0), o / 5.0) for o in CFG["stress_offsets"]]
        for suf, present, shift in tests:
            for n in fs["te"]:
                n = int(n)
                pred, gate = predict(m, D, n, present, shift)
                cm = confusion(pred, D["y"][n])
                a = plant_calls(D["lab"][n], D["y"][n], pred)
                rows.append({"variant": key + suf, "seed": seed, "fold": f + 1, "photo": IDS[n],
                             **{f"cm{i}{j}": int(cm[i, j]) for i in range(3) for j in range(3)},
                             "weed_plants": int((a[:, 0] == 2).sum()),
                             "weed_plants_as_weed": int(((a[:, 0] == 2) & (a[:, 1] == 2)).sum()),
                             "rice_plants": int((a[:, 0] == 1).sum()),
                             "rice_plants_as_weed": int(((a[:, 0] == 1) & (a[:, 1] == 2)).sum())}
                            | {f"spray_{k}": v for k, v in spray(pred, D["y"][n], D["lab"][n]).items()})
                if gate is not None and not suf:
                    import cv2 as _cv2
                    ys = _cv2.resize(Y_V[n], (gate.shape[1], gate.shape[0]), interpolation=_cv2.INTER_NEAREST)
                    gates.append({"variant": key, "seed": seed, "photo": IDS[n],
                                  **{f"gate_{c}": float(gate[ys == i].mean()) if (ys == i).any() else None
                                     for i, c in enumerate(("water", "rice", "weed"))}})
                if not suf:
                    maps[str(IDS[n])] = pred
        return rows, gates, maps

    JOBS = [(k, s, f) for k in CFG["variants"] for s in CFG["seeds"] for f in range(len(folds))]

    def out_path(key, seed, f):
        return RDIR / f"{key}_s{seed}_f{f + 1}.json"

    def run_job(key, seed, f):
        fs = fold_setup(f)
        _desc, mode, drop, _o, kind = SPECS[key]
        D = data_for(fs, mode, kind)
        torch.manual_seed(seed + 100 * f)                 # same starting weights whichever process builds the model
        m = train(build(key), D, fs["tr"], fs["va"], seed + 100 * f, drop)
        rows, gates, maps = evaluate(key, m, D, fs, f, seed)
        np.savez_compressed(MDIR / f"{key}_s{seed}_f{f + 1}.npz", **maps)
        if f == 0 and seed == CFG["seeds"][0] and key in ("C0", "F0R"):
            torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "spec": SPECS[key], "config": CFG},
                       OUT_DIR / f"{key}_fold1_seed{seed}.pt")
        rec = {"rows": rows, "gates": gates,
               "fit": {"variant": key, "seed": seed, "fold": f + 1, "pairs_refined": fs["pairs_refined"]} | m.fit}
        tmp = out_path(key, seed, f).with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(rec, default=float))
        os.replace(tmp, out_path(key, seed, f))
        del m
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    def run_jobs(claim):
        """Train every job without a result. claim=True (helpers): take a job only by creating its .claim file first,
        so two processes never train the same run."""
        for key, seed, f in JOBS:
            if out_path(key, seed, f).exists():
                continue
            if claim:
                try:
                    os.close(os.open(RDIR / f"{key}_s{seed}_f{f + 1}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError:
                    continue
            try:
                print(f"{key} ({SPECS[key][0]}) seed {seed} fold {f + 1}", flush=True)
                run_job(key, seed, f)
            except Exception:
                traceback.print_exc()
                print(f"  {key} seed {seed} fold {f + 1} failed; left out", flush=True)

    def find_self():
        """This notebook's file, which the helpers run as a script."""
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
                if c.is_file() and "SCOUT-NB09-CLAIMS" in c.read_text(encoding="utf-8", errors="ignore"):
                    return c.resolve()
            except OSError:
                pass
        return None

    def run_parallel():
        t0 = time.time()
        for c in RDIR.glob("*.claim"):
            c.unlink()
        for f in range(len(folds)):
            fold_setup(f)
        todo = [j for j in JOBS if not out_path(*j).exists()]
        nb = find_self()
        nw = min(CFG["workers"], len(todo))
        print(f"{len(JOBS) - len(todo)}/{len(JOBS)} runs already saved; {len(todo)} to train", flush=True)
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
                time.sleep(2)
            print(f"{nw} helper processes started from {nb.name}; their logs are in {LDIR.name}/", flush=True)
            last, t_last = -1, 0.0
            while any(p.poll() is None for p, _l in procs):
                time.sleep(15)
                done = sum(out_path(*j).exists() for j in JOBS)
                if done != last and time.time() - t_last > 60:
                    new = done - (len(JOBS) - len(todo))
                    rate = new / max(time.time() - t0, 1)
                    eta = (len(JOBS) - done) / rate / 60 if rate > 0 else float("nan")
                    print(f"  {done}/{len(JOBS)} runs done, {(time.time() - t0) / 60:.0f} min so far, "
                          f"about {eta:.0f} min left", flush=True)
                    last, t_last = done, time.time()
            for k, (p, log) in enumerate(procs):
                log.close()
                if p.returncode != 0:
                    tail = (LDIR / f"helper{k + 1}.log").read_text(encoding="utf-8", errors="ignore").splitlines()[-15:]
                    print(f"helper {k + 1} stopped with code {p.returncode}; last lines of its log:\n  " + "\n  ".join(tail))
        elif nw > 1:
            print("helper processes could not start (notebook file not found); training one run at a time", flush=True)
        for c in RDIR.glob("*.claim"):
            c.unlink()
        run_jobs(claim=False)                               # anything still missing, here in this process
        print(f"{sum(out_path(*j).exists() for j in JOBS)}/{len(JOBS)} runs available "
              f"({(time.time() - t0) / 60:.1f} min this session)", flush=True)

    if WORKER is not None:                                  # helper process: train, then leave before the analysis
        run_jobs(claim=True)
        sys.stdout.flush()
        os._exit(0)

    run_parallel()
    _rows, _gates, _fits = [], [], []
    for _j in JOBS:
        _p = out_path(*_j)
        if _p.exists():
            _r = json.loads(_p.read_text())
            _rows += _r["rows"]
            _gates += _r["gates"]
            _fits.append(_r["fit"])
    PHOTO, GATES, FIT = pd.DataFrame(_rows), pd.DataFrame(_gates), pd.DataFrame(_fits)
    PHOTO.to_csv(ADIR / "per_photo_results.csv", index=False)
    GATES.to_csv(ADIR / "thermal_gate_by_class.csv", index=False)
    FIT.to_csv(ADIR / "fit_check.csv", index=False)
    pd.DataFrame([{"fold": f + 1, "photo": IDS[n], "role": "test" if n in folds[f] else
                   "validation" if n in fold_setup(f)["va"] else "train"} for f in range(len(folds)) for n in range(N)]
                 ).to_csv(ADIR / "fold_and_validation_assignment.csv", index=False)
    (ADIR / "variants.json").write_text(json.dumps({k: [v[0], v[1], v[2], v[3], v[4]] for k, v in SPECS.items()}, indent=2))
    return FIT, GATES, PHOTO, SPECS, build, folds


@app.cell
def _(ADIR, CFG, FIT, GATES, IDS, PHOTO, SPECS, build, iou_from, json, latency_ms, mo, n_params, np, pd, torch):
    # ================================ statistics: two-level grouped bootstrap and the pre-registered verdicts ================
    def analyse():
        cm_cols = [f"cm{i}{j}" for i in range(3) for j in range(3)]
        group_of = {p: p for p in IDS}
        for g in CFG["overlap_groups"]:
            for p in g:
                if p in group_of:
                    group_of[p] = g[0]
        photos = sorted(PHOTO.photo.unique())
        groups = sorted({group_of[p] for p in photos})
        gsel = [[i for i, p in enumerate(photos) if group_of[p] == g] for g in groups]
        seeds = CFG["seeds"]
        variants = list(PHOTO.variant.unique())

        def tensor(v, exclude=()):
            """[seed, group, 3, 3] confusion sums for variant v; exclude = (seed, fold) runs to leave out."""
            out = np.zeros((len(seeds), len(groups), 3, 3))
            t = PHOTO[PHOTO.variant == v]
            for si, s in enumerate(seeds):
                ts = t[(t.seed == s) & ~t.fold.isin([f for s_, f in exclude if s_ == s])]
                ts = ts.groupby("photo")[cm_cols].sum().reindex(photos).fillna(0).to_numpy().reshape(-1, 3, 3)
                for gi, idx in enumerate(gsel):
                    out[si, gi] = ts[idx].sum(0)
            return out

        rng = np.random.default_rng(11)
        WG = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=CFG["boot"]).astype(np.float64)
        WS = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=CFG["boot"]).astype(np.float64)

        def draws(T):
            c = np.einsum("bs,bg,sgij->bij", WS, WG, T)
            c1 = np.einsum("bg,sgij->bij", WG, T)
            return iou_from(c)[:, 2], iou_from(c1)[:, 2]

        T = {v: tensor(v) for v in variants}
        D_ = {v: draws(T[v]) for v in variants}

        def diff(a, b, Ta=None, Tb=None):
            Ta, Tb = (T[a], T[b]) if Ta is None else (Ta, Tb)
            (da2, da1), (db2, db1) = (D_[a], D_[b]) if Ta is T.get(a) and Tb is T.get(b) else (draws(Ta), draws(Tb))
            d2, d1 = da2 - db2, da1 - db1
            return {"comparison": f"{a} minus {b}",
                    "weed IoU difference": float(iou_from(Ta.sum((0, 1)))[2] - iou_from(Tb.sum((0, 1)))[2]),
                    "95% low": np.percentile(d2, 2.5), "95% high": np.percentile(d2, 97.5),
                    "90% low": np.percentile(d2, 5), "90% high": np.percentile(d2, 95),
                    "95% low, photos only": np.percentile(d1, 2.5), "95% high, photos only": np.percentile(d1, 97.5),
                    "one-sided p (gain)": float((d2 <= 0).mean())}

        # per-run breakdown check: predicted weed pixels / true weed pixels over the run's test photos
        P = PHOTO.assign(pred_weed=PHOTO.cm02 + PHOTO.cm12 + PHOTO.cm22, true_weed=PHOTO.cm20 + PHOTO.cm21 + PHOTO.cm22)
        runs = P.groupby(["variant", "seed", "fold"])[["pred_weed", "true_weed"]].sum().reset_index()
        runs["weed_ratio"] = runs.pred_weed / runs.true_weed.clip(lower=1)
        runs["weed IoU"] = [iou_from(P[(P.variant == r.variant) & (P.seed == r.seed) & (P.fold == r.fold)][cm_cols]
                                     .sum().to_numpy().reshape(3, 3))[2] for r in runs.itertuples()]
        runs["broken"] = runs.weed_ratio > CFG["failure_ratio"]
        fails = runs.groupby("variant").agg(runs=("broken", "size"), broken=("broken", "sum"),
                                            max_weed_ratio=("weed_ratio", "max"),
                                            lowest_run_weed_IoU=("weed IoU", "min")).reset_index()

        rows = []
        for v in variants:
            iou = iou_from(T[v].sum((0, 1)))
            seed_w = [iou_from(T[v][si].sum(0))[2] for si in range(len(seeds))]
            sub = PHOTO[PHOTO.variant == v]
            base = v.split("-")[0].split("@")[0]
            extra = "" if v == base else (", thermal off at test" if v.endswith("-off") else f", scene {v.split('@')[1]}")
            rows.append({"variant": v, "description": SPECS[base][0] + extra, "rice IoU": iou[1], "weed IoU": iou[2],
                         "mIoU": iou.mean(), "weed IoU sd over seeds": float(np.std(seed_w)),
                         "weed plants as weed": sub.weed_plants_as_weed.sum() / max(sub.weed_plants.sum(), 1),
                         "rice plants as weed": sub.rice_plants_as_weed.sum() / max(sub.rice_plants.sum(), 1),
                         "spray patch precision": sub.spray_hits.sum() / max(sub.spray_patches.sum(), 1),
                         "rice false targets per photo": sub.spray_rice_false.sum() / max(len(sub), 1),
                         "weed plants reached by spray": sub.spray_weed_plants_reached.sum() / max(sub.spray_weed_plants.sum(), 1)})
        res = pd.DataFrame(rows)
        cost = []
        for k in SPECS:
            try:
                m = build(k)
                cost.append({"variant": k, "params_M": n_params(m), "ms_per_image": latency_ms(m)})
                del m
            except Exception as e:
                print("cost of", k, "not measured:", repr(e)[:120])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cost = pd.DataFrame(cost)
        if len(cost):
            res = res.merge(cost, on="variant", how="left")

        has = set(variants)
        comp = [diff(v, "C0") for v in variants if v != "C0" and "C0" in has and "@" not in v]
        for a, b, label in [("F0", "F0R", "absolute temperature channel"), ("G1", "F0R", "local contrast channel"),
                            ("G2", "G1", "thermal-only training head"), ("G3", "G2", "notebook 08 fixes")]:
            if a in has and b in has:
                comp.append(diff(a, b) | {"question": label})
        for o in CFG["stress_offsets"]:
            k = f"F0@{o:+g}C"
            if k in has and "F0" in has:
                comp.append(diff(k, "F0") | {"question": f"whole scene {o:+g} C, published model"})
        comp = pd.DataFrame(comp)
        c = comp.set_index("comparison")
        m_ = CFG["equivalence_margin"]
        verdict = {}

        def equiv(name):
            r = c.loc[name]
            return {"difference": float(r["weed IoU difference"]), "90% interval": [float(r["90% low"]), float(r["90% high"])],
                    "margin": m_, "equivalent": bool(r["90% low"] > -m_ and r["90% high"] < m_)}

        if "F0R minus C0" in c.index:
            verdict["H1"] = equiv("F0R minus C0")
        if "F0 minus C0" in c.index:
            verdict["H1_published_model"] = equiv("F0 minus C0")
            bad = [(int(r.seed), int(r.fold)) for r in runs[(runs.variant == "F0") & runs.broken].itertuples()]
            if bad:
                r = diff("F0", "C0", tensor("F0", bad), tensor("C0", bad))
                verdict["H1_published_model_without_broken_runs"] = {
                    "left out (seed, fold)": bad, "difference": r["weed IoU difference"],
                    "90% interval": [r["90% low"], r["90% high"]], "equivalent": bool(r["90% low"] > -m_ and r["90% high"] < m_)}
        fam = comp[comp.comparison.isin([f"{v} minus C0" for v in ("G1", "G2", "G3")])].sort_values("one-sided p (gain)").copy()
        k_, run_, adj = len(fam), 0.0, []
        for i, p in enumerate(fam["one-sided p (gain)"]):
            run_ = max(run_, min(1.0, (k_ - i) * p))
            adj.append(run_)
        fam["Holm p"] = adj
        fam["measurable gain"] = (fam["Holm p"] < CFG["alpha"]) & (fam["95% low"] > 0)
        fam["practical gain"] = fam["measurable gain"] & (fam["weed IoU difference"] >= CFG["practical_gain"])
        verdict["H2"] = {r["comparison"].split()[0]: {"gain": float(r["weed IoU difference"]),
                                                      "95% interval": [float(r["95% low"]), float(r["95% high"])],
                                                      "Holm p": float(r["Holm p"]), "measurable": bool(r["measurable gain"]),
                                                      "practical": bool(r["practical gain"])}
                         for r in fam.to_dict("records")}
        bound = comp[comp.comparison.isin([f"{v} minus C0" for v in ("F0", "F0R", "G1", "G2", "G3")])].copy()
        bound["one-sided 95% upper bound"] = bound["90% high"]
        bound["below +0.02"] = bound["one-sided 95% upper bound"] < CFG["practical_gain"]
        verdict["H2_bound"] = {"upper bounds": {r["comparison"].split()[0]: float(r["one-sided 95% upper bound"])
                                                for r in bound.to_dict("records")},
                               "no fusion design gains 0.02 or more": bool(len(bound) and bound["below +0.02"].all())}
        gs = GATES.groupby("variant")[["gate_water", "gate_rice", "gate_weed"]].mean().reset_index() if len(GATES) else pd.DataFrame()
        fit = FIT.groupby("variant")[["train_score", "val_score", "gap", "best_epoch", "train_s"]].mean().reset_index() if len(FIT) else pd.DataFrame()
        return res, comp, fam, bound, runs, fails, gs, fit, verdict

    RES, COMP, FAMILY, BOUND, RUNS, FAILS, GATE_SUM, FITSUM, VERDICT = analyse()
    for _name, _df in [("results_by_variant", RES), ("differences", COMP), ("H2_thermal_gain_tests", FAMILY),
                       ("H2_bound", BOUND), ("runs_breakdown_check", RUNS), ("broken_runs_by_variant", FAILS),
                       ("gate_by_class_summary", GATE_SUM), ("fit_summary", FITSUM)]:
        _df.to_csv(ADIR / f"{_name}.csv", index=False)
    (ADIR / "verdict.json").write_text(json.dumps(VERDICT, indent=2, default=float))
    mo.vstack([mo.md(f"## Results ({len(CFG['seeds'])} seeds × {CFG['folds']} folds, photos pooled)"),
               mo.ui.table(RES.round(4), selection=None),
               mo.md("**Differences** (two-level grouped bootstrap; 'photos only' holds the trained models fixed)"),
               mo.ui.table(COMP.round(4), selection=None),
               mo.md("**H2: the three new thermal fixes, Holm-adjusted**"), mo.ui.table(FAMILY.round(4), selection=None),
               mo.md("**H2-bound: one-sided 95% upper bound of each fusion design's gain**"), mo.ui.table(BOUND.round(4), selection=None),
               mo.md(f"**Broken runs** (more than {CFG['failure_ratio']:g} times as many predicted weed pixels as true)"),
               mo.ui.table(FAILS.round(3), selection=None),
               mo.md("**Thermal gate weight at 1/4 size by class**"), mo.ui.table(GATE_SUM.round(3), selection=None)])
    return BOUND, COMP, FAILS, FAMILY, RES, RUNS, VERDICT


@app.cell
def _(ADIR, CFG, IDS, LAB_T, LAB_V, MDIR, N, PHOTO, RGB, TEMP, Y_T, Y_V, cv2, mo, np, pd):
    # ================================ plant-level information test: does thermal add to colour at all? ==================
    def plant_test():
        folds_ = np.array_split(np.arange(N), CFG["folds"])
        fold_of = {IDS[n]: f for f, te in enumerate(folds_) for n in te}
        s0 = CFG["seeds"][0]
        c0 = {}
        for f in range(CFG["folds"]):
            p = MDIR / f"C0_s{s0}_f{f + 1}.npz"
            if p.exists():
                z = np.load(p)
                c0 |= {int(k): z[k] for k in z.files}
        rows = []
        for n, i in enumerate(IDS):
            if i not in c0:
                continue
            rgb = RGB[n].astype(np.float32)
            chrom = rgb / (rgb.sum(-1, keepdims=True) + 1e-6)
            exg = 2 * chrom[..., 1] - chrom[..., 0] - chrom[..., 2]
            hsv = cv2.cvtColor(RGB[n], cv2.COLOR_RGB2HSV).astype(np.float32)
            T = TEMP[n]
            med = np.median(T)
            for k in np.intersect1d(np.unique(LAB_V[n]), np.unique(LAB_T[n])):
                if k == 0:
                    continue
                mv, mt = LAB_V[n] == k, LAB_T[n] == k
                if mv.sum() < 20 or mt.sum() < 20:
                    continue
                gv, gt = np.bincount(Y_V[n][mv], minlength=3), np.bincount(Y_T[n][mt], minlength=3)
                if gv[1] + gv[2] == 0 or gt[1] + gt[2] == 0:
                    continue
                cv_, ct_ = (1 if gv[1] >= gv[2] else 2), (1 if gt[1] >= gt[2] else 2)
                if cv_ != ct_:
                    continue
                others = (Y_T[n] > 0) & ~mt
                pp = np.bincount(c0[i][mv], minlength=3) / mv.sum()
                tp = T[mt]
                rows.append({"photo": i, "fold": fold_of[i], "weed": int(cv_ == 2), "c0_weed": pp[2], "c0_rice": pp[1],
                             "exg": exg[mv].mean(), "g": chrom[..., 1][mv].mean(), "r": chrom[..., 0][mv].mean(),
                             "hue": hsv[..., 0][mv].mean(), "sat": hsv[..., 1][mv].mean(), "val": hsv[..., 2][mv].mean(),
                             "val_sd": hsv[..., 2][mv].std(), "log_area": np.log(mv.sum()),
                             "half_width": cv2.distanceTransform(mv.astype(np.uint8), cv2.DIST_L2, 5)[mv].mean(),
                             "t_rel": tp.mean() - med, "t_vs_plants": tp.mean() - (np.median(T[others]) if others.any() else med),
                             "t_sd": tp.std()})
        D = pd.DataFrame(rows)
        if len(D) < 20 or D.weed.nunique() < 2:
            return pd.DataFrame(), pd.DataFrame()

        def logreg(X, y, lam=1.0):
            mu, sd = X.mean(0), X.std(0) + 1e-9
            Z = np.c_[np.ones(len(X)), (X - mu) / sd]
            w = np.zeros(Z.shape[1])
            L = lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
            for _ in range(100):
                p = 1 / (1 + np.exp(-Z @ w))
                step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + L, Z.T @ (p - y) + L @ w)
                w -= step
                if np.abs(step).max() < 1e-8:
                    break
            return lambda Xn: 1 / (1 + np.exp(-(np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w)))

        def auc(s, y):
            r = pd.Series(s).rank().to_numpy()
            n1 = y.sum()
            return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)) if 0 < n1 < len(y) else np.nan

        shape = ["log_area", "half_width"]
        therm = ["t_rel", "t_vs_plants", "t_sd"]
        hand = ["exg", "g", "r", "hue", "sat", "val", "val_sd"]
        sets = {"colour model": ["c0_weed", "c0_rice"], "colour model + thermal": ["c0_weed", "c0_rice"] + therm,
                "colour model + shape": ["c0_weed", "c0_rice"] + shape,
                "colour model + shape + thermal": ["c0_weed", "c0_rice"] + shape + therm,
                "hand colour + shape": hand + shape, "hand colour + shape + thermal": hand + shape + therm,
                "thermal + shape": therm + shape, "thermal only": therm}
        y = D.weed.to_numpy()
        oof = {}
        for name, cols in sets.items():
            s = np.full(len(D), np.nan)
            for f in sorted(D.fold.unique()):
                te = (D.fold == f).to_numpy()
                if y[~te].min() == y[~te].max():
                    continue
                s[te] = logreg(D.loc[~te, cols].to_numpy(float), y[~te])(D.loc[te, cols].to_numpy(float))
            oof[name] = s
        group = {p: p for p in IDS}
        for g in CFG["overlap_groups"]:
            for p in g:
                if p in group:
                    group[p] = g[0]
        gids = D.photo.map(group).to_numpy()
        ug = np.unique(gids)
        by_g = {g: np.flatnonzero(gids == g) for g in ug}
        rng = np.random.default_rng(3)
        boots = [np.concatenate([by_g[g] for g in rng.choice(ug, len(ug))]) for _ in range(2000 if CFG["boot"] > 1000 else 200)]
        res = pd.DataFrame([{"features": k, "plant AUC (weed vs rice)": auc(v, y)} for k, v in oof.items()])
        dif = []
        for a, b in [("colour model + thermal", "colour model"), ("colour model + shape + thermal", "colour model + shape"),
                     ("hand colour + shape + thermal", "hand colour + shape"), ("thermal + shape", "thermal only")]:
            d = [auc(oof[a][ix], y[ix]) - auc(oof[b][ix], y[ix]) for ix in boots]
            dif.append({"comparison": f"{a} minus {b}", "AUC difference": auc(oof[a], y) - auc(oof[b], y),
                        "95% low": np.nanpercentile(d, 2.5), "95% high": np.nanpercentile(d, 97.5)})
        res["plants"] = len(D)
        res["weed plants"] = int(y.sum())
        return res, pd.DataFrame(dif)

    PLANT, PLANT_DIFF = plant_test() if len(PHOTO) else (pd.DataFrame(), pd.DataFrame())
    PLANT.to_csv(ADIR / "plant_information_test.csv", index=False)
    PLANT_DIFF.to_csv(ADIR / "plant_information_differences.csv", index=False)
    mo.vstack([mo.md("## Plant-level information test\nEach numbered plant, out-of-fold logistic regression on the "
                     "colour model's call (C0, first seed), leaf shape, hand-made colour features and thermal features "
                     "(temperature against the photo median and against the other plants, spread)."),
               mo.ui.table(PLANT.round(3), selection=None), mo.ui.table(PLANT_DIFF.round(4), selection=None)])
    return PLANT, PLANT_DIFF


@app.cell
def _(CFG, COMP, FDIR, IDS, MDIR, RGB, RUNS, Y_V, mo, np, plt):
    # ================================ figures ================================
    def figs():
        made = []
        if len(COMP):
            c = COMP.reset_index(drop=True)
            fig, ax = plt.subplots(figsize=(6.7, 0.32 * len(c) + 1.0))
            m_ = CFG["equivalence_margin"]
            ax.axvspan(-m_, m_, color="#e6e6e6", zorder=0)
            ax.axvline(0, color="#666666", lw=0.8, ls=(0, (3, 2)))
            for i, r in c.iterrows():
                col = "#257de0" if r["95% low"] > 0 else ("#f47230" if r["95% high"] < 0 else "#9c9c9c")
                ax.plot([r["95% low"], r["95% high"]], [i, i], color=col, lw=2)
                ax.plot(r["weed IoU difference"], i, "o", color=col, ms=4.5)
                ax.text(r["95% high"] + 0.003, i, f"{r['weed IoU difference']:+.3f}", va="center", fontsize=7)
            ax.set_yticks(range(len(c)), c.comparison, fontsize=7.5)
            ax.invert_yaxis()
            ax.set_xlabel("weed IoU difference (95% interval, photo groups and seeds); grey band = ±0.02")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(FDIR / "fig_differences.png", dpi=200)
            plt.close(fig)
            made.append("fig_differences.png")
        f0 = RUNS[RUNS.variant == "F0"].sort_values("weed_ratio", ascending=False)
        if len(f0):
            worst = f0.iloc[0]
            s, f = int(worst.seed), int(worst.fold)
            keys = [k for k in ("C0", "F0R", "F0") if (MDIR / f"{k}_s{s}_f{f}.npz").exists()]
            maps = {k: np.load(MDIR / f"{k}_s{s}_f{f}.npz") for k in keys}
            if "F0" in maps:
                ps = sorted(maps["F0"].keys(), key=lambda p: -int((maps["F0"][p] == 2).sum()))[:3]
                cols = np.array([[20, 20, 20], [0, 200, 0], [230, 0, 0]], np.uint8)
                fig, ax = plt.subplots(len(ps), 2 + len(keys), figsize=(2.6 * (2 + len(keys)), 1.8 * len(ps)), squeeze=False)
                for r, p in enumerate(ps):
                    n = IDS.index(int(p))
                    ax[r, 0].imshow(RGB[n]); ax[r, 0].set_title(f"photo {p}", fontsize=8)
                    ax[r, 1].imshow(cols[Y_V[n]]); ax[r, 1].set_title("truth", fontsize=8)
                    for j, k in enumerate(keys):
                        ax[r, 2 + j].imshow(cols[maps[k][p]]); ax[r, 2 + j].set_title(f"{k}, seed {s}", fontsize=8)
                    for a in ax[r]:
                        a.axis("off")
                fig.suptitle(f"F0 run with the most false weed (seed {s}, fold {f}, ratio {worst.weed_ratio:.1f})", fontsize=9)
                fig.tight_layout()
                fig.savefig(FDIR / "fig_worst_F0_run.png", dpi=110)
                plt.close(fig)
                made.append("fig_worst_F0_run.png")
        return made

    _figs = figs()
    mo.vstack([mo.md("## Figures")] + [mo.image(str(FDIR / p)) for p in _figs])
    return


@app.cell
def _(ADIR, BOUND, CFG, COMP, FAILS, PLANT_DIFF, VERDICT, mo):
    # ================================ findings ================================
    def findings():
        out = []
        c = COMP.set_index("comparison") if len(COMP) else None
        h1 = VERDICT.get("H1")
        if h1:
            out.append(f"[Claim 1, H1] F0R minus C0 = {h1['difference']:+.3f}, 90% interval {h1['90% interval'][0]:+.3f} to "
                       f"{h1['90% interval'][1]:+.3f}, margin ±{h1['margin']:.2f}: "
                       + ("colour-only is EQUIVALENT to SCOUT-Fusion with scene-relative temperature." if h1["equivalent"]
                          else "equivalence NOT shown."))
        h1p = VERDICT.get("H1_published_model")
        if h1p:
            out.append(f"[Claim 1, published model] F0 minus C0 = {h1p['difference']:+.3f}, 90% {h1p['90% interval'][0]:+.3f} "
                       f"to {h1p['90% interval'][1]:+.3f}: " + ("equivalent." if h1p["equivalent"] else "equivalence not shown."))
        h1x = VERDICT.get("H1_published_model_without_broken_runs")
        if h1x:
            out.append(f"[Claim 1, published model without its broken runs {h1x['left out (seed, fold)']}] "
                       f"{h1x['difference']:+.3f}, 90% {h1x['90% interval'][0]:+.3f} to {h1x['90% interval'][1]:+.3f}.")
        if len(FAILS):
            out.append("[Breakdowns] runs with more than " + f"{CFG['failure_ratio']:g}x the true weed area: " +
                       ", ".join(f"{r['variant']} {int(r['broken'])}/{int(r['runs'])}" for r in FAILS.to_dict("records")) + ".")
        for k, v in VERDICT.get("H2", {}).items():
            out.append(f"[Claim 2, H2] {k} minus C0: {v['gain']:+.3f} (95% {v['95% interval'][0]:+.3f} to "
                       f"{v['95% interval'][1]:+.3f}), Holm p {v['Holm p']:.3f}: "
                       + (("measurable gain" + (", practical" if v["practical"] else ", below 0.02")) if v["measurable"]
                          else "no measurable gain"))
        b = VERDICT.get("H2_bound")
        if b:
            out.append("[Claim 2, bound] one-sided 95% upper bounds of the thermal gain: " +
                       ", ".join(f"{k} {v:+.3f}" for k, v in b["upper bounds"].items()) + ". " +
                       ("No fusion design gains 0.02 weed IoU or more." if b["no fusion design gains 0.02 or more"]
                        else "A gain of 0.02 or more cannot be ruled out for every design."))
        if c is not None:
            for k in ("F0 minus F0R", "G1 minus F0R", "G2 minus G1", "G3 minus G2") + tuple(i for i in c.index if "@" in i):
                if k in c.index:
                    r = c.loc[k]
                    out.append(f"[Component] {k} ({r.get('question', '')}): {r['weed IoU difference']:+.3f} "
                               f"(95% {r['95% low']:+.3f} to {r['95% high']:+.3f}).")
        for r in PLANT_DIFF.to_dict("records"):
            out.append(f"[Plant information] {r['comparison']}: AUC {r['AUC difference']:+.3f} "
                       f"(95% {r['95% low']:+.3f} to {r['95% high']:+.3f}).")
        return out

    FINDINGS = findings()
    (ADIR / "findings.md").write_text("# Findings, notebook 09\n\n" + "\n".join(f"- {s}" for s in FINDINGS) + "\n",
                                      encoding="utf-8")
    mo.md("## Findings\n\n" + "\n".join(f"- {s}" for s in FINDINGS))
    return (FINDINGS,)


@app.cell
def _(ADIR, CFG, DEVICE, FINDINGS, MODE, OUT_DIR, Path, T_START, VERDICT, json, mo, platform, time, timm, torch,
      zipfile):
    # ================================ results zip + download ================================
    def write_run_info():
        info = {"notebook": "09_iran_claims", "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                "minutes_total": round((time.time() - T_START) / 60, 1), "mode": MODE, "device": DEVICE,
                "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
                "python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                "marimo": mo.__version__, "config": CFG, "verdict": VERDICT, "findings": FINDINGS}
        (ADIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    def results_zip():
        zp = OUT_DIR.parent / f"scout_results_iran_claims_{time.strftime('%Y%m%d-%H%M')}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and p.suffix not in {".pt", ".onnx", ".data", ".claim"} and ".tmp" not in p.name:
                    z.write(p, Path("scout_iran_claims_outputs") / p.relative_to(OUT_DIR))
        return zp

    def models_zip():
        zp = OUT_DIR.parent / "scout_iran_claims_models.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT_DIR.rglob("*.pt")):
                z.write(p, Path("scout_iran_claims_models") / p.relative_to(OUT_DIR))
        return zp.read_bytes()

    write_run_info()
    RESULTS_ZIP = results_zip()
    mo.vstack([mo.md(f"## Download results\n`{RESULTS_ZIP.name}` ({RESULTS_ZIP.stat().st_size / 1e6:.1f} MB): per-photo "
                     "results, prediction maps, verdicts, every table, figure and helper log. Press the button once; then "
                     "on the PC run `python 08_Code_Notebooks/tools/fetch_results.py`."),
               mo.hstack([mo.download(data=RESULTS_ZIP.read_bytes(), filename=RESULTS_ZIP.name, mimetype="application/zip",
                                      label="Download results (zip)"),
                          mo.download(data=models_zip, filename="scout_iran_claims_models.zip", mimetype="application/zip",
                                      label="Download C0 and F0R weights (zip)")], justify="start")])
    return (RESULTS_ZIP,)


if __name__ == "__main__":
    app.run()
