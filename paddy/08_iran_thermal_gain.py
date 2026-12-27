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
"""SCOUT follow-up on the Iran visible-thermal rice set (Mendeley 9xg52j8tmw), built on the review 'Areas for
Improvement-SCOUT': pre-registered tests of (H1) equivalence of colour-only and published SCOUT-Fusion and (H2) a
measurable thermal gain, plus the review's other experimental requests. 3 seeds x 5 folds per variant, grouped
two-level bootstrap. Every run is saved when it finishes, so "Run all" after a disconnect resumes where it stopped.

molab:     open the notebook, choose "Run all" once (about 3 hours on an RTX PRO 6000 for all 13 variants).
terminal:  python 08_iran_thermal_gain.py   (SCOUT_MODE=smoke for a quick CPU check; SCOUT_CFG='{"variants": [...]}')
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
    return (F, Image, Path, T_START, contextlib, cv2, io, json, mo, nn, np, os, pd, platform, plt, requests, time,
            timm, torch, traceback, zipfile)


@app.cell
def _(mo):
    mo.md(r"""
    # SCOUT follow-up: the experiments asked for by the review

    Notebook 07 found that SCOUT-Fusion with thermal (P1) and the same network on colour alone differ by +0.002 weed IoU
    (95% interval −0.016 to +0.021). The review "Areas for Improvement-SCOUT" asked what that result does and does not
    show. The tests below were fixed **before** the run.

    **Primary claims**

    | Claim | Test | Shown when |
    |---|---|---|
    | **H1** colour-only is equivalent to published SCOUT-Fusion | F0 minus C0, weed IoU | the 90% interval lies inside ±0.02 (two one-sided tests at 5%) |
    | **H2** thermal gives a measurable gain | each of F1 to F5 minus C0 | Holm-adjusted one-sided p < 0.05 over the five fixes and 95% interval above 0; "practical" if the gain is ≥ 0.02 |

    Intervals resample photo groups (the overlapping pairs 2–3, 10–11, 17–19 and 38–39 stay together, 96 groups) **and**
    training seeds, so they cover both the choice of test photos and the randomness of training.

    **Variants** (3 seeds × 5 folds each; folds and validation photos as in notebook 07)

    | Key | Model | Review item it answers |
    |---|---|---|
    | C0 | SCOUT-Fusion, colour only (A1 of notebook 07) | the reference for every test |
    | F0 | SCOUT-Fusion as published (P1) | H1, "does not prove thermal contributes nothing" |
    | F1 | camera dropout off | Discussion: dropout untested |
    | F2 | label-free per-pair alignment (ECC between greenness and coldness) | Discussion and next experiment: alignment usable on unlabelled images |
    | F3 | thermal encoder pretrained on ImageNet (ResNet-18) | Discussion: thermal pretraining untested |
    | F4 | thermal difference also in the half-size edge path | thin leaves |
    | F5 | F1 + F2 + F3 + F4 | the full pre-registered fix |
    | D1 | F5 with label-assisted per-pair alignment | diagnostic only, never a claim: what better alignment could recover |
    | F6 | F5 with temperatures decoded by the camera's own colour bar | decoding uncertainty |
    | T1 | traditional U-Net, ResNet-34, colour | colour-side chain, step 0 |
    | C1 | SCOUT decoder and edge path, ResNet-34 colour encoder | colour-side chain: decoder (C1 − T1) and encoder (C0 − C1) |
    | C2 | C0 without the edge path | colour-side chain: edge path (C0 − C2) |
    | T3 | traditional U-Net, thermal only, thermal view | T3 scored on a common mask in the colour view |

    **Secondary analyses** (reported, not claimed): the same differences on the third of photos where colour does worst;
    weed recall by leaf-width class; every model scored on a common mask where the colour and thermal labels agree; a
    spray rule (every predicted weed patch of at least 20 pixels is sprayed) with hits, rice false targets and weed plants
    reached; measured alignment quality; thermal gate weight by class over all test photos.
    """)
    return


@app.cell
def _(Path, json, mo, os, pd, torch):
    GPU = torch.cuda.is_available()
    MODE = os.environ.get("SCOUT_MODE", "full" if GPU else "smoke")
    SMOKE = MODE == "smoke"
    DEVICE = "cuda" if GPU else "cpu"
    AMP = torch.bfloat16 if (GPU and torch.cuda.is_bf16_supported()) else None
    if GPU:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    DATA_DIR = Path(os.environ.get("SCOUT_DATA", "scout_iran_data")).resolve()
    OUT_DIR = Path(os.environ.get("SCOUT_OUT", "scout_iran_thermal_outputs")).resolve()
    ADIR, FDIR, RDIR, MDIR = OUT_DIR / "analysis", OUT_DIR / "figures", OUT_DIR / "runs", OUT_DIR / "maps"
    for _d in (DATA_DIR, ADIR, FDIR, RDIR, MDIR):
        _d.mkdir(parents=True, exist_ok=True)
    CFG = dict(
        mendeley_id="9xg52j8tmw", mendeley_version=3,
        n_images=12 if SMOKE else 0,
        folds=2 if SMOKE else 5, val_images=2 if SMOKE else 12,
        seeds=[7] if SMOKE else [7, 1007, 2007],
        # run order = priority: if the session stops, the primary tests are complete first
        variants=["C0", "F0", "F5", "F1", "F2", "F3", "F4", "T1", "C1", "C2", "T3", "D1", "F6"],
        epochs=1 if SMOKE else 60, patience=20, batch=4 if SMOKE else 8, crop=256 if SMOKE else 384,
        lr=3e-4, enc_mult=0.1, thermal_drop=0.25,
        scout_encoder="tiny" if SMOKE else "convnext_tiny.dinov3_lvd1689m",
        resnet34="resnet18" if SMOKE else "resnet34.a1_in1k", resnet34_pretrained=not SMOKE,
        thermal_pretrained_name="resnet18.a1_in1k", thermal_pretrained=not SMOKE,
        ransac_px=15.0, ecc_iters=200, ecc_max_shift_px=20.0, ecc_max_scale=0.1,
        bar_rows=[40, 302], bar_cols=[610, 622],          # colour bar inside the readme figure (32 C bottom, 42 C top)
        width_edges=[0, 1.5, 2.5, 3.5, 5, 1e9],
        plant_min_share=0.2, spray_min_px=20, spray_weed_share=0.3,
        overlap_groups=[[2, 3], [10, 11], [17, 19], [38, 39]],
        equivalence_margin=0.02, alpha=0.05, practical_gain=0.02, colour_failure_share=1 / 3,
        boot=500 if SMOKE else 4000,
    )
    CFG.update(json.loads(os.environ.get("SCOUT_CFG", "{}")))
    _gpu = torch.cuda.get_device_name(0) if GPU else "none (CPU)"
    mo.vstack([mo.md(f"### Settings\nMode **{MODE}** on **{_gpu}**; results in `{OUT_DIR}`. Smoke mode (CPU) uses 12 "
                     "images, small models and 1 epoch only to test the code."),
               mo.ui.table(pd.DataFrame({"setting": list(CFG), "value": [str(v) for v in CFG.values()]}), selection=None,
                           page_size=8)])
    return ADIR, AMP, CFG, DATA_DIR, DEVICE, FDIR, MDIR, MODE, OUT_DIR, RDIR


@app.cell
def _(CFG, DATA_DIR, Image, Path, cv2, io, mo, np, os, requests, time, zipfile):
    # ================================ data: download (or local zip), labels, two thermal decodings ================================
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

    def bar_lut():
        """Camera colour bar from the readme figure: nearest bar colour (CIELAB) -> position 0 (cold) .. 1 (warm)."""
        try:
            z = zipfile.ZipFile(ROOT / "readme.docx")
            media = [n for n in z.namelist() if n.startswith("word/media/")]
            fig = max((np.array(Image.open(io.BytesIO(z.read(n))).convert("RGB")) for n in media), key=lambda a: a.size)
            (r0, r1), (c0, c1) = CFG["bar_rows"], CFG["bar_cols"]
            pal = fig[r0:r1 + 1, c0:c1 + 1].astype(np.float32).mean(1)[::-1]
            sat = cv2.cvtColor(pal[None].astype(np.uint8), cv2.COLOR_RGB2HSV)[0, :, 1]
            if sat.mean() < 150:
                return None
            pal_lab = cv2.cvtColor(pal[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
            grid = np.stack(np.meshgrid(*[np.arange(4, 256, 8)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.uint8)
            glab = cv2.cvtColor(grid[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
            idx = ((glab[:, None, :] - pal_lab[None]) ** 2).sum(-1).argmin(1)
            return np.linspace(0, 1, len(pal))[idx].reshape(32, 32, 32).astype(np.float32)
        except Exception as e:
            print("colour bar not available:", repr(e)[:100])
            return None

    LUT = bar_lut()
    RGB = np.stack([read("visible", i, "RGB") for i in IDS])
    H, W = RGB.shape[1:3]
    _t = [tags(i) for i in IDS]
    TEMP = np.stack([decode_hue(*t) for t in _t])
    TEMP_BAR = (np.stack([lo + LUT[(rgb // 8)[..., 0], (rgb // 8)[..., 1], (rgb // 8)[..., 2]] * (hi - lo) for rgb, lo, hi in _t])
                if LUT is not None else None)
    Y_V = np.stack([gt_classes("Ground_truth_visible", i) for i in IDS])
    Y_T = np.stack([gt_classes("Ground_truth_termal", i) for i in IDS])
    LAB_V = np.stack([read("label_visible", i) for i in IDS])
    LAB_T = np.stack([read("label_termal", i) for i in IDS])

    def width_classes(y):
        """Local half-width class (0..4) of every colour-view weed pixel, -1 elsewhere (as the paper's width matching)."""
        m = (y == 2).astype(np.uint8)
        hw = cv2.dilate(cv2.distanceTransform(m, cv2.DIST_L2, 5), np.ones((9, 9), np.uint8))
        c = np.digitize(hw, CFG["width_edges"][1:-1]).astype(np.int8)
        c[m == 0] = -1
        return c

    WCLS = np.stack([width_classes(y) for y in Y_V])
    mo.md(f"**Loaded {N} pairs** of {W} × {H} pixels. Camera colour bar for the F6 decoding: "
          f"{'found' if LUT is not None else 'not found (F6 is skipped)'}.")
    return H, IDS, LAB_T, LAB_V, N, RGB, TEMP, TEMP_BAR, W, WCLS, Y_T, Y_V


@app.cell
def _(CFG, H, LAB_T, LAB_V, N, RGB, TEMP, W, Y_T, Y_V, cv2, np):
    # ================================ alignment: fixed per fold, label-free per pair, label-assisted per pair ============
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
        homography; kept only if the correlation rises and the change stays small (usable on unlabelled drone images)."""
        moving = cv2.warpPerspective(COLD[n], M0, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Wm = _ecc(VEG[n], moving)
        if Wm is None:
            return M0, False
        after = cv2.warpPerspective(moving, Wm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
        if _corr(VEG[n], after) <= _corr(VEG[n], moving) + 0.005:
            return M0, False
        return np.linalg.inv(Wm) @ M0, True

    def refine_label_assisted(n, M0):
        """Diagnostic only: ECC between the hand-drawn plant masks of this pair (uses test labels)."""
        mt = cv2.warpPerspective(_norm((Y_T[n] > 0).astype(np.float32)), M0, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        Wm = _ecc(_norm((Y_V[n] > 0).astype(np.float32)), mt)
        return (np.linalg.inv(Wm) @ M0, True) if Wm is not None else (M0, False)

    def warp_temp(temp, mats):
        return np.stack([cv2.warpPerspective(temp[n], mats[n], (W, H), flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REPLICATE) for n in range(N)])

    def thermal_channels(temp):
        med = np.median(temp.reshape(len(temp), -1), axis=1)[:, None, None]
        return np.stack([(temp - med) / 3.0, (temp - 35.0) / 5.0], 1).astype(np.float16)

    def warp_labels_to_colour(y_thermal_view, M):
        return cv2.warpPerspective(y_thermal_view.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    def match_within(mats, tols=(0, 3, 6)):
        out = {}
        for d in tols:
            k = np.ones((2 * d + 1, 2 * d + 1), np.uint8)
            v = []
            for n in range(N):
                mv = Y_V[n] > 0
                mt = cv2.warpPerspective((Y_T[n] > 0).astype(np.uint8), mats[n], (W, H), flags=cv2.INTER_NEAREST)
                v.append((mv & (cv2.dilate(mt, k) > 0)).sum() / max(mv.sum(), 1))
            out[f"within {d} px"] = float(np.mean(v))
        return out

    return (calibrate, match_within, refine_label_assisted, refine_label_free, thermal_channels, warp_labels_to_colour,
            warp_temp)


@app.cell
def _(AMP, CFG, DEVICE, F, H, W, contextlib, nn, time, timm, torch):
    # ================================ models ================================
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

    class UNet(nn.Module):
        """Traditional U-Net of notebook 07: ResNet encoder (ImageNet), skips at 1/2 to 1/16; layers ('rgb',) = T1,
        ('thermal',) = T3."""
        def __init__(self, n_out, encoder, layers, pretrained):
            super().__init__()
            self.layers = layers
            cin = 3 * ("rgb" in layers) + 2 * ("thermal" in layers)
            self.enc = timm.create_model(encoder, pretrained=pretrained, features_only=True, in_chans=cin)
            ch = self.enc.feature_info.channels()
            self.ups, prev = nn.ModuleList(), ch[-1]
            for k, d in enumerate((256, 128, 64, 32)):
                self.ups.append(nn.Sequential(_blk(prev + ch[-2 - k], d, 1), _blk(d, d, 1)))
                prev = d
            self.final = nn.Sequential(_blk(prev, 16, 1), nn.Conv2d(16, n_out, 1))

        def forward(self, rgb, thermal, present):
            xs = ([rgb] if "rgb" in self.layers else []) + \
                 ([thermal * present[:, 1].view(-1, 1, 1, 1)] if "thermal" in self.layers else [])
            x = torch.cat(xs, 1)
            f = self.enc(x)
            y = f[-1]
            for k, up in enumerate(self.ups):
                s = f[-2 - k]
                y = up(torch.cat([F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
            y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return {"logits": self.final(y), "gates": None}

    class ScoutFusion(nn.Module):
        """SCOUT-Fusion of notebook 07 with switches: encoder (colour encoder name, 'tiny' for smoke tests);
        use_thermal; thermal_encoder 'small' (random start) or 'pretrained' (ResNet-18, ImageNet); thermal_edge (thermal
        difference also in the half-size edge path); edge_path (False removes the edge path, variant C2)."""
        def __init__(self, n_out, encoder, use_thermal=True, thermal_encoder="small", thermal_edge=False, edge_path=True,
                     enc_pretrained=True, dims=(64, 96, 128, 192)):
            super().__init__()
            self.edge_path, self.thermal_edge = edge_path, use_thermal and thermal_edge and edge_path
            self.enc = nn.ModuleDict({"rgb": SmallEnc(3) if encoder == "tiny" else TimmEnc(encoder, 3, enc_pretrained)})
            if use_thermal:
                self.enc["thermal"] = (TimmEnc(CFG["thermal_pretrained_name"], 2, CFG["thermal_pretrained"])
                                       if thermal_encoder == "pretrained" else SmallEnc(2, chs=(32, 64, 96, 128)))
            self.layers = list(self.enc.keys())
            self.proj = nn.ModuleList([nn.ModuleDict({m: nn.Sequential(nn.Conv2d(self.enc[m].channels[l], dims[l], 1, bias=False),
                                                                        nn.BatchNorm2d(dims[l]), nn.ReLU(inplace=True))
                                                      for m in self.layers}) for l in range(4)])
            self.gate = nn.ModuleList([nn.ModuleDict({m: nn.Conv2d(dims[l], 1, 1) for m in self.layers}) for l in range(4)])
            self.lat = nn.ModuleList([nn.Conv2d(dims[l], dims[0], 1) for l in range(4)])
            self.smooth = _blk(dims[0], dims[0], 1)
            if edge_path:
                self.detail = nn.Sequential(_blk(4 if self.thermal_edge else 3, 32, 2), _blk(32, 32, 1))
            self.head = nn.Sequential(_blk(dims[0] + (32 if edge_path else 0), 48, 1), nn.Conv2d(48, n_out, 1))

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
            if self.edge_path:
                dx = torch.cat([rgb, thermal[:, :1] * flag["thermal"].view(-1, 1, 1, 1)], 1) if self.thermal_edge else rgb
                d = self.detail(dx)
                p = torch.cat([F.interpolate(p, size=d.shape[-2:], mode="bilinear", align_corners=False), d], 1)
            logits = F.interpolate(self.head(p), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            return {"logits": logits, "gates": gates}

    def n_params(m):
        return sum(p.numel() for p in m.parameters()) / 1e6

    @torch.no_grad()
    def latency_ms(model, runs=20):
        model.eval()
        ph, pw = -(-H // 32) * 32, -(-W // 32) * 32
        x = (torch.zeros(1, 3, ph, pw, device=DEVICE), torch.zeros(1, 2, ph, pw, device=DEVICE), torch.ones(1, 2, device=DEVICE))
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

    return MEAN, STD, ScoutFusion, UNet, autocast, latency_ms, n_params


@app.cell
def _(CFG, DEVICE, F, H, MEAN, STD, W, autocast, cv2, np, time, torch):
    # ================================ training and scoring (as notebook 07, plus spray patches) ================================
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
            th = th + torch.empty(len(idx), 2, 1, 1).uniform_(-0.1, 0.1)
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
    def predict(model, D, n, present=(1.0, 1.0)):
        rgb, th, _pr, _y = tensors(D, [n])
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

    def confusion(pred, y, mask=None):
        if mask is not None:
            pred, y = pred[mask], y[mask]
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
                "weed_plants": total, "weed_plants_reached": reached, "rice_px_sprayed": int((sprayed & (y == 1)).sum())}

    def score_set(model, D, idx):
        cm = sum(confusion(predict(model, D, n)[0], D["y"][n]) for n in idx)
        i = iou_from(cm)
        return (i[1] + i[2]) / 2

    def train(model, D, tr, va, seed, drop=0.0, log=print):
        """Notebook 07 recipe: AdamW + one-cycle, weighted cross-entropy + Dice; validation plant mIoU (higher is
        better, strict increase) picks the epoch; stop after `patience` epochs without a new best."""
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
                    lg = model(rgb, th, pr)["logits"].float()
                    loss = F.cross_entropy(lg, y, weight=cw) + dice_loss(lg, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item()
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
def _(ADIR, CFG, DEVICE, IDS, LAB_T, LAB_V, MDIR, N, OUT_DIR, RDIR, RGB, ScoutFusion, TEMP, TEMP_BAR, UNet, WCLS,
      Y_T, Y_V, calibrate, confusion, json, latency_ms, match_within, n_params, np, pd, plant_calls, predict,
      refine_label_assisted, refine_label_free, spray, thermal_channels, time, torch, traceback, train,
      warp_labels_to_colour, warp_temp):
    # ================================ the experiment: variants x seeds x folds, saved run by run ================================
    # key: (description, builder, thermal data mode, dropout, builder options)
    SPECS = {
        "C0": ("colour only (A1)", "scout", "fixed", 0.0, dict(use_thermal=False)),
        "F0": ("P1 as published", "scout", "fixed", CFG["thermal_drop"], dict()),
        "F1": ("no camera dropout", "scout", "fixed", 0.0, dict()),
        "F2": ("label-free per-pair alignment", "scout", "label_free", CFG["thermal_drop"], dict()),
        "F3": ("pretrained thermal encoder", "scout", "fixed", CFG["thermal_drop"], dict(thermal_encoder="pretrained")),
        "F4": ("thermal in the edge path", "scout", "fixed", CFG["thermal_drop"], dict(thermal_edge=True)),
        "F5": ("F1 + F2 + F3 + F4", "scout", "label_free", 0.0, dict(thermal_encoder="pretrained", thermal_edge=True)),
        "D1": ("F5, label-assisted alignment (diagnostic)", "scout", "label_assisted", 0.0,
               dict(thermal_encoder="pretrained", thermal_edge=True)),
        "F6": ("F5, camera colour-bar decoding", "scout", "bar_label_free", 0.0, dict(thermal_encoder="pretrained", thermal_edge=True)),
        "T1": ("traditional U-Net, colour", "unet_rgb", "fixed", 0.0, dict()),
        "C1": ("colour only, ResNet-34 encoder", "scout_r34", "fixed", 0.0, dict(use_thermal=False)),
        "C2": ("colour only, no edge path", "scout", "fixed", 0.0, dict(use_thermal=False, edge_path=False)),
        "T3": ("traditional U-Net, thermal only (thermal view)", "unet_th", "thermal_view", 0.0, dict()),
    }

    def build(key):
        _d, kind, _m, _dr, opts = SPECS[key]
        if kind == "scout":
            return ScoutFusion(3, CFG["scout_encoder"], **opts)
        if kind == "scout_r34":
            return ScoutFusion(3, CFG["resnet34"], enc_pretrained=CFG["resnet34_pretrained"], **opts)
        return UNet(3, CFG["resnet34"], ("rgb",) if kind == "unet_rgb" else ("thermal",), CFG["resnet34_pretrained"])

    folds = np.array_split(np.arange(N), CFG["folds"])
    fold_of = {int(n): f for f, te in enumerate(folds) for n in te}
    split_rows, fold_cache, align_rows = [], {}, []

    def fold_setup(f):
        """Training/validation split, fixed homography and per-pair alignments of fold f (cached)."""
        if f in fold_cache:
            return fold_cache[f]
        te = folds[f]
        rest = np.setdiff1d(np.arange(N), te)
        step = max(1, len(rest) // CFG["val_images"])
        va = rest[::step][:CFG["val_images"]]
        tr = np.setdiff1d(rest, va)
        M0 = calibrate(rest)
        lf = [refine_label_free(n, M0) for n in range(N)]
        la = [refine_label_assisted(n, M0) for n in range(N)]
        mats = {"fixed": [M0] * N, "label_free": [m for m, _ok in lf], "label_assisted": [m for m, _ok in la]}
        for mode, ms in mats.items():
            acc = sum(ok for _m, ok in (lf if mode == "label_free" else la)) if mode != "fixed" else N
            align_rows.append({"fold": f + 1, "alignment": mode, "pairs refined": acc} | match_within(ms))
        common = np.stack([Y_V[n] == warp_labels_to_colour(Y_T[n], M0) for n in range(N)])   # labels agree after warping
        fold_cache[f] = {"te": te, "va": va, "tr": tr, "M0": M0, "mats": mats, "common": common}
        for n in range(N):
            split_rows.append({"fold": f + 1, "photo": IDS[n], "role": "test" if n in te else "validation" if n in va else "train"})
        return fold_cache[f]

    def data_for(fs, mode):
        if mode == "thermal_view":
            return {"rgb": RGB, "th": thermal_channels(TEMP), "y": Y_T, "lab": LAB_T, "view": "thermal"}
        temp = TEMP_BAR if mode.startswith("bar_") else TEMP
        mats = fs["mats"]["label_free" if mode.endswith("label_free") else mode]
        return {"rgb": RGB, "th": thermal_channels(warp_temp(temp, mats)), "y": Y_V, "lab": LAB_V, "view": "colour"}

    def evaluate(key, m, D, fs, f, seed, store_maps):
        rows, gates, maps = [], [], {}
        tests = [("", (1.0, 1.0))] + ([("-off", (1.0, 0.0))] if key in ("F0", "F5") else [])
        for suf, present in tests:
            for n in fs["te"]:
                n = int(n)
                pred, gate = predict(m, D, n, present)
                cm = confusion(pred, D["y"][n])
                pc = pred if D["view"] == "colour" else warp_labels_to_colour(pred, fs["M0"])
                ok = pc != 255
                cmc = confusion(pc, Y_V[n], fs["common"][n] & ok)
                a = plant_calls(D["lab"][n], D["y"][n], pred)
                wc = WCLS[n]
                rec = {f"wr_tot{c}": int((wc == c).sum()) for c in range(5)} | \
                      {f"wr_hit{c}": int(((wc == c) & (pc == 2)).sum()) for c in range(5)}
                rows.append({"variant": key + suf, "seed": seed, "fold": f + 1, "photo": IDS[n], "view": D["view"],
                             **{f"cm{i}{j}": int(cm[i, j]) for i in range(3) for j in range(3)},
                             **{f"cmc{i}{j}": int(cmc[i, j]) for i in range(3) for j in range(3)},
                             "weed_plants": int((a[:, 0] == 2).sum()), "weed_plants_as_weed": int(((a[:, 0] == 2) & (a[:, 1] == 2)).sum()),
                             "rice_plants": int((a[:, 0] == 1).sum()), "rice_plants_as_weed": int(((a[:, 0] == 1) & (a[:, 1] == 2)).sum())}
                            | rec | {f"spray_{k}": v for k, v in spray(pred, D["y"][n], D["lab"][n]).items()})
                if gate is not None and not suf:
                    import cv2 as _cv2
                    ys = _cv2.resize(Y_V[n], (gate.shape[1], gate.shape[0]), interpolation=_cv2.INTER_NEAREST)
                    gates.append({"variant": key, "seed": seed, "photo": IDS[n],
                                  **{f"gate_{c}": float(gate[ys == i].mean()) if (ys == i).any() else None
                                     for i, c in enumerate(("water", "rice", "weed"))}})
                if store_maps and not suf:
                    maps[str(IDS[n])] = pred
        return rows, gates, maps

    def run_all():
        t_all, done, todo = time.time(), 0, 0
        for key in CFG["variants"]:
            if key == "F6" and TEMP_BAR is None:
                print("F6 skipped: no colour bar")
                continue
            for s_i, seed in enumerate(CFG["seeds"]):
                for f in range(len(folds)):
                    todo += 1
                    out = RDIR / f"{key}_s{seed}_f{f + 1}.json"
                    fs = fold_setup(f)
                    if out.exists():
                        done += 1
                        continue
                    _desc, _kind, mode, drop, _o = SPECS[key]
                    try:
                        print(f"{key} ({_desc}) seed {seed} fold {f + 1}")
                        D = data_for(fs, mode)
                        m = train(build(key), D, fs["tr"], fs["va"], seed + 100 * f, drop)
                        rows, gates, maps = evaluate(key, m, D, fs, f, seed, s_i == 0)
                        rec = {"rows": rows, "gates": gates, "fit": {"variant": key, "seed": seed, "fold": f + 1} | m.fit}
                        if f == 0 and s_i == 0:
                            rec["cost"] = {"variant": key, "params_M": n_params(m), "ms_per_image": latency_ms(m)}
                        if maps:
                            np.savez_compressed(MDIR / f"{key}_fold{f + 1}.npz", **maps)
                        if f == 0 and s_i == 0 and key in ("C0", "F5"):
                            torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()},
                                        "spec": SPECS[key][:4], "config": CFG}, OUT_DIR / f"{key}_fold1_seed{seed}.pt")
                        out.write_text(json.dumps(rec, default=float))
                        done += 1
                        del m
                        if DEVICE == "cuda":
                            torch.cuda.empty_cache()
                    except Exception:
                        traceback.print_exc()
                        print(f"  {key} seed {seed} fold {f + 1} failed; left out")
        print(f"{done}/{todo} runs available ({(time.time() - t_all) / 60:.1f} min this session)")
        rows, gates, fits, costs = [], [], [], []
        for p in sorted(RDIR.glob("*.json")):
            r = json.loads(p.read_text())
            rows += r["rows"]
            gates += r["gates"]
            fits.append(r["fit"])
            if "cost" in r:
                costs.append(r["cost"])
        return pd.DataFrame(rows), pd.DataFrame(gates), pd.DataFrame(fits), pd.DataFrame(costs)

    PHOTO, GATES, FIT, COST = run_all()
    ALIGN = pd.DataFrame(align_rows)
    PHOTO.to_csv(ADIR / "per_photo_results.csv", index=False)
    GATES.to_csv(ADIR / "thermal_gate_by_class.csv", index=False)
    FIT.to_csv(ADIR / "fit_check.csv", index=False)
    COST.to_csv(ADIR / "size_and_speed.csv", index=False)
    ALIGN.to_csv(ADIR / "alignment_quality.csv", index=False)
    pd.DataFrame(split_rows).drop_duplicates().to_csv(ADIR / "fold_and_validation_assignment.csv", index=False)
    (ADIR / "variants.json").write_text(json.dumps({k: list(v[:4]) + [v[4]] for k, v in SPECS.items()}, indent=2))
    return ALIGN, COST, FIT, GATES, PHOTO, SPECS


@app.cell
def _(ADIR, ALIGN, CFG, COST, FIT, GATES, IDS, PHOTO, SPECS, iou_from, json, mo, np, pd):
    # ================================ statistics: two-level grouped bootstrap, the two claims, secondary analyses ============
    def analyse():
        cm_cols = [f"cm{i}{j}" for i in range(3) for j in range(3)]
        cmc_cols = [f"cmc{i}{j}" for i in range(3) for j in range(3)]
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

        def tensor(v, cols, subset=None):
            """[seed, group, 3, 3] confusion sums for variant v (optionally only photos in subset)."""
            out = np.zeros((len(seeds), len(groups), 3, 3))
            t = PHOTO[PHOTO.variant == v]
            for si, s in enumerate(seeds):
                ts = t[t.seed == s].groupby("photo")[cols].sum().reindex(photos).fillna(0).to_numpy().reshape(-1, 3, 3)
                for gi, idx in enumerate(gsel):
                    use = [i for i in idx if subset is None or photos[i] in subset]
                    out[si, gi] = ts[use].sum(0) if use else 0
            return out

        rng = np.random.default_rng(11)
        WG = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=CFG["boot"]).astype(np.float64)
        WS = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=CFG["boot"]).astype(np.float64)

        def draws(T):
            c = np.einsum("bs,bg,sgij->bij", WS, WG, T)           # two-level: seeds and photo groups
            c1 = np.einsum("bg,sgij->bij", WG, T)                 # photos only (models held fixed)
            return iou_from(c)[:, 2], iou_from(c1)[:, 2], iou_from(c).mean(1)

        T = {v: tensor(v, cm_cols) for v in variants}
        D_ = {v: draws(T[v]) for v in variants}
        rows = []
        for v in variants:
            iou = iou_from(T[v].sum((0, 1)))
            seed_w = [iou_from(T[v][si].sum(0))[2] for si in range(len(seeds))]
            sub = PHOTO[PHOTO.variant == v]
            base = v.replace("-off", "")
            rows.append({"variant": v, "description": SPECS[base][0] + (", thermal off at test" if v.endswith("-off") else ""),
                         "view": sub.view.iloc[0], "rice IoU": iou[1], "weed IoU": iou[2], "mIoU": iou.mean(),
                         "weed IoU sd over seeds": float(np.std(seed_w)),
                         "weed plants as weed": sub.weed_plants_as_weed.sum() / max(sub.weed_plants.sum(), 1),
                         "rice plants as weed": sub.rice_plants_as_weed.sum() / max(sub.rice_plants.sum(), 1),
                         "spray patch precision": sub.spray_hits.sum() / max(sub.spray_patches.sum(), 1),
                         "rice false targets per photo": sub.spray_rice_false.sum() / max(len(sub), 1),
                         "weed plants reached by spray": sub.spray_weed_plants_reached.sum() / max(sub.spray_weed_plants.sum(), 1)})
        res = pd.DataFrame(rows)
        if len(COST):
            res["base"] = res.variant.str.replace("-off", "", regex=False)
            res = res.merge(COST.drop_duplicates("variant").rename(columns={"variant": "base"}), on="base", how="left")
            res = res.drop(columns=["base"])

        def diff(a, b, Dd=D_):
            d2, d1, dm = Dd[a][0] - Dd[b][0], Dd[a][1] - Dd[b][1], Dd[a][2] - Dd[b][2]
            est = iou_from(T[a].sum((0, 1)))[2] - iou_from(T[b].sum((0, 1)))[2] if Dd is D_ else float(np.median(d2))
            return {"comparison": f"{a} minus {b}", "weed IoU difference": float(est),
                    "95% low": np.percentile(d2, 2.5), "95% high": np.percentile(d2, 97.5),
                    "90% low": np.percentile(d2, 5), "90% high": np.percentile(d2, 95),
                    "95% low, photos only": np.percentile(d1, 2.5), "95% high, photos only": np.percentile(d1, 97.5),
                    "one-sided p (gain)": float((d2 <= 0).mean()), "mIoU difference": float(np.mean(dm))}

        has = set(variants)
        comp = [diff(v, "C0") for v in variants if v != "C0" and "C0" in has and v != "T3"]
        for a, b, label in [("C1", "T1", "decoder and edge path, ResNet-34"), ("C0", "C1", "DINOv3 encoder"),
                            ("C0", "C2", "edge path"), ("F6", "F5", "colour-bar decoding"), ("D1", "F5", "label-assisted alignment")]:
            if a in has and b in has:
                comp.append(diff(a, b) | {"question": label})
        comp = pd.DataFrame(comp)
        verdict = {}
        if "F0" in has and "C0" in has:
            r = comp.set_index("comparison").loc["F0 minus C0"]
            m_ = CFG["equivalence_margin"]
            verdict["H1"] = {"difference": float(r["weed IoU difference"]), "90% interval": [float(r["90% low"]), float(r["90% high"])],
                             "margin": m_, "equivalent": bool(r["90% low"] > -m_ and r["90% high"] < m_)}
        fam = comp[comp.comparison.isin([f"{v} minus C0" for v in ("F1", "F2", "F3", "F4", "F5")])].sort_values("one-sided p (gain)").copy()
        k, run_, adj = len(fam), 0.0, []
        for i, p in enumerate(fam["one-sided p (gain)"]):
            run_ = max(run_, min(1.0, (k - i) * p))
            adj.append(run_)
        fam["Holm p"] = adj
        fam["measurable gain"] = (fam["Holm p"] < CFG["alpha"]) & (fam["95% low"] > 0)
        fam["practical gain"] = fam["measurable gain"] & (fam["weed IoU difference"] >= CFG["practical_gain"])
        verdict["H2"] = {r["comparison"].split()[0]: {"gain": float(r["weed IoU difference"]),
                                                      "95% interval": [float(r["95% low"]), float(r["95% high"])],
                                                      "Holm p": float(r["Holm p"]), "measurable": bool(r["measurable gain"]),
                                                      "practical": bool(r["practical gain"])}
                         for r in fam.to_dict("records")}
        # secondary: photos where colour does worst (C0 per-photo weed IoU, lowest third of photos with weed)
        sec = []
        if "C0" in has:
            t0 = PHOTO[PHOTO.variant == "C0"].groupby("photo")[cm_cols].sum()
            wi = pd.Series(iou_from(t0.to_numpy().reshape(-1, 3, 3))[:, 2], index=t0.index)
            wi = wi[t0[["cm20", "cm21", "cm22"]].sum(1) > 0]
            hard = set(wi.nsmallest(max(1, int(round(len(wi) * CFG["colour_failure_share"])))).index)
            Th = {v: tensor(v, cm_cols, hard) for v in variants if v in ("C0", "F0", "F5", "D1")}
            Dh = {v: draws(Th[v]) for v in Th}
            for v in ("F0", "F5", "D1"):
                if v in Dh:
                    d2 = Dh[v][0] - Dh["C0"][0]
                    sec.append({"comparison": f"{v} minus C0, colour-failure photos ({len(hard)})",
                                "weed IoU difference": float(iou_from(Th[v].sum((0, 1)))[2] - iou_from(Th["C0"].sum((0, 1)))[2]),
                                "95% low": np.percentile(d2, 2.5), "95% high": np.percentile(d2, 97.5)})
        # secondary: common mask (colour view, labels of both views agree) incl. thermal-only T3
        cmn = []
        for v in [x for x in ("T1", "T3", "C0", "F0", "F5") if x in has]:
            Tc = tensor(v, cmc_cols)
            cmn.append({"variant": v, "weed IoU, common mask": iou_from(Tc.sum((0, 1)))[2],
                        "rice IoU, common mask": iou_from(Tc.sum((0, 1)))[1], "_T": Tc})
        if any(c["variant"] == "T3" for c in cmn) and any(c["variant"] == "T1" for c in cmn):
            Tm = {c["variant"]: c["_T"] for c in cmn}
            d2 = draws(Tm["T3"])[0] - draws(Tm["T1"])[0]
            verdict["T3_vs_T1_common_mask"] = {"difference": float(iou_from(Tm["T3"].sum((0, 1)))[2] - iou_from(Tm["T1"].sum((0, 1)))[2]),
                                               "95% interval": [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))]}
        cmn = pd.DataFrame([{k: v for k, v in c.items() if k != "_T"} for c in cmn])
        # secondary: weed recall by leaf-width class (colour view)
        wr = []
        for v in variants:
            sub = PHOTO[PHOTO.variant == v]
            wr.append({"variant": v} | {f"half-width class {c}": sub[f"wr_hit{c}"].sum() / max(sub[f"wr_tot{c}"].sum(), 1) for c in range(5)})
        wr = pd.DataFrame(wr)
        al = (ALIGN.groupby("alignment")[[c for c in ALIGN.columns if c.startswith("within")] + ["pairs refined"]].mean().reset_index()
              if len(ALIGN) else pd.DataFrame())
        gs = GATES.groupby("variant")[["gate_water", "gate_rice", "gate_weed"]].mean().reset_index() if len(GATES) else pd.DataFrame()
        fit = FIT.groupby("variant")[["train_score", "val_score", "gap", "best_epoch", "train_s"]].mean().reset_index() if len(FIT) else pd.DataFrame()
        return res, comp, fam, pd.DataFrame(sec), cmn, wr, al, gs, fit, verdict

    RES, COMP, FAMILY, SECONDARY, COMMON, WIDTH, ALQ, GATE_SUM, FITSUM, VERDICT = analyse()
    for _name, _df in [("results_by_variant", RES), ("differences", COMP), ("H2_thermal_gain_tests", FAMILY),
                       ("secondary_colour_failure_photos", SECONDARY), ("secondary_common_mask", COMMON),
                       ("secondary_weed_recall_by_width", WIDTH), ("alignment_quality_summary", ALQ),
                       ("gate_by_class_summary", GATE_SUM), ("fit_summary", FITSUM)]:
        _df.to_csv(ADIR / f"{_name}.csv", index=False)
    (ADIR / "verdict.json").write_text(json.dumps(VERDICT, indent=2, default=float))
    mo.vstack([mo.md("## Results (3 seeds × 5 folds, photos pooled)"), mo.ui.table(RES.round(4), selection=None),
               mo.md("**Differences** (two-level grouped bootstrap; 'photos only' holds the trained models fixed)"),
               mo.ui.table(COMP.round(4), selection=None),
               mo.md("**H2: the five pre-registered thermal fixes, Holm-adjusted**"), mo.ui.table(FAMILY.round(4), selection=None),
               mo.md("**Secondary: photos where colour does worst**"), mo.ui.table(SECONDARY.round(4), selection=None),
               mo.md("**Secondary: common mask in the colour view (T3 included)**"), mo.ui.table(COMMON.round(4), selection=None),
               mo.md("**Secondary: weed recall by leaf half-width class** (0 thinnest)"), mo.ui.table(WIDTH.round(3), selection=None),
               mo.md("**Alignment quality**"), mo.ui.table(ALQ.round(3), selection=None),
               mo.md("**Thermal gate weight at 1/4 size by class, all test photos**"), mo.ui.table(GATE_SUM.round(3), selection=None)])
    return ALQ, COMMON, COMP, FAMILY, GATE_SUM, RES, SECONDARY, VERDICT, WIDTH


@app.cell
def _(CFG, COMP, FDIR, IDS, MDIR, RGB, Y_V, mo, np, plt):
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
        keys = [k for k in ("C0", "F0", "F5", "D1") if (MDIR / f"{k}_fold1.npz").exists()]
        if keys:
            maps = {k: np.load(MDIR / f"{k}_fold1.npz") for k in keys}
            ex = [int(p) for p in list(maps[keys[0]].keys())[:4]]
            cols = np.array([[20, 20, 20], [0, 200, 0], [230, 0, 0]], np.uint8)
            fig, ax = plt.subplots(len(ex), 2 + len(keys), figsize=(2.6 * (2 + len(keys)), 1.8 * len(ex)), squeeze=False)
            for r, p in enumerate(ex):
                n = IDS.index(p)
                ax[r, 0].imshow(RGB[n]); ax[r, 0].set_title(f"photo {p}", fontsize=8)
                ax[r, 1].imshow(cols[Y_V[n]]); ax[r, 1].set_title("truth", fontsize=8)
                for j, k in enumerate(keys):
                    ax[r, 2 + j].imshow(cols[maps[k][str(p)]]); ax[r, 2 + j].set_title(k, fontsize=8)
                for a in ax[r]:
                    a.axis("off")
            fig.tight_layout()
            fig.savefig(FDIR / "fig_example_maps.png", dpi=110)
            plt.close(fig)
            made.append("fig_example_maps.png")
        return made

    _figs = figs()
    mo.vstack([mo.md("## Figures")] + [mo.image(str(FDIR / p)) for p in _figs])
    return


@app.cell
def _(ADIR, ALQ, COMMON, COMP, SECONDARY, VERDICT, WIDTH, mo):
    # ================================ findings mapped to the review items ================================
    def findings():
        out = []
        c = COMP.set_index("comparison") if len(COMP) else None

        def line(key, text):
            if c is not None and key in c.index:
                r = c.loc[key]
                out.append(f"{text}: {r['weed IoU difference']:+.3f} weed IoU (95% {r['95% low']:+.3f} to {r['95% high']:+.3f}).")
        h1 = VERDICT.get("H1")
        if h1:
            out.append(f"[Abstract, H1] F0 minus C0 = {h1['difference']:+.3f}, 90% interval {h1['90% interval'][0]:+.3f} to "
                       f"{h1['90% interval'][1]:+.3f}, margin ±{h1['margin']:.2f}: "
                       + ("colour-only is EQUIVALENT to published SCOUT-Fusion." if h1["equivalent"] else "equivalence NOT shown."))
        h2 = VERDICT.get("H2", {})
        for k, v in h2.items():
            out.append(f"[Discussion, H2] {k} minus C0: {v['gain']:+.3f} (95% {v['95% interval'][0]:+.3f} to "
                       f"{v['95% interval'][1]:+.3f}), Holm p {v['Holm p']:.3f}: "
                       + (("measurable gain" + (", practical" if v["practical"] else ", below 0.02")) if v["measurable"] else "no measurable gain"))
        gains = [k for k, v in h2.items() if v["measurable"]]
        out.append("[H2 overall] " + (f"thermal gives a measurable gain with {', '.join(gains)}." if gains
                                      else "no pre-registered fix gave a measurable thermal gain on this set."))
        line("C1 minus T1", "[Abstract, colour side] SCOUT decoder and edge path with the same ResNet-34 encoder")
        line("C0 minus C1", "[Abstract, colour side] DINOv3 encoder instead of ResNet-34")
        line("C0 minus C2", "[Abstract, colour side] edge path")
        line("F6 minus F5", "[Thermal decoding] camera colour-bar decoding instead of hue")
        line("D1 minus F5", "[Next experiment, diagnostic] label-assisted instead of label-free alignment")
        for r in SECONDARY.to_dict("records"):
            out.append(f"[Introduction, secondary] {r['comparison']}: {r['weed IoU difference']:+.3f} "
                       f"(95% {r['95% low']:+.3f} to {r['95% high']:+.3f}).")
        t = VERDICT.get("T3_vs_T1_common_mask")
        if t:
            out.append(f"[T3 reference view] T3 minus T1 on a common mask in the colour view: {t['difference']:+.3f} "
                       f"(95% {t['95% interval'][0]:+.3f} to {t['95% interval'][1]:+.3f}).")
        if len(ALQ):
            a = ALQ.set_index("alignment")
            out.append("[Alignment] plant pixels matched within 3 px: " + ", ".join(f"{m} {a.loc[m, 'within 3 px']:.0%}" for m in a.index) + ".")
        if len(WIDTH):
            w = WIDTH.set_index("variant")
            for v in [x for x in ("C0", "F5") if x in w.index]:
                out.append(f"[Thermal mechanism] weed recall by half-width class, {v}: " +
                           ", ".join(f"{x:.2f}" for x in w.loc[v].to_numpy()) + ".")
        return out

    FINDINGS = findings()
    (ADIR / "findings.md").write_text("# Findings mapped to the review items\n\n" + "\n".join(f"- {s}" for s in FINDINGS) + "\n",
                                      encoding="utf-8")
    mo.md("## Findings\n\n" + "\n".join(f"- {s}" for s in FINDINGS))
    return (FINDINGS,)


@app.cell
def _(ADIR, CFG, DEVICE, FINDINGS, MODE, OUT_DIR, Path, T_START, VERDICT, json, mo, platform, time, timm, torch,
      zipfile):
    # ================================ results zip + download ================================
    def write_run_info():
        info = {"notebook": "08_iran_thermal_gain", "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                "minutes_total": round((time.time() - T_START) / 60, 1), "mode": MODE, "device": DEVICE,
                "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
                "python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                "marimo": mo.__version__, "config": CFG, "verdict": VERDICT, "findings": FINDINGS}
        (ADIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    def results_zip():
        zp = OUT_DIR.parent / f"scout_results_iran_thermal_{time.strftime('%Y%m%d-%H%M')}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and p.suffix not in {".pt", ".onnx", ".data"}:
                    z.write(p, Path("scout_iran_thermal_outputs") / p.relative_to(OUT_DIR))
        return zp

    def models_zip():
        zp = OUT_DIR.parent / "scout_iran_thermal_models.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT_DIR.rglob("*.pt")):
                z.write(p, Path("scout_iran_thermal_models") / p.relative_to(OUT_DIR))
        return zp.read_bytes()

    write_run_info()
    RESULTS_ZIP = results_zip()
    mo.vstack([mo.md(f"## Download results\n`{RESULTS_ZIP.name}` ({RESULTS_ZIP.stat().st_size / 1e6:.1f} MB): per-photo "
                     "results, fold assignments, prediction maps, the verdicts and every table and figure. Press the button "
                     "once; then on the PC run `python 08_Code_Notebooks/tools/fetch_results.py`."),
               mo.hstack([mo.download(data=RESULTS_ZIP.read_bytes(), filename=RESULTS_ZIP.name, mimetype="application/zip",
                                      label="Download results (zip)"),
                          mo.download(data=models_zip, filename="scout_iran_thermal_models.zip", mimetype="application/zip",
                                      label="Download C0 and F5 weights (zip)")], justify="start")])
    return (RESULTS_ZIP,)


if __name__ == "__main__":
    app.run()
