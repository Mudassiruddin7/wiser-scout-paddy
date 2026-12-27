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
#     "onnx>=1.16",
#     "onnxscript>=0.3",
#     "onnxruntime>=1.18",
# ]
# ///
"""SCOUT on the Visible-thermal database of rice field (Amol, Iran; Mendeley 9xg52j8tmw): rice / weed / background
segmentation from RGB + thermal. Traditional CNNs (U-Net, ResNet-34) against the proposed SCOUT-Fusion, 5-fold test.

molab:     open the notebook, choose "Run all" once (marimo never starts cells by itself when a notebook opens).
terminal:  python 07_iran_rgb_thermal_weeds.py   (runs everything; SCOUT_MODE=smoke for a quick CPU check)
"""

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")    # public downloads need no token; hide the "no token" notice
    import json
    import logging
    import platform
    import time
    import traceback
    import zipfile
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
    return (F, Image, Path, T_START, cv2, json, mo, nn, np, os, pd, platform, plt, requests, time, timm, torch,
            traceback, zipfile)


@app.cell
def _(mo):
    mo.md(r"""
    # SCOUT on real paddy RGB + thermal pairs: rice, weed or water?

    Everything below runs in order with no buttons (on molab: **Run all** once; or `python 07_iran_rgb_thermal_weeds.py`).

    **Data.** *Visible-thermal database of rice field* (Mendeley Data 9xg52j8tmw, CC BY 4.0). 100 pairs of a visible
    photo (Sony IMX234) and a thermal photo (T8 thermal camera), 594 × 385 pixels, from a paddy in Amol, Mazandaran,
    Iran, in the third week after transplanting. The two cameras sit 5 cm apart on one rig, 120 cm above the water,
    tilted (not a drone). Each image has a ground-truth map: **green = rice, red = weed, black = water / soil**
    (the readme does not name the colours; green marks the transplanted hills and red the scattered plants between
    them). A plant number links each plant in the visible image to the same plant in the thermal image. Each thermal
    image stores its minimum and maximum temperature; the colours are turned back into °C with the hue scale (blue =
    coldest, red = warmest).

    **Question.** Does the proposed SCOUT-Fusion find weeds better than traditional CNNs, and does the thermal camera
    help?

    | Model | Family | Input | How thermal is used |
    |---|---|---|---|
    | **T1** U-Net CNN (ResNet-34, ImageNet) | traditional | RGB | not used |
    | **T2** U-Net CNN (ResNet-34, ImageNet) | traditional | RGB + thermal | stacked as 2 extra input channels (early fusion) |
    | **T3** U-Net CNN (ResNet-34, ImageNet) | traditional | thermal | thermal alone, scored on the thermal image's own labels |
    | **P1** SCOUT-Fusion | proposed | RGB + thermal | own encoder per sensor (RGB: DINOv3 ConvNeXt-T; thermal: small CNN), learned gates mix them at 4 scales; trained with the thermal camera randomly switched off |

    Also tested: T2 and P1 with the **thermal camera off** at test time, and three P1 ablations (no thermal branch, no
    alignment correction, plain averaging instead of gates).

    **Test.** 5 folds of 20 whole images (blocks in file order). Each image is predicted once, by a model that never saw
    it; 12 of the 80 training images pick the best epoch. The RGB/thermal alignment correction is fitted on the training
    images of each fold only. Scores: IoU per class, weed F1, and per plant: weed plants found, rice plants called weed.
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
    OUT_DIR = Path(os.environ.get("SCOUT_OUT", "scout_iran_outputs")).resolve()
    ADIR, FDIR = OUT_DIR / "analysis", OUT_DIR / "figures"
    for _d in (DATA_DIR, ADIR, FDIR):
        _d.mkdir(parents=True, exist_ok=True)
    CFG = dict(
        seed=7,
        mendeley_id="9xg52j8tmw", mendeley_version=3,
        n_images=12 if SMOKE else 0,          # 0 = all 100 pairs
        folds=2 if SMOKE else 5, val_images=2 if SMOKE else 12,
        epochs=1 if SMOKE else 60, patience=20, batch=4 if SMOKE else 8, crop=256 if SMOKE else 384,
        lr=3e-4, enc_mult=0.1,               # SCOUT's pretrained RGB encoder trains at 0.1 x lr (as in notebook 04)
        thermal_drop=0.25,                   # P1: share of training samples with the thermal camera switched off
        unet_encoder="resnet18" if SMOKE else "resnet34.a1_in1k", unet_pretrained=not SMOKE,
        scout_encoder="tiny" if SMOKE else "convnext_tiny.dinov3_lvd1689m",
        ransac_px=15.0,                      # alignment correction: RANSAC threshold on plant centres (pixels)
        plant_min_share=0.2,                 # a plant counts as found if >= 20 % of its pixels are called plant
        overfit_gap=0.10, underfit=0.55,     # fit check on the plant mIoU (mean of rice and weed IoU)
        boot=2000,
    )
    CFG.update(json.loads(os.environ.get("SCOUT_CFG", "{}")))
    _gpu = torch.cuda.get_device_name(0) if GPU else "none (CPU)"
    mo.vstack([mo.md(f"### Settings\nMode **{MODE}** on **{_gpu}**; data in `{DATA_DIR}`, results in `{OUT_DIR}`. "
                     "Smoke mode (CPU) uses 12 images, small models and 1 epoch only to test the code."),
               mo.ui.table(pd.DataFrame({"setting": list(CFG), "value": [str(v) for v in CFG.values()]}), selection=None,
                           page_size=8)])
    return ADIR, AMP, CFG, DATA_DIR, DEVICE, FDIR, GPU, MODE, OUT_DIR, SMOKE


@app.cell
def _(CFG, DATA_DIR, Image, Path, cv2, mo, np, os, requests, time, zipfile):
    # ================================ data: download (or local zip) and decode ================================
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
        for _inner in DATA_DIR.rglob("*.zip"):          # Mendeley's "download all" may wrap the folder in another zip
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
        y[(g[..., 1] > 127) & (g[..., 0] < 128)] = 1     # green = rice
        y[(g[..., 0] > 127) & (g[..., 1] < 128)] = 2     # red = weed
        return y

    def decode_thermal(i):
        """Thermal colours -> deg C. Hue runs from blue (coldest) to red (warmest); the PNG comment holds 'min_max'."""
        im = Image.open(ROOT / "termal" / f"termal_{i}.png")
        try:
            lo, hi = (float(v) for v in str(im.info.get("Comment", "")).strip().split("_"))
            tagged = True
        except ValueError:
            lo, hi, tagged = 30.0, 40.0, False
        hsv = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2HSV_FULL)
        h = hsv[..., 0].astype(np.float32)
        h = np.where(h > 213, 0, h)                      # magenta side of the wheel = the red (warm) end
        t = np.clip((170.7 - h) / 170.7, 0, 1)           # 170.7 = 240 deg = pure blue
        return (lo + t * (hi - lo)).astype(np.float32), lo, hi, tagged

    RGB = np.stack([read("visible", i, "RGB") for i in IDS])                        # [N,H,W,3] uint8
    H, W = RGB.shape[1:3]
    _th = [decode_thermal(i) for i in IDS]
    TEMP = np.stack([t[0] for t in _th])                                             # [N,H,W] deg C, thermal frame
    T_RANGE = np.array([(t[1], t[2]) for t in _th])
    T_TAGGED = np.array([t[3] for t in _th])
    Y_V = np.stack([gt_classes("Ground_truth_visible", i) for i in IDS])            # 0 water/soil, 1 rice, 2 weed
    Y_T = np.stack([gt_classes("Ground_truth_termal", i) for i in IDS])
    LAB_V = np.stack([read("label_visible", i) for i in IDS])                       # plant numbers
    LAB_T = np.stack([read("label_termal", i) for i in IDS])
    mo.md(f"**Loaded {N} pairs** of {W} × {H} pixels from `{ROOT}`. Temperature range found in "
          f"{int(T_TAGGED.sum())}/{N} thermal images (median range {np.median(T_RANGE[:, 0]):.0f}–"
          f"{np.median(T_RANGE[:, 1]):.0f} °C).")
    return H, IDS, LAB_T, LAB_V, N, RGB, ROOT, TEMP, T_RANGE, T_TAGGED, W, Y_T, Y_V


@app.cell
def _(CFG, H, LAB_T, LAB_V, N, TEMP, W, cv2, np):
    # ================================ RGB / thermal alignment from plant centres ================================
    def plant_pairs(n):
        """Centre of every numbered plant in the thermal image (src) and in the visible image (dst)."""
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
        """One fixed thermal -> visible homography for the rig, fitted on the given (training) images only."""
        s = np.concatenate([PAIRS[n][0] for n in idx])
        d = np.concatenate([PAIRS[n][1] for n in idx])
        if len(s) < 8:
            return np.eye(3), 0, len(s)
        M, inl = cv2.findHomography(s, d, cv2.RANSAC, CFG["ransac_px"])
        return (M, int(inl.sum()), len(s)) if M is not None else (np.eye(3), 0, len(s))

    def warp_temp(M):
        return np.stack([cv2.warpPerspective(TEMP[n], M, (W, H), flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REPLICATE) for n in range(N)])

    def thermal_channels(temp):
        """The slab's thermal layer: [difference from the image median (deg C / 3), absolute level ((T - 35) / 5)]."""
        med = np.median(temp.reshape(len(temp), -1), axis=1)[:, None, None]
        return np.stack([(temp - med) / 3.0, (temp - 35.0) / 5.0], 1).astype(np.float16)

    TH_RAW = thermal_channels(TEMP)                       # thermal frame, no correction
    return PAIRS, TH_RAW, calibrate, thermal_channels, warp_temp


@app.cell
def _(ADIR, FDIR, IDS, LAB_T, LAB_V, N, RGB, TEMP, T_RANGE, W, H, Y_T, Y_V, calibrate, cv2, mo, np, pd, plt,
      warp_temp):
    # ================================ data checks ================================
    def _go():
        _sh_v = np.stack([(Y_V == c).mean((1, 2)) for c in range(3)], 1)
        _plants = [len(np.unique(l)) - 1 for l in LAB_V]
        DATA_CHECK = pd.DataFrame([
            {"check": "image pairs", "value": N},
            {"check": "image size (W x H)", "value": f"{W} x {H}"},
            {"check": "water / soil pixels", "value": f"{_sh_v[:, 0].mean():.1%}"},
            {"check": "rice pixels", "value": f"{_sh_v[:, 1].mean():.1%}"},
            {"check": "weed pixels", "value": f"{_sh_v[:, 2].mean():.1%}"},
            {"check": "images with weed", "value": int((_sh_v[:, 2] > 0).sum())},
            {"check": "numbered plants per image (median)", "value": float(np.median(_plants))},
            {"check": "thermal range per image (median, deg C)", "value": f"{np.median(T_RANGE[:, 0]):.1f} - {np.median(T_RANGE[:, 1]):.1f}"},
        ])
        DATA_CHECK.to_csv(ADIR / "data_check.csv", index=False)

        # temperature of rice, weed and water/soil, measured in the thermal image with its own labels (no alignment needed)
        _rows = []
        for n in range(N):
            t = TEMP[n]
            med = {c: float(np.median(t[Y_T[n] == c])) if (Y_T[n] == c).any() else np.nan for c in range(3)}
            _rows.append({"image": IDS[n], "water_soil_C": med[0], "rice_C": med[1], "weed_C": med[2]})
        TEMPS = pd.DataFrame(_rows)
        TEMPS["rice_minus_water"] = TEMPS.rice_C - TEMPS.water_soil_C
        TEMPS["weed_minus_water"] = TEMPS.weed_C - TEMPS.water_soil_C
        TEMPS["weed_minus_rice"] = TEMPS.weed_C - TEMPS.rice_C
        TEMPS.to_csv(ADIR / "temperature_by_class.csv", index=False)
        _d = TEMPS.dropna()
        TEMP_SUMMARY = pd.DataFrame([
            {"comparison": "rice minus water/soil", "median_C": _d.rice_minus_water.median(),
             "share_of_images_warmer": (_d.rice_minus_water > 0).mean()},
            {"comparison": "weed minus water/soil", "median_C": _d.weed_minus_water.median(),
             "share_of_images_warmer": (_d.weed_minus_water > 0).mean()},
            {"comparison": "weed minus rice", "median_C": _d.weed_minus_rice.median(),
             "share_of_images_warmer": (_d.weed_minus_rice > 0).mean()},
        ])
        TEMP_SUMMARY.to_csv(ADIR / "temperature_summary.csv", index=False)

        # how far apart the two cameras' views are (plant masks), before and after one correction fitted on all images
        _M, _inl, _np = calibrate(range(N))
        _warped = warp_temp(_M)
        del _warped

        def _cover(a, b, tol):
            k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
            return (a & cv2.dilate(b.astype(np.uint8), k).astype(bool)).sum() / max(a.sum(), 1)

        _al = []
        for tag, M in (("none", np.eye(3)), ("fixed rig correction", _M)):
            r = {"correction": tag}
            for tol in (0, 3, 6, 10):
                v = []
                for n in range(N):
                    mv = Y_V[n] > 0
                    mt = cv2.warpPerspective((Y_T[n] > 0).astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST).astype(bool)
                    v.append(_cover(mv, mt, tol))
                r[f"visible plant px with thermal plant within {tol} px"] = float(np.mean(v))
            _al.append(r)
        ALIGN = pd.DataFrame(_al)
        ALIGN["homography (all images)"] = ["identity", np.array2string(np.round(_M, 4), separator=",").replace("\n", "")]
        ALIGN.to_csv(ADIR / "alignment_check.csv", index=False)

        # figure: examples
        _ex = [0, N // 3, 2 * N // 3, N - 1]
        _cols = np.array([[0, 0, 0], [0, 200, 0], [230, 0, 0]], np.uint8)
        fig, ax = plt.subplots(len(_ex), 4, figsize=(15, 3.0 * len(_ex)))
        for r, n in enumerate(_ex):
            ax[r, 0].imshow(RGB[n]); ax[r, 0].set_title(f"visible {IDS[n]}")
            im = ax[r, 1].imshow(TEMP[n], cmap="inferno"); ax[r, 1].set_title("thermal (deg C, decoded)")
            plt.colorbar(im, ax=ax[r, 1], fraction=0.03)
            ov = RGB[n].copy()
            edge = cv2.Canny((cv2.warpPerspective(TEMP[n], _M, (W, H)) * 10).astype(np.uint8), 20, 60) > 0
            ov[edge] = (255, 0, 255)
            ax[r, 2].imshow(ov); ax[r, 2].set_title("thermal edges on visible (aligned)")
            ax[r, 3].imshow(_cols[Y_V[n]]); ax[r, 3].set_title("truth: green rice, red weed")
            for a in ax[r]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(FDIR / "fig_data_examples.png", dpi=110)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 3.5))
        _b = [_d.rice_minus_water, _d.weed_minus_water, _d.weed_minus_rice]
        ax.boxplot(_b)
        ax.set_xticks([1, 2, 3], ["rice - water/soil", "weed - water/soil", "weed - rice"])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("median temperature difference per image (deg C)")
        fig.tight_layout()
        fig.savefig(FDIR / "fig_temperature_by_class.png", dpi=120)
        plt.close(fig)
        _view = mo.vstack([mo.md("## Data checks"), mo.ui.table(DATA_CHECK, selection=None),
                   mo.md("**Temperature by class** (thermal image, its own labels)"), mo.ui.table(TEMP_SUMMARY.round(3), selection=None),
                   mo.md("**Alignment** of the two cameras"), mo.ui.table(ALIGN.round(3), selection=None),
                   mo.image(str(FDIR / "fig_data_examples.png")), mo.image(str(FDIR / "fig_temperature_by_class.png"))])
        return ALIGN, DATA_CHECK, TEMPS, TEMP_SUMMARY, _view,
    ALIGN, DATA_CHECK, TEMPS, TEMP_SUMMARY, _view, = _go()
    _view
    return ALIGN, DATA_CHECK, TEMPS, TEMP_SUMMARY


@app.cell
def _(AMP, CFG, DEVICE, F, H, W, contextlib_null, nn, np, time, timm, torch):
    # ================================ models ================================
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def autocast():
        return torch.autocast("cuda", dtype=AMP) if AMP is not None else contextlib_null()

    def _blk(cin, cout, s):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class SmallEnc(nn.Module):
        """Light CNN with 4 feature maps (strides 4, 8, 16, 32 when stem_stride=4)."""
        def __init__(self, cin, chs=(32, 64, 128, 256), stem_stride=4):
            super().__init__()
            self.stem = (nn.Sequential(_blk(cin, chs[0] // 2, 2), _blk(chs[0] // 2, chs[0], 2)) if stem_stride == 4
                         else _blk(cin, chs[0], 1))
            self.l2, self.l3, self.l4 = _blk(chs[0], chs[1], 2), _blk(chs[1], chs[2], 2), _blk(chs[2], chs[3], 2)
            self.channels = list(chs)

        def forward(self, x):
            a = self.stem(x)
            b = self.l2(a)
            c = self.l3(b)
            return [a, b, c, self.l4(c)]

    class TimmEnc(nn.Module):
        """Pretrained timm backbone, feature maps at strides 4, 8, 16, 32."""
        def __init__(self, name, in_chans=3, pretrained=True):
            super().__init__()
            red = timm.create_model(name, pretrained=False, features_only=True).feature_info.reduction()
            idx = tuple(i for i, r in enumerate(red) if r in (4, 8, 16, 32))
            self.m = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=idx, in_chans=in_chans)
            self.channels = self.m.feature_info.channels()

        def forward(self, x):
            return self.m(x)

    class UNet(nn.Module):
        """Traditional CNN segmentation: U-Net decoder (skips at 1/2 to 1/16) on a ResNet encoder pretrained on
        ImageNet. layers picks the input: ('rgb',) T1, ('rgb', 'thermal') T2 = thermal stacked as extra channels,
        ('thermal',) T3. A thermal camera that is off can only arrive as zeros."""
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
        """P1 SCOUT-Fusion (the notebook 04 design): one encoder per sensor (RGB: pretrained visual encoder; thermal:
        small CNN), projected to a common width at 4 scales and mixed by learned per-pixel gates; a sensor with
        present = 0 gets exactly zero weight, so the model runs with the thermal camera off. FPN decoder to 1/4
        resolution, plus a 1/2-resolution detail path from the RGB image for thin rice leaves.
        Ablations: fusion='sum' (plain average of present sensors), use_thermal=False (RGB branch only)."""
        def __init__(self, n_out, encoder, fusion="gated", use_thermal=True, pretrained=True, dims=(64, 96, 128, 192)):
            super().__init__()
            self.fusion = fusion
            self.enc = nn.ModuleDict({"rgb": SmallEnc(3) if encoder == "tiny" else TimmEnc(encoder, 3, pretrained)})
            if use_thermal:
                self.enc["thermal"] = SmallEnc(2, chs=(32, 64, 96, 128))
            self.layers = list(self.enc.keys())
            self.proj = nn.ModuleList([nn.ModuleDict({m: nn.Sequential(nn.Conv2d(self.enc[m].channels[l], dims[l], 1, bias=False),
                                                                        nn.BatchNorm2d(dims[l]), nn.ReLU(inplace=True))
                                                      for m in self.layers}) for l in range(4)])
            self.gate = nn.ModuleList([nn.ModuleDict({m: nn.Conv2d(dims[l], 1, 1) for m in self.layers}) for l in range(4)])
            self.lat = nn.ModuleList([nn.Conv2d(dims[l], dims[0], 1) for l in range(4)])
            self.smooth = _blk(dims[0], dims[0], 1)
            self.detail = nn.Sequential(_blk(3, 32, 2), _blk(32, 32, 1))
            self.head = nn.Sequential(_blk(dims[0] + 32, 48, 1), nn.Conv2d(48, n_out, 1))

        def forward(self, rgb, thermal, present):
            flag = {"rgb": present[:, 0], "thermal": present[:, 1]}
            src = {"rgb": rgb, "thermal": thermal}
            feats = {m: self.enc[m](src[m]) for m in self.layers}
            fused, gates = [], []
            for l in range(4):
                ref = feats["rgb"][l].shape[-2:]
                ps, gl, ws = [], [], []
                for m in self.layers:
                    f = feats[m][l]
                    if f.shape[-2:] != ref:
                        f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
                    w = flag[m].view(-1, 1, 1, 1)
                    p = self.proj[l][m](f) * w
                    ps.append(p)
                    ws.append(w)
                    gl.append(self.gate[l][m](p) + torch.log(w.clamp_min(1e-4)))
                if len(ps) == 1:
                    y, g = ps[0], None
                elif self.fusion == "gated":
                    g = torch.softmax(torch.cat(gl, 1), 1)
                    y = sum(g[:, k:k + 1] * ps[k] for k in range(len(ps)))
                else:
                    g = None
                    y = sum(ps) / torch.cat(ws, 1).sum(1, keepdim=True).clamp_min(1.0)
                fused.append(y)
                gates.append(g)
            p = self.lat[3](fused[3])
            for l in (2, 1, 0):
                p = F.interpolate(p, size=fused[l].shape[-2:], mode="bilinear", align_corners=False) + self.lat[l](fused[l])
            p = self.smooth(p)
            d = self.detail(rgb)
            p = F.interpolate(p, size=d.shape[-2:], mode="bilinear", align_corners=False)
            logits = F.interpolate(self.head(torch.cat([p, d], 1)), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            return {"logits": logits, "gates": gates}

    def n_params(m):
        return sum(p.numel() for p in m.parameters()) / 1e6

    @torch.no_grad()
    def latency_ms(model, runs=20):
        """Batch-1 forward time for one full image (padded to 416 x 608) on the device (network only)."""
        model.eval()
        ph, pw = -(-H // 32) * 32, -(-W // 32) * 32
        rgb = torch.zeros(1, 3, ph, pw, device=DEVICE)
        th = torch.zeros(1, 2, ph, pw, device=DEVICE)
        pr = torch.ones(1, 2, device=DEVICE)
        for _w in range(3):
            with autocast():
                model(rgb, th, pr)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _r in range(runs):
            with autocast():
                model(rgb, th, pr)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / runs * 1000

    return MEAN, STD, ScoutFusion, UNet, autocast, latency_ms, n_params


@app.cell
def _():
    import contextlib
    contextlib_null = contextlib.nullcontext
    return (contextlib_null,)


@app.cell
def _(CFG, DEVICE, F, H, MEAN, STD, W, autocast, copy_state, np, time, torch):
    # ================================ training and scoring ================================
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
            th = th + torch.empty(len(idx), 2, 1, 1).uniform_(-0.1, 0.1)       # small thermal calibration drift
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
        """Full image, padded to a multiple of 32 (reflect), class map [H, W] and the mean thermal gate per scale."""
        rgb, th, _pr, _y = tensors(D, [n])
        ph, pw = -(-H // 32) * 32 - H, -(-W // 32) * 32 - W
        rgb = F.pad(rgb, (0, pw, 0, ph), mode="reflect")
        th = F.pad(th, (0, pw, 0, ph), mode="reflect")
        pr = torch.tensor([present], device=DEVICE, dtype=torch.float32)
        if present[1] == 0:
            th = torch.zeros_like(th)
        with autocast():
            out = model(rgb, th, pr)
        pred = out["logits"].float()[0, :, :H, :W].argmax(0)
        gates = [float(g[:, 1].float().mean()) if g is not None and g.shape[1] > 1 else np.nan
                 for g in (out["gates"] or [])]
        return pred, gates

    def confusion(pred, y):
        return torch.bincount(y.flatten() * 3 + pred.flatten(), minlength=9).view(3, 3).cpu().numpy()

    def scores(cm):
        cm = np.asarray(cm, np.float64)
        tp = np.diag(cm)
        iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
        prec, rec = tp[2] / max(cm[:, 2].sum(), 1), tp[2] / max(cm[2].sum(), 1)
        return {"IoU water/soil": iou[0], "IoU rice": iou[1], "IoU weed": iou[2], "mIoU (3 classes)": iou.mean(),
                "plant mIoU": (iou[1] + iou[2]) / 2, "weed precision": prec, "weed recall": rec,
                "weed F1": 2 * prec * rec / max(prec + rec, 1e-9), "pixel accuracy": tp.sum() / max(cm.sum(), 1)}

    def plant_calls(lab, y, pred):
        """(truth, call) per numbered plant: truth 1 rice / 2 weed by majority of its truth pixels; call 0 = missed
        (< plant_min_share of its pixels called plant), else rice or weed by majority."""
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
        return out

    def plant_scores(calls):
        a = np.array(calls).reshape(-1, 2)
        weed, rice = a[a[:, 0] == 2], a[a[:, 0] == 1]
        return {"plants": len(a), "weed plants": len(weed),
                "weed plants found": float((weed[:, 1] == 2).mean()) if len(weed) else np.nan,
                "rice plants called weed": float((rice[:, 1] == 2).mean()) if len(rice) else np.nan,
                "plants missed": float((a[:, 1] == 0).mean()) if len(a) else np.nan,
                "plant accuracy": float((a[:, 0] == a[:, 1]).mean()) if len(a) else np.nan}

    def score_set(model, D, idx, present=(1.0, 1.0)):
        cm = np.zeros((3, 3), np.int64)
        for n in idx:
            pred, _g = predict(model, D, n, present)
            cm += confusion(pred, torch.from_numpy(D["y"][n].astype(np.int64)).to(DEVICE))
        return scores(cm)

    def train(model, D, tr, va, seed, drop=0.0, log=print):
        """AdamW + one-cycle, cross-entropy (class weights) + Dice. Each epoch: plant mIoU on the validation images
        and on 8 clean training images (fit check). The best validation epoch is kept; early stop after `patience`."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model.to(DEVICE)
        bs = max(2, min(CFG["batch"], len(tr)))
        steps = max(1, (2 * len(tr)) // bs)                  # two random crops per image per epoch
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
            v = score_set(model, D, va)["plant mIoU"]
            t = score_set(model, D, chk)["plant mIoU"]
            hist.append({"epoch": ep + 1, "train_loss": tot / steps, "train_score": t, "val_score": v,
                         "seconds": round(time.time() - t0, 1)})
            if (ep + 1) % 10 == 0 or ep == 0:
                log(f"    epoch {ep + 1}/{CFG['epochs']} loss {tot / steps:.3f} train {t:.3f} val {v:.3f} ({time.time() - t0:.0f}s)")
            if v > best or best_state is None:
                best, best_state, since = v, copy_state(model), 0
            else:
                since += 1
                if since >= CFG["patience"]:
                    log(f"    early stop at epoch {ep + 1}: no validation gain for {CFG['patience']} epochs")
                    break
        model.load_state_dict(best_state)
        model.history = hist
        b = max(hist, key=lambda h: h["val_score"])
        gap = b["train_score"] - b["val_score"]
        verdict = ("overfitting" if gap > CFG["overfit_gap"] else
                   "underfitting" if b["train_score"] < CFG["underfit"] else "ok")
        model.fit = {"best_epoch": b["epoch"], "epochs_run": len(hist), "train_score": b["train_score"],
                     "val_score": b["val_score"], "gap": gap, "verdict": verdict, "train_s": round(time.time() - t0, 1)}
        return model.eval()

    return confusion, plant_calls, plant_scores, predict, scores, train


@app.cell
def _():
    def copy_state(model):
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return (copy_state,)


@app.cell
def _(ADIR, CFG, DEVICE, IDS, LAB_T, LAB_V, N, OUT_DIR, RGB, ScoutFusion, TH_RAW, UNet, Y_T, Y_V, calibrate, confusion,
      latency_ms, n_params, np, pd, plant_calls, predict, thermal_channels, time, torch, train, traceback, warp_temp):
    # ================================ the experiment: 5 folds x every model ================================
    def _go():
        U, S = CFG["unet_encoder"], CFG["scout_encoder"]
        # key, display name, family, table, builder, data ('vis' aligned / 'raw' no correction / 'th' thermal frame),
        # thermal dropout in training, tests (suffix, present flags)
        ON, OFF = ("", (1.0, 1.0)), (" · thermal camera off", (1.0, 0.0))
        SPECS = [
            ("T1", "T1 U-Net CNN · RGB", "traditional", "main", lambda: UNet(3, U, ("rgb",), CFG["unet_pretrained"]), "vis", 0.0, [ON]),
            ("T2", "T2 U-Net CNN · RGB + thermal stacked", "traditional", "main",
             lambda: UNet(3, U, ("rgb", "thermal"), CFG["unet_pretrained"]), "vis", 0.0, [ON, OFF]),
            ("T3", "T3 U-Net CNN · thermal only", "traditional", "main",
             lambda: UNet(3, U, ("thermal",), CFG["unet_pretrained"]), "th", 0.0, [ON]),
            ("P1", "P1 SCOUT-Fusion · RGB + thermal", "proposed", "main", lambda: ScoutFusion(3, S), "vis", CFG["thermal_drop"], [ON, OFF]),
            ("A1", "P1 without the thermal branch (RGB only)", "ablation", "ablation",
             lambda: ScoutFusion(3, S, use_thermal=False), "vis", 0.0, [ON]),
            ("A2", "P1 without the alignment correction", "ablation", "ablation", lambda: ScoutFusion(3, S), "raw", CFG["thermal_drop"], [ON]),
            ("A3", "P1 with plain averaging instead of gates", "ablation", "ablation",
             lambda: ScoutFusion(3, S, fusion="sum"), "vis", CFG["thermal_drop"], [ON]),
        ]
        SPECS = [s for s in SPECS if not CFG.get("only") or s[0] in CFG["only"]]
        FOLDS = np.array_split(np.arange(N), CFG["folds"])        # blocks in file order
        EXAMPLES = sorted({int(f[len(f) // 2]) for f in FOLDS})[:4]

        RUNS = []           # one row per (variant, fold)
        PER_IMG = {}        # variant -> {image index: 3x3 confusion}
        CALLS = {}          # variant -> list of (truth, call)
        GATES = []          # P1 thermal gate share per scale per test image
        HIST = []
        FIT = []
        PREDS = {}          # (variant, image index) -> class map, for the example figure
        CALIB = []
        COST = {}
        KEEP_STATE = {}
        t_all = time.time()
        for f, te in enumerate(FOLDS):
            rest = np.setdiff1d(np.arange(N), te)
            step = max(1, len(rest) // CFG["val_images"])
            va = rest[::step][:CFG["val_images"]]
            tr = np.setdiff1d(rest, va)
            M, inl, npair = calibrate(rest)
            CALIB.append({"fold": f + 1, "test_images": f"{IDS[te[0]]}-{IDS[te[-1]]}", "plant pairs": npair, "inliers": inl,
                          "homography": np.array2string(np.round(M, 4), separator=",").replace("\n", "")})
            th_vis = thermal_channels(warp_temp(M))
            DATA = {"vis": {"rgb": RGB, "th": th_vis, "y": Y_V, "lab": LAB_V},
                    "raw": {"rgb": RGB, "th": TH_RAW, "y": Y_V, "lab": LAB_V},
                    "th": {"rgb": RGB, "th": TH_RAW, "y": Y_T, "lab": LAB_T}}
            print(f"fold {f + 1}/{len(FOLDS)}: test images {IDS[te[0]]}-{IDS[te[-1]]}, train {len(tr)}, val {len(va)}; "
                  f"alignment from {npair} plant pairs ({inl} kept)")
            for key, name, fam, table, make, dkey, drop, tests in SPECS:
                D = DATA[dkey]
                try:
                    print(f"  {name}")
                    m = train(make(), D, tr, va, CFG["seed"] + 100 * f, drop, log=print)
                    if key not in COST:
                        COST[key] = {"params_M": n_params(m), "ms_per_image": latency_ms(m)}
                    FIT.append({"model": name, "fold": f + 1} | m.fit)
                    HIST += [{"model": name, "fold": f + 1} | h for h in m.history]
                    for suf, present in tests:
                        var = name + suf
                        cm_f = np.zeros((3, 3), np.int64)
                        for n in te:
                            pred, gates = predict(m, D, int(n), present)
                            y = torch.from_numpy(D["y"][n].astype(np.int64)).to(DEVICE)
                            cm = confusion(pred, y)
                            cm_f += cm
                            PER_IMG.setdefault(var, {})[int(n)] = cm
                            pn = pred.cpu().numpy().astype(np.uint8)
                            CALLS.setdefault(var, []).extend(plant_calls(D["lab"][n], D["y"][n], pn))
                            if key == "P1" and present[1] == 1.0 and gates:
                                GATES.append({"fold": f + 1, "image": IDS[n]} | {f"scale 1/{4 * 2 ** l}": g for l, g in enumerate(gates)})
                            if int(n) in EXAMPLES and key in ("T1", "T2", "T3", "P1") and not suf:
                                PREDS[(key, int(n))] = pn
                        RUNS.append({"key": key + ("-off" if suf else ""), "model": var, "family": fam, "table": table,
                                     "fold": f + 1, "cm": cm_f})
                    if f == 0 and key in ("T1", "T2", "P1"):
                        KEEP_STATE[key] = ({k: v.detach().cpu() for k, v in m.state_dict().items()}, M)
                    del m
                    if DEVICE == "cuda":
                        torch.cuda.empty_cache()
                except Exception:
                    traceback.print_exc()
                    print(f"  {name} failed on fold {f + 1}; it is left out of the tables")
        print(f"all folds done in {(time.time() - t_all) / 60:.1f} min")
        pd.DataFrame(CALIB).to_csv(ADIR / "alignment_per_fold.csv", index=False)
        pd.DataFrame(HIST).to_csv(ADIR / "training_log.csv", index=False)
        pd.DataFrame(FIT).to_csv(ADIR / "fit_check.csv", index=False)
        pd.DataFrame(GATES).to_csv(ADIR / "P1_thermal_gate_share.csv", index=False)
        for _k, (_sd, _M) in KEEP_STATE.items():
            torch.save({"state_dict": _sd, "homography_thermal_to_visible": _M, "config": CFG}, OUT_DIR / f"{_k}_fold1.pt")
        return CALIB, CALLS, COST, EXAMPLES, FIT, FOLDS, GATES, HIST, KEEP_STATE, PER_IMG, PREDS, RUNS, SPECS,
    CALIB, CALLS, COST, EXAMPLES, FIT, FOLDS, GATES, HIST, KEEP_STATE, PER_IMG, PREDS, RUNS, SPECS, = _go()
    return CALIB, CALLS, COST, EXAMPLES, FIT, FOLDS, GATES, HIST, KEEP_STATE, PER_IMG, PREDS, RUNS, SPECS


@app.cell
def _(ADIR, CALLS, CFG, COST, FIT, GATES, PER_IMG, RUNS, SPECS, mo, np, pd, plant_scores, scores):
    # ================================ result tables ================================
    def _go():
        _rows = []
        _seen = []
        for r in RUNS:
            if r["model"] not in _seen:
                _seen.append(r["model"])
        for var in _seen:
            rs = [r for r in RUNS if r["model"] == var]
            cm = sum(r["cm"] for r in rs)
            fold_w = [scores(r["cm"])["IoU weed"] for r in rs]
            fold_m = [scores(r["cm"])["mIoU (3 classes)"] for r in rs]
            key = rs[0]["key"].replace("-off", "")
            _rows.append({"key": rs[0]["key"], "model": var, "family": rs[0]["family"], "table": rs[0]["table"],
                          "folds": len(rs)} | scores(cm) | {"IoU weed sd over folds": float(np.std(fold_w)),
                                                           "mIoU sd over folds": float(np.std(fold_m))}
                         | plant_scores(CALLS[var]) | COST.get(key, {}))
        ALL = pd.DataFrame(_rows)
        ALL.to_csv(ADIR / "results_all.csv", index=False)
        PER_FOLD = pd.DataFrame([{"model": r["model"], "fold": r["fold"]} | scores(r["cm"]) for r in RUNS])
        PER_FOLD.to_csv(ADIR / "results_per_fold.csv", index=False)

        def simple(df):
            out = pd.DataFrame({
                "Model": df.model,
                "Rice IoU": df["IoU rice"].round(3),
                "Weed IoU": [f"{a:.3f} ± {b:.3f}" for a, b in zip(df["IoU weed"], df["IoU weed sd over folds"])],
                "Mean IoU": df["mIoU (3 classes)"].round(3),
                "Weed F1": df["weed F1"].round(3),
                "Weed plants found": df["weed plants found"].map(lambda v: f"{v:.0%}" if v == v else ""),
                "Rice plants called weed": df["rice plants called weed"].map(lambda v: f"{v:.0%}" if v == v else ""),
            })
            return out

        MAIN = simple(ALL[ALL.table == "main"])
        MAIN.to_csv(ADIR / "table_main.csv", index=False)
        _p1 = ALL[ALL.key == "P1"]
        ABL = ALL[(ALL.table == "ablation") | (ALL.key == "P1")].copy()
        if len(_p1):
            ABL["Weed IoU change vs P1"] = (ABL["IoU weed"] - float(_p1["IoU weed"].iloc[0])).round(3)
            ABL["Mean IoU change vs P1"] = (ABL["mIoU (3 classes)"] - float(_p1["mIoU (3 classes)"].iloc[0])).round(3)
        ABLT = ABL[["model", "IoU rice", "IoU weed", "mIoU (3 classes)"] +
                   [c for c in ("Weed IoU change vs P1", "Mean IoU change vs P1") if c in ABL]].round(3)
        ABLT.to_csv(ADIR / "table_ablation.csv", index=False)
        SPEED = ALL[~ALL.key.str.endswith("-off")][["model", "params_M", "ms_per_image"]].dropna().round(2)
        SPEED.to_csv(ADIR / "table_speed.csv", index=False)

        # paired bootstrap over test images: P1 minus each traditional model
        def boot(a, b, metric, B):
            common = sorted(set(PER_IMG[a]) & set(PER_IMG[b]))
            ca = np.stack([PER_IMG[a][i].ravel() for i in common]).astype(np.float64)
            cb = np.stack([PER_IMG[b][i].ravel() for i in common]).astype(np.float64)
            rng = np.random.default_rng(CFG["seed"])
            w = rng.multinomial(len(common), np.full(len(common), 1 / len(common)), size=B).astype(np.float64)
            def met(c):
                c = c.reshape(-1, 3, 3)
                tp = np.diagonal(c, axis1=1, axis2=2)
                iou = tp / np.maximum(c.sum(1) + c.sum(2) - tp, 1)
                return iou[:, 2] if metric == "IoU weed" else iou.mean(1)
            d = met(w @ ca) - met(w @ cb)
            full = met(ca.sum(0, keepdims=True))[0] - met(cb.sum(0, keepdims=True))[0]
            return {"difference": full, "95% CI low": np.percentile(d, 2.5), "95% CI high": np.percentile(d, 97.5),
                    "share of resamples > 0": float((d > 0).mean()), "test images": len(common)}

        _names = {s[0]: s[1] for s in SPECS}
        _B = []
        if "P1" in _names and _names["P1"] in PER_IMG:
            for k in ("T1", "T2", "A1", "A2", "A3"):
                if k in _names and _names[k] in PER_IMG:
                    for metric in ("IoU weed", "mIoU (3 classes)"):
                        _B.append({"comparison": f"P1 minus {_names[k]}", "metric": metric} | boot(_names["P1"], _names[k], metric, CFG["boot"]))
        BOOT = pd.DataFrame(_B)
        BOOT.to_csv(ADIR / "bootstrap_P1_vs_others.csv", index=False)
        GATE_SUM = pd.DataFrame(GATES).drop(columns=["fold", "image"], errors="ignore").mean().rename("mean thermal gate share").reset_index() \
            if GATES else pd.DataFrame()
        GATE_SUM.to_csv(ADIR / "P1_thermal_gate_summary.csv", index=False)
        FITT = pd.DataFrame(FIT)
        _fitsum = FITT.groupby("model").agg(train=("train_score", "mean"), val=("val_score", "mean"), gap=("gap", "mean"),
                                            best_epoch=("best_epoch", "median"),
                                            verdicts=("verdict", lambda v: ", ".join(f"{k} {n}" for k, n in v.value_counts().items()))
                                            ).reset_index() if len(FITT) else pd.DataFrame()
        _fitsum.to_csv(ADIR / "fit_check_summary.csv", index=False)
        _view = mo.vstack([mo.md("## Results (all 5 folds pooled; every image tested once)"), mo.ui.table(MAIN, selection=None),
                   mo.md("**Ablations of P1**"), mo.ui.table(ABLT, selection=None),
                   mo.md("**Is the difference real?** Paired bootstrap over test images"), mo.ui.table(BOOT.round(3), selection=None),
                   mo.md("**Size and speed** (one full image, batch 1)"), mo.ui.table(SPEED, selection=None),
                   mo.md("**Where P1 listens to the thermal camera** (mean gate share; 0.5 = equal to RGB)"),
                   mo.ui.table(GATE_SUM.round(3), selection=None),
                   mo.md("**Fit check** (plant mIoU on training vs validation images at the kept epoch)"),
                   mo.ui.table(_fitsum.round(3), selection=None)])
        return ABLT, ALL, BOOT, GATE_SUM, MAIN, PER_FOLD, SPEED, _view,
    ABLT, ALL, BOOT, GATE_SUM, MAIN, PER_FOLD, SPEED, _view, = _go()
    _view
    return ABLT, ALL, BOOT, GATE_SUM, MAIN, PER_FOLD, SPEED


@app.cell
def _(ALL, EXAMPLES, FDIR, HIST, IDS, PREDS, RGB, SPECS, Y_T, Y_V, mo, np, pd, plt):
    # ================================ figures ================================
    def _go():
        _cols = np.array([[0, 0, 0], [0, 200, 0], [230, 0, 0]], np.uint8)
        _m = ALL[ALL.table == "main"]
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(_m))
        ax.bar(x - 0.2, _m["IoU rice"], 0.4, label="rice IoU", color="#5a9e4b")
        ax.bar(x + 0.2, _m["IoU weed"], 0.4, yerr=_m["IoU weed sd over folds"], label="weed IoU (± sd over folds)", color="#c8493a",
               capsize=3)
        ax.set_xticks(x, [m.replace(" · ", "\n") for m in _m.model], fontsize=7)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.set_title("Rice and weed IoU, 5-fold test")
        fig.tight_layout()
        fig.savefig(FDIR / "fig_results_bar.png", dpi=130)
        plt.close(fig)

        _keys = [k for k in ("T1", "T2", "T3", "P1") if any((k, n) in PREDS for n in EXAMPLES)]
        _name = {s[0]: s[1] for s in SPECS}
        if EXAMPLES and _keys:
            fig, ax = plt.subplots(len(EXAMPLES), 2 + len(_keys), figsize=(3.2 * (2 + len(_keys)), 2.3 * len(EXAMPLES)), squeeze=False)
            for r, n in enumerate(EXAMPLES):
                ax[r, 0].imshow(RGB[n]); ax[r, 0].set_title(f"image {IDS[n]}", fontsize=8)
                ax[r, 1].imshow(_cols[Y_V[n]]); ax[r, 1].set_title("truth", fontsize=8)
                for c, k in enumerate(_keys):
                    if (k, n) in PREDS:
                        ax[r, 2 + c].imshow(_cols[PREDS[(k, n)]])
                    ax[r, 2 + c].set_title(_name[k].split(" · ")[0] + (" (thermal frame)" if k == "T3" else ""), fontsize=8)
                for a in ax[r]:
                    a.axis("off")
            fig.tight_layout()
            fig.savefig(FDIR / "fig_predictions.png", dpi=110)
            plt.close(fig)

        _h = pd.DataFrame(HIST)
        if len(_h):
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
            for k, a in zip(("T1", "P1"), ax):
                for (fold, g) in _h[_h.model == _name.get(k)].groupby("fold"):
                    a.plot(g.epoch, g.val_score, lw=1, label=f"val fold {fold}")
                    a.plot(g.epoch, g.train_score, lw=0.8, ls="--", color=a.lines[-1].get_color())
                a.set_title(f"{_name.get(k, k)}: val (solid) and train (dashed)", fontsize=8)
                a.set_xlabel("epoch")
            ax[0].set_ylabel("plant mIoU")
            ax[0].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(FDIR / "fig_learning_curves.png", dpi=120)
            plt.close(fig)
        _figs = [p for p in ("fig_results_bar.png", "fig_predictions.png", "fig_learning_curves.png") if (FDIR / p).exists()]
        _view = mo.vstack([mo.md("## Figures")] + [mo.image(str(FDIR / p)) for p in _figs])
        return _view,
    _view, = _go()
    _view
    return


@app.cell
def _(ADIR, ALIGN, ALL, BOOT, CFG, GATE_SUM, TEMP_SUMMARY, mo, pd):
    # ================================ findings (plain sentences with the numbers) ================================
    def _go():
        def g(key, col):
            r = ALL[ALL.key == key]
            return float(r[col].iloc[0]) if len(r) else float("nan")

        F_ = []
        _trad = ALL[(ALL.family == "traditional") & (~ALL.key.str.endswith("-off")) & (ALL.key != "T3")]
        if len(_trad) and (ALL.key == "P1").any():
            bt = _trad.sort_values("IoU weed").iloc[-1]
            F_.append(f"Weed IoU: P1 SCOUT-Fusion {g('P1', 'IoU weed'):.3f} against the best traditional CNN ({bt.model}) "
                      f"{bt['IoU weed']:.3f}. Rice IoU {g('P1', 'IoU rice'):.3f} against {bt['IoU rice']:.3f}.")
            b = BOOT[(BOOT.comparison.str.contains(bt.model, regex=False)) & (BOOT.metric == "IoU weed")]
            if len(b):
                b = b.iloc[0]
                F_.append(f"Paired bootstrap over test images, P1 minus {bt.model}, weed IoU: {b.difference:+.3f} "
                          f"(95% CI {b['95% CI low']:+.3f} to {b['95% CI high']:+.3f}).")
            F_.append(f"Weed plants found: P1 {g('P1', 'weed plants found'):.0%}, {bt.model} {bt['weed plants found']:.0%}; "
                      f"rice plants wrongly called weed: P1 {g('P1', 'rice plants called weed'):.0%}, {bt.model} "
                      f"{bt['rice plants called weed']:.0%}.")
        if (ALL.key == "T1").any() and (ALL.key == "T2").any():
            F_.append(f"Thermal stacked into the traditional CNN: weed IoU {g('T1', 'IoU weed'):.3f} (RGB) -> "
                      f"{g('T2', 'IoU weed'):.3f} (RGB + thermal).")
        if (ALL.key == "A1").any() and (ALL.key == "P1").any():
            F_.append(f"Thermal inside SCOUT: weed IoU {g('A1', 'IoU weed'):.3f} without the thermal branch -> "
                      f"{g('P1', 'IoU weed'):.3f} with it.")
        if (ALL.key == "P1-off").any():
            F_.append(f"Thermal camera off at test time: P1 weed IoU {g('P1-off', 'IoU weed'):.3f} "
                      f"(with thermal {g('P1', 'IoU weed'):.3f}); T2 {g('T2-off', 'IoU weed'):.3f} "
                      f"(with thermal {g('T2', 'IoU weed'):.3f}).")
        if (ALL.key == "T3").any():
            F_.append(f"Thermal alone (T3): rice IoU {g('T3', 'IoU rice'):.3f}, weed IoU {g('T3', 'IoU weed'):.3f}.")
        if (ALL.key == "A2").any():
            F_.append(f"Without the alignment correction: P1 weed IoU {g('A2', 'IoU weed'):.3f} (with it {g('P1', 'IoU weed'):.3f}).")
        if (ALL.key == "A3").any():
            F_.append(f"Plain averaging instead of gates: weed IoU {g('A3', 'IoU weed'):.3f} (gates {g('P1', 'IoU weed'):.3f}).")
        if len(GATE_SUM):
            F_.append("P1's thermal gate share by scale: " + ", ".join(f"{r['index']} {r['mean thermal gate share']:.2f}"
                                                                  for _, r in GATE_SUM.iterrows()) + ".")
        _t = TEMP_SUMMARY.set_index("comparison")
        F_.append(f"Temperature: weed minus rice, median {_t.loc['weed minus rice', 'median_C']:+.2f} deg C per image "
                  f"(weed warmer in {_t.loc['weed minus rice', 'share_of_images_warmer']:.0%} of images); rice minus water/soil "
                  f"{_t.loc['rice minus water/soil', 'median_C']:+.2f} deg C.")
        _a = ALIGN.set_index("correction")
        F_.append(f"Camera alignment: {_a.iloc[0, 0]:.0%} of visible plant pixels lie on a thermal plant pixel without "
                  f"correction, {_a.iloc[1, 0]:.0%} with the fixed rig correction, {_a.iloc[1, 2]:.0%} within 6 px.")
        FINDINGS = F_
        (ADIR / "findings.md").write_text("# Findings\n\n" + "\n".join(f"- {s}" for s in F_) + "\n", encoding="utf-8")
        _view = mo.md("## Findings\n\n" + "\n".join(f"- {s}" for s in F_))
        return FINDINGS, _view,
    FINDINGS, _view, = _go()
    _view
    return (FINDINGS,)


@app.cell
def _(CFG, H, KEEP_STATE, OUT_DIR, ScoutFusion, W, json, mo, np, torch, traceback):
    # ================================ ONNX export of P1 (fold 1 model) for the Jetson ================================
    def export():
        if "P1" not in KEEP_STATE:
            return None
        sd, M = KEEP_STATE["P1"]
        m = ScoutFusion(3, CFG["scout_encoder"], pretrained=False)
        m.load_state_dict(sd)
        m.eval()

        class Wrap(torch.nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, rgb, thermal, present):
                return self.net(rgb, thermal, present)["logits"].softmax(1)

        w = Wrap(m).eval()
        ph, pw = -(-H // 32) * 32, -(-W // 32) * 32
        args = (torch.randn(1, 3, ph, pw), torch.randn(1, 2, ph, pw), torch.ones(1, 2))
        path = OUT_DIR / "scout_iran_P1.onnx"
        try:
            torch.onnx.export(w, args, str(path), input_names=["rgb", "thermal", "present"], output_names=["probs"],
                              opset_version=18, dynamo=True)
        except Exception as e:
            print("dynamo export failed, legacy exporter:", repr(e)[:120])
            torch.onnx.export(w, args, str(path), input_names=["rgb", "thermal", "present"], output_names=["probs"],
                              opset_version=17, dynamo=False)
        import onnxruntime as ort
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = w(*args).numpy()
        out = sess.run(None, {i.name: a.numpy() for i, a in zip(sess.get_inputs(), args)})[0]
        cfg = {"inputs": {"rgb": f"[1,3,{ph},{pw}] RGB/255 then ImageNet mean/std (pad the {W}x{H} image)",
                          "thermal": f"[1,2,{ph},{pw}] thermal in the visible frame: (T - image median)/3, (T - 35)/5, deg C",
                          "present": "[1,2] flags rgb, thermal (0 = thermal camera off)"},
               "output": "probs [1,3,H,W]: water/soil, rice, weed",
               "homography_thermal_to_visible": np.asarray(M).tolist(),
               "trained_on": "Visible-thermal database of rice field (Mendeley 9xg52j8tmw), fold 1 training images",
               "encoder": CFG["scout_encoder"], "max_abs_error_vs_pytorch": float(np.abs(out - ref).max())}
        (OUT_DIR / "scout_iran_P1_config.json").write_text(json.dumps(cfg, indent=2))
        return cfg

    try:
        ONNX_INFO = export()
    except Exception:
        traceback.print_exc()
        ONNX_INFO = None
    mo.md(f"**Exported** `scout_iran_P1.onnx` (max difference from PyTorch {ONNX_INFO['max_abs_error_vs_pytorch']:.1e})."
          if ONNX_INFO else "ONNX export skipped.")
    return (ONNX_INFO,)


@app.cell
def _(ADIR, ALL, CFG, DEVICE, FINDINGS, MODE, ONNX_INFO, OUT_DIR, Path, T_START, json, mo, platform, time, timm,
      torch, zipfile):
    # ================================ results zip + download (everything needed to analyse this run) ================
    def write_run_info():
        info = {"notebook": "07_iran_rgb_thermal_weeds", "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                "minutes_total": round((time.time() - T_START) / 60, 1), "mode": MODE, "device": DEVICE,
                "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
                "python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                "marimo": mo.__version__, "config": CFG, "models_scored": ALL.model.tolist(),
                "onnx_exported": ONNX_INFO is not None, "findings": FINDINGS}
        (ADIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    def results_zip():
        zp = OUT_DIR.parent / f"scout_results_iran_{time.strftime('%Y%m%d-%H%M')}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and p.suffix not in {".pt", ".onnx", ".data"}:
                    z.write(p, Path("scout_iran_outputs") / p.relative_to(OUT_DIR))
        return zp

    def models_zip():                                      # built only when the button is clicked
        zp = OUT_DIR.parent / "scout_iran_models.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and (p.suffix in {".pt", ".onnx", ".data"} or p.name.endswith("_config.json")):
                    z.write(p, Path("scout_iran_models") / p.relative_to(OUT_DIR))
        return zp.read_bytes()

    write_run_info()
    RESULTS_ZIP = results_zip()
    mo.vstack([mo.md(f"## Download results\n`{RESULTS_ZIP.name}` ({RESULTS_ZIP.stat().st_size / 1e6:.1f} MB): every table, "
                     "training log, fit check, figure and `analysis/run_info.json`. Browsers only download after a click, "
                     "so press the button once; then on your PC run `python 08_Code_Notebooks/tools/fetch_results.py`."),
               mo.hstack([mo.download(data=RESULTS_ZIP.read_bytes(), filename=RESULTS_ZIP.name, mimetype="application/zip",
                                      label="Download results (zip)"),
                          mo.download(data=models_zip, filename="scout_iran_models.zip", mimetype="application/zip",
                                      label="Download models + ONNX (zip)")], justify="start")])
    return (RESULTS_ZIP,)


if __name__ == "__main__":
    app.run()
