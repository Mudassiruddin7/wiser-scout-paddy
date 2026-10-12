# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.20",
#     "torch>=2.7",
#     "torchvision>=0.22",
#     "timm>=1.0.20",
#     "numpy>=1.26",
#     "pandas>=2.0",
#     "scipy>=1.11",
#     "scikit-learn>=1.4",
#     "matplotlib>=3.8",
#     "pillow>=10",
#     "opencv-python-headless>=4.9",
#     "pyproj>=3.6",
#     "rasterio>=1.3",
#     "shapely>=2.0",
#     "folium>=0.16",
#     "simplekml>=1.3",
#     "onnx>=1.16",
#     "onnxscript>=0.3",
#     "onnxruntime>=1.18",
#     "gdown>=5.2",
# ]
# ///
"""SCOUT-Hyderabad: the TiHAN multispectral paddy flight over Rajendranagar (Hyderabad, Telangana), analysed with the same
strategy as notebook 04: data checks, slabs, traditional vs proposed models with an ablation, a spatial hold-out,
overfitting checks, geotagged map, ONNX export for the Jetson and a results zip. No buttons.

molab:     upload `tihan_pack.zip` next to this notebook (made by running it once on the PC that has the raw TIFFs), or set
           SCOUT_TIHAN_URL to a Google Drive share link of that zip; then "Run all".
terminal:  python 05_tihan_hyderabad_multispectral.py      (SCOUT_MODE=smoke for a quick CPU check)
"""

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import copy
    import io
    import json
    import math
    import os
    import re
    import shutil
    import time
    import traceback
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from scipy import ndimage as ndi
    import timm
    T_START = time.time()
    return (F, Image, Path, T_START, ThreadPoolExecutor, copy, io, json, math, mo, ndi, nn, np, os, pd, plt, re, shutil,
            time, timm, torch, traceback, zipfile)


@app.cell
def _(mo):
    mo.md(r"""
    # SCOUT-Hyderabad: TiHAN multispectral paddy flight

    **What the data is.** One drone flight on 17 Sep 2019 (08:00-08:18 IST, Kharif) over a paddy trial plot of about
    40 × 45 m at **Rajendranagar, Hyderabad, Telangana** (17.323 N, 78.410 E, the research farms around ICAR-IIRR),
    shared by TiHAN (IIT Hyderabad). Camera: **MicaSense RedEdge**, five narrow bands (blue 475, green 560, red 668,
    red-edge 717, near-infrared 840 nm), 1280 × 960 px, about 315 captures from 5-10 m above the crop, with the
    calibration panel photographed at the end and the camera's own logs.

    **What it is not.** It has **no labels** (no pests, diseases or deficiencies marked) and **no thermal band** (the
    RedEdge has none). So this notebook cannot score pest detection. It answers the questions the data can answer:

    | Step | Question |
    |---|---|
    | **1** data and checks | Is every capture complete, calibrated, aligned and geolocated? |
    | **2** targets from physics | Vegetation (NDVI) and low-vigour canopy (low NDRE, the red-edge chlorophyll index) for every pixel |
    | **3** traditional vs proposed | Can SCOUT's **RGB** camera find what the multispectral bands see? Colour-index rules, random forest and a CNN against P1 (DINOv3 encoder), with a frozen-encoder ablation, tested on blocks of the field the models never saw |
    | **4** is it real? | Train vs test gap, learning curves; how much of the red-edge signal RGB carries at all (R²) |
    | **5** map | Low-vigour patches → lat/lon, with each capture's heading checked against image matching |
    | **6** Jetson | The RGB model exported with the same interface as notebook 04, so `jetson/scout_pipeline_infer.py` runs it |

    **Crop stage.** In Telangana, Kharif paddy is transplanted in July-August, so mid-September is roughly 30-60 days after
    transplanting (tillering), when the team's table (02 documents) lists stem borer, leaf folder, BPH, BLB and sheath
    blight as the problems to watch.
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
    DATA_DIR = Path(os.environ.get("SCOUT_DATA", "scout_tihan_data")).resolve()
    OUT_DIR = Path(os.environ.get("SCOUT_OUT", "scout_tihan_outputs")).resolve()
    ADIR = OUT_DIR / "analysis"
    for _d in (DATA_DIR, ADIR, OUT_DIR / "geotags"):
        _d.mkdir(parents=True, exist_ok=True)
    # >>> On molab: paste the Google Drive share link of tihan_pack.zip here (Drive: Share -> General access ->
    # >>> "Anyone with the link"). The notebook downloads it itself; no login or token is needed.
    _TIHAN_PACK_URL = ""
    _nb_dir = Path(mo.notebook_dir() or Path.cwd())
    _raw_default = _nb_dir.parent / "05_Datasets" / "Agri" / "Paddy" / "paddy_season4_RededgeMultispectral_20190917_05m"
    CFG = dict(
        seed=11,
        raw_dir=os.environ.get("SCOUT_TIHAN", str(_raw_default)),     # the raw TIFF folder (on the PC)
        pack=os.environ.get("SCOUT_TIHAN_PACK", "tihan_pack.zip"),    # the compact pack (made from the raw folder)
        pack_url=os.environ.get("SCOUT_TIHAN_URL", _TIHAN_PACK_URL),  # Google Drive share link of the pack
        max_captures=60 if SMOKE else 0,
        size=(256, 192), margin=8,          # working size per capture and crop after band alignment -> 240 x 176
        ref_band=1,                         # bands aligned to green (MicaSense's own choice)
        # captures this far below the flight's median height are ground/panel shots. 3 m (until 6 Oct) also caught two low
        # in-flight captures (IMG_0320, IMG_0323); the real panel shots, IMG_0353-0355 after landing, sit about 9 m lower
        panel_alt_drop_m=5.0,
        panel_hand_height_m=1.0,            # the panel shots were taken about 1 m above the ground
        veg_index="ndvi", low_pct=25,       # low-vigour canopy = vegetation with NDRE in the plot's lowest 25%
        grid=3, test_blocks=2, val_blocks=1, buffer_m=3.0,
        encoder=os.environ.get("SCOUT_ENCODER", "tiny" if SMOKE else "convnext_tiny.dinov3_lvd1689m"),
        crop=96 if SMOKE else 160, epochs=1 if SMOKE else 30, batch=4 if SMOKE else 16, lr=3e-4,
        rf_pixels=20_000 if SMOKE else 300_000, min_patch_m2=0.05,
        # fit guard (as in notebook 04): overfitting = train IoU above validation IoU by more than overfit_gap; underfitting
        # = train IoU below underfit_seg. A failing run is retrained once (overfitting: CutMix copy-paste + weight EMA +
        # weight decay 1e-2; underfitting: 1.5x the epochs); the better validation IoU is kept. patience 0 = a third
        fit_guard=True, overfit_gap=0.10, underfit_seg=0.55, patience=0,
    )
    CFG.update(json.loads(os.environ.get("SCOUT_CFG", "{}")))
    _gpu = torch.cuda.get_device_name(0) if GPU else "none (CPU)"
    mo.vstack([mo.md(f"### Settings\nMode **{MODE}** on **{_gpu}**; visual encoder `{CFG['encoder']}`; data in `{DATA_DIR}`, "
                     f"results in `{OUT_DIR}`."),
               mo.ui.table(pd.DataFrame({"setting": list(CFG), "value": [str(v) for v in CFG.values()]}), selection=None,
                           page_size=8)])
    return ADIR, AMP, CFG, DATA_DIR, DEVICE, GPU, MODE, OUT_DIR, SMOKE


@app.cell
def _(Image, math, np, re):
    # ================================ MicaSense RedEdge: metadata, radiance, reflectance, band alignment ================
    BANDS = ["blue", "green", "red", "nir", "red_edge"]          # file suffixes _1 .. _5

    def xmp_of(path):
        with Image.open(path) as im:
            x = im.tag_v2.get(700)                   # TIFF XMP; Pillow may hand it back as bytes, a tuple or a str
        if isinstance(x, tuple):
            x = b"".join(v if isinstance(v, (bytes, bytearray)) else bytes([v]) if isinstance(v, int) else str(v).encode()
                         for v in x)
        return x.decode("utf-8", "ignore") if isinstance(x, (bytes, bytearray)) else (x or "")

    def xmp_text(x, key):
        """A tag written either as an attribute (key="v") or as an element (<key>v</key>)."""
        m = re.search(rf'{key}="([^"]*)"', x) or re.search(rf"<{key}>([^<]*)</{key}>", x)
        return m.group(1).strip() if m else None

    def xmp_attr(x, key):
        v = xmp_text(x, key)
        try:
            return float(v) if v is not None else None
        except ValueError:
            return None

    def xmp_seq(x, key):
        m = re.search(rf"<{key}>\s*<rdf:Seq>(.*?)</rdf:Seq>", x, re.S)
        return [float(v) for v in re.findall(r"<rdf:li>([^<]+)</rdf:li>", m.group(1))] if m else []

    def band_meta(path):
        """Everything one band file says about itself: radiometric model, sunlight sensor, GPS, attitude."""
        x = xmp_of(path)
        with Image.open(path) as im:
            ex = im.getexif()
            sub, gps = ex.get_ifd(0x8769), ex.get_ifd(0x8825)
            black = ex.get(50714)
            when = ex.get(306)
        dms = lambda v: sum(float(t) / 60 ** i for i, t in enumerate(v))
        return {"band_name": xmp_text(x, "Camera:BandName") or "", "exposure_s": float(sub.get(33434) or 0),
                "gain": float(sub.get(34867) or 100) / 100, "black": float(np.mean(black)) if black else 0.0,
                "rad_cal": xmp_seq(x, "MicaSense:RadiometricCalibration"), "vig_center": xmp_seq(x, "Camera:VignettingCenter"),
                "vig_poly": xmp_seq(x, "Camera:VignettingPolynomial"), "irradiance": xmp_attr(x, "Camera:Irradiance"),
                "focal_mm": xmp_attr(x, "Camera:PerspectiveFocalLength"), "yaw": xmp_attr(x, "DLS:Yaw"),
                "pitch": xmp_attr(x, "DLS:Pitch"), "roll": xmp_attr(x, "DLS:Roll"),
                "pressure_alt": xmp_attr(x, "MicaSense:PressureAlt"),
                "lat": dms(gps[2]) * (-1 if gps.get(1) == "S" else 1) if 2 in gps else np.nan,
                "lon": dms(gps[4]) * (-1 if gps.get(3) == "W" else 1) if 4 in gps else np.nan,
                "gps_alt": float(gps[6]) if 6 in gps else np.nan, "time": str(when)}

    def reflectance(path, md):
        """MicaSense radiometric model: radiance L = V(x,y) * a1/g * (p - black) / (t + a2*y - a3*t*y), p normalised to
        0-1, V the vignetting correction; reflectance = pi * L / (sunlight-sensor irradiance)."""
        with Image.open(path) as im:
            p = np.asarray(im, np.float32) / 65535.0
        h, w = p.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a1, a2, a3 = (md["rad_cal"] + [0, 0, 0])[:3]
        if md["vig_center"] and md["vig_poly"]:
            r = np.hypot(xx - md["vig_center"][0], yy - md["vig_center"][1])
            poly = np.ones_like(r)
            for i, k in enumerate(md["vig_poly"]):
                poly += k * r ** (i + 1)
            v = 1.0 / poly
        else:
            v = 1.0
        t = max(md["exposure_s"], 1e-6)
        rad = v * (a1 or 1.0) / max(md["gain"], 1e-6) * (p - md["black"] / 65535.0) / (t + a2 * yy - a3 * t * yy)
        return (math.pi * rad / max(md["irradiance"] or 1.0, 1e-6)).astype(np.float32)

    def align(bands, ref, init=None):
        """Bands -> one grid. The five lenses sit centimetres apart, so at 5-10 m the bands are shifted by several pixels;
        each band is matched to the reference band with ECC (gradient images, homography), started from `init`."""
        import cv2

        def grad(img):
            g = cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3))
            return g / (np.percentile(g, 99) + 1e-6)
        half = [cv2.resize(b, (b.shape[1] // 2, b.shape[0] // 2), interpolation=cv2.INTER_AREA) for b in bands]
        G = [grad(h) for h in half]
        out, warps, ok = [None] * len(half), [None] * len(half), True
        for k, h in enumerate(half):
            w0 = np.eye(3, dtype=np.float32) if init is None else init[k].astype(np.float32).copy()
            if k == ref:
                out[k], warps[k] = h, np.eye(3, dtype=np.float32)
                continue
            try:
                _cc, w = cv2.findTransformECC(G[ref], G[k], w0, cv2.MOTION_HOMOGRAPHY,
                                              (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), None, 5)
            except cv2.error:
                w, ok = w0, False
            out[k] = cv2.warpPerspective(h, w, (h.shape[1], h.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            warps[k] = w
        return out, warps, ok

    def to_rgb8(ms):
        """Reflectance (5, H, W) -> an ordinary-looking 8-bit RGB picture (red, green, blue bands, gamma 2.2)."""
        rgb = np.stack([ms[2], ms[1], ms[0]])
        return (np.clip(rgb / 0.25, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    return BANDS, align, band_meta, reflectance, to_rgb8


@app.cell
def _(BANDS, CFG, DATA_DIR, Path, SMOKE, ThreadPoolExecutor, align, band_meta, json, mo, np, pd, re, reflectance, shutil,
      to_rgb8, traceback, zipfile):
    # ================================ the data: raw TIFFs -> slabs (or the compact pack on molab) ================================
    STORE = DATA_DIR / "tihan_slabs"
    SIG = json.loads(json.dumps({"v": 1, "size": CFG["size"], "margin": CFG["margin"], "ref": CFG["ref_band"],
                                 "max": CFG["max_captures"]}))          # as stored in info.json (tuples become lists)

    def load_store():
        info = json.loads((STORE / "info.json").read_text())
        if info.get("sig") != SIG:
            return None
        arr = {k: np.load(STORE / f"{k}.npy", mmap_mode="r") for k in ("rgb", "ms")}
        return {**arr, "meta": pd.read_csv(STORE / "meta.csv"), "info": info}

    def build_from_raw(raw):
        import cv2
        files = sorted(raw.rglob("IMG_*_1.tif"))
        caps = [f.with_name(f.name[:-6]) for f in files]                  # .../IMG_0100
        if CFG["max_captures"]:                                        # keep the panel shots at the end
            caps = sorted(set(caps[:: max(1, len(caps) // CFG["max_captures"])][: CFG["max_captures"]] + caps[-3:]))
        W0, H0 = CFG["size"]
        m = CFG["margin"]
        H, W = H0 - 2 * m, W0 - 2 * m
        metas = [band_meta(Path(f"{c}_1.tif")) for c in caps]
        # first pass on a few captures: the typical band-to-band warp, used to start every capture's alignment
        warps0 = []
        for c in caps[len(caps) // 3: len(caps) // 3 + 5]:
            bands = [reflectance(Path(f"{c}_{k + 1}.tif"), band_meta(Path(f"{c}_{k + 1}.tif"))) for k in range(5)]
            warps0.append(align(bands, CFG["ref_band"])[1])
        init = [np.median(np.stack([w[k] for w in warps0]), 0) for k in range(5)]

        def one(c):
            mds = [band_meta(Path(f"{c}_{k + 1}.tif")) for k in range(5)]
            bands = [reflectance(Path(f"{c}_{k + 1}.tif"), md) for k, md in enumerate(mds)]
            out, _w, ok = align(bands, CFG["ref_band"], init)
            ms = np.stack([cv2.resize(b, (W0, H0), interpolation=cv2.INTER_AREA)[m:m + H, m:m + W] for b in out])
            return ms.astype(np.float16), ok, mds
        STORE.mkdir(parents=True, exist_ok=True)
        ms_arr = np.lib.format.open_memmap(STORE / "ms.npy", "w+", np.float16, (len(caps), 5, H, W))
        rgb_arr = np.lib.format.open_memmap(STORE / "rgb.npy", "w+", np.uint8, (len(caps), 3, H, W))
        rows = []
        with ThreadPoolExecutor(4 if SMOKE else 8) as pool:
            for i, (c, (ms, ok, mds)) in enumerate(zip(caps, pool.map(one, caps))):
                ms_arr[i], rgb_arr[i] = ms, to_rgb8(ms.astype(np.float32))
                md = mds[0]
                rows.append({"capture": c.name, "time": md["time"], "lat": md["lat"], "lon": md["lon"], "gps_alt": md["gps_alt"],
                             "pressure_alt": md["pressure_alt"], "yaw": md["yaw"], "pitch": md["pitch"], "roll": md["roll"],
                             "focal_mm": md["focal_mm"], "aligned": bool(ok),
                             **{f"exposure_ms_{b}": 1000 * d["exposure_s"] for b, d in zip(BANDS, mds)},
                             **{f"irradiance_{b}": d["irradiance"] for b, d in zip(BANDS, mds)},
                             "saturated_frac": float(np.mean([np.mean(np.asarray(ms[k], np.float32) > 1.5) for k in range(5)]))})
        ms_arr.flush()
        rgb_arr.flush()
        pd.DataFrame(rows).to_csv(STORE / "meta.csv", index=False)
        info = {"sig": SIG, "title": "TiHAN MicaSense RedEdge flight, Rajendranagar (Hyderabad), 17 Sep 2019",
                "bands": BANDS, "units": "reflectance (sunlight-sensor calibrated)", "pixel_um": 3.75 * 1280 / W0,
                "size": [H, W], "source": str(raw), "captures": len(caps),
                "camera": "MicaSense RedEdge, firmware v3.4.3",
                "licence": "not stated; shared with the SCOUT team by TiHAN, so ask TiHAN before publishing"}
        (STORE / "info.json").write_text(json.dumps(info, indent=2))
        pack = DATA_DIR / "tihan_pack.zip"                                   # what to upload to molab
        with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED) as z:
            for f in STORE.iterdir():
                z.write(f, f"tihan_slabs/{f.name}")
        return load_store()

    def get_data():
        if (STORE / "info.json").exists():
            ds = load_store()
            if ds is not None:
                return ds, "cached slabs"
        raw = Path(CFG["raw_dir"])
        if raw.exists() and any(raw.rglob("IMG_*_1.tif")):
            return build_from_raw(raw), f"built from the raw TIFFs in {raw}"
        pack = Path(CFG["pack"])
        if not pack.exists() and (DATA_DIR / "tihan_pack.zip").exists() and zipfile.is_zipfile(DATA_DIR / "tihan_pack.zip"):
            pack = DATA_DIR / "tihan_pack.zip"                      # downloaded on an earlier run
        if not pack.exists() and CFG["pack_url"]:
            import gdown
            print("downloading tihan_pack.zip from Google Drive (135 MB)...")
            m = re.search(r"(?:/d/|[?&]id=)([\w-]{20,})", CFG["pack_url"])    # file id from any Drive share link
            got = (gdown.download(id=m.group(1), output=str(DATA_DIR / "tihan_pack.zip"), quiet=True) if m else
                   gdown.download(CFG["pack_url"], str(DATA_DIR / "tihan_pack.zip"), quiet=True))
            pack = DATA_DIR / "tihan_pack.zip"
            if not got or not pack.exists() or not zipfile.is_zipfile(pack):
                raise RuntimeError("could not download tihan_pack.zip from the link: in Google Drive set Share -> General "
                                   "access -> 'Anyone with the link', and paste the file's share link (not a folder link)")
        if pack.exists():
            if STORE.exists():
                shutil.rmtree(STORE)
            with zipfile.ZipFile(pack) as z:
                z.extractall(DATA_DIR)
            ds = load_store()
            if ds is None:
                raise RuntimeError("tihan_pack.zip was made with other settings; rebuild it from the raw TIFFs")
            return ds, f"unpacked {pack.name}"
        raise FileNotFoundError("no TiHAN data: put tihan_pack.zip next to this notebook, set SCOUT_TIHAN_URL to a Google "
                                "Drive share link of it, or SCOUT_TIHAN to the raw TIFF folder")

    try:
        TIHAN, _how = get_data()
    except Exception:
        traceback.print_exc()
        TIHAN, _how = None, "failed (see the log)"
    mo.md(f"**Data:** {len(TIHAN['meta']) if TIHAN else 0} captures, {_how}. "
          + (f"Pack for molab: `{DATA_DIR / 'tihan_pack.zip'}`." if TIHAN and (DATA_DIR / "tihan_pack.zip").exists() else ""))
    return (TIHAN,)


@app.cell
def _(ADIR, CFG, TIHAN, math, mo, np, pd, re):
    # ================================ 1 · checks: complete, calibrated, aligned, geolocated ================================
    def geometry(meta):
        """Height above the ground and ground scale per capture. The ground level comes from the panel shots at the end
        (taken about 1 m above the ground); pressure altitude is steadier than GPS altitude over 20 minutes."""
        alt = meta.pressure_alt.to_numpy(float)
        med = np.nanmedian(alt)
        panel = alt < med - CFG["panel_alt_drop_m"]
        ground = (np.nanmedian(alt[panel]) - CFG["panel_hand_height_m"]) if panel.any() else np.nanmin(alt) - 5.0
        agl = alt - ground
        pix = TIHAN["info"]["pixel_um"] * 1e-6
        f = np.nan_to_num(meta.focal_mm.to_numpy(float), nan=5.44) * 1e-3
        lat0 = float(meta.lat[~panel].mean())
        e = (meta.lon.to_numpy() - float(meta.lon[~panel].mean())) * 111320 * math.cos(math.radians(lat0))
        n_ = (meta.lat.to_numpy() - lat0) * 110574
        g = meta.gps_alt.to_numpy(float)                          # the same height from GPS, as a cross-check
        agl_gps = g - ((np.nanmedian(g[panel]) - CFG["panel_hand_height_m"]) if panel.any() else np.nanmin(g) - 5.0)
        return {"panel": panel, "agl": agl, "agl_gps": agl_gps, "gsd": agl * pix / f, "E": e, "N": n_,
                "ground_pressure_alt": ground}

    def decode_name(meta):
        """What the folder and file names say. TiHAN's folder is paddy_season4_RededgeMultispectral_20190917_05m: crop,
        season, camera, date and the flight height set on the drone (5 m). MicaSense names every capture IMG_<number>_<band>
        (1 blue, 2 green, 3 red, 4 NIR, 5 red edge); gaps in the numbers are captures TiHAN left out."""
        name = re.split(r"[\\/]", str(TIHAN["info"].get("source", "")))[-1]
        m = re.match(r"^(?P<crop>[A-Za-z]+)_season(?P<season>\d+)_(?P<camera>[A-Za-z]+)_(?P<date>\d{8})_(?P<alt>\d+)m$", name)
        nums = sorted(int(x) for x in meta.capture.str.extract(r"IMG_(\d+)", expand=False).dropna())
        gaps, run, have = [], None, set(nums)
        for k in range(nums[0], nums[-1] + 1) if nums else []:
            if k not in have:
                run = [k, k] if run is None else [run[0], k]
            elif run is not None:
                gaps.append(tuple(run))
                run = None
        return {"folder": name, "fields": m.groupdict() if m else None, "first": nums[0] if nums else None,
                "last": nums[-1] if nums else None, "gaps": ([(0, nums[0] - 1)] if nums and nums[0] > 0 else []) + gaps}

    def checks(meta, geo, ds):
        out = []

        def add(check, ok, detail, level="FAIL"):
            out.append({"check": check, "result": "PASS" if ok else level, "detail": detail})
        add("five bands per capture", ds["ms"].shape[1] == 5, f"{ds['ms'].shape[1]} bands, {len(meta)} captures")
        add("band alignment converged", meta.aligned.mean() > 0.95, f"{(~meta.aligned).sum()} captures fell back to the "
            "typical warp", "WARN")
        refl = np.asarray(ds["ms"][:, :, ::8, ::8], np.float32)
        nir, red = refl[:, 3], refl[:, 2]
        add("reflectance plausible (NIR 0.05-0.8, red 0-0.4 in the median capture)",
            0.05 < np.nanmedian(nir) < 0.8 and 0 <= np.nanmedian(red) < 0.4,
            f"median NIR {np.nanmedian(nir):.3f}, red {np.nanmedian(red):.3f}", "WARN")
        add("few saturated pixels", meta.saturated_frac.max() < 0.02, f"worst capture {meta.saturated_frac.max():.2%}", "WARN")
        add("GPS inside Hyderabad (17.2-17.6 N, 78.2-78.7 E)", bool(meta.lat.between(17.2, 17.6).all() and meta.lon.between(78.2, 78.7).all()),
            f"lat {meta.lat.min():.5f}-{meta.lat.max():.5f}, lon {meta.lon.min():.5f}-{meta.lon.max():.5f}")
        fl = ~geo["panel"]
        add("flight height 3-15 m above the crop", bool(np.all((geo["agl"][fl] > 3) & (geo["agl"][fl] < 15))),
            f"{np.nanmin(geo['agl'][fl]):.1f}-{np.nanmax(geo['agl'][fl]):.1f} m; ground scale {100 * np.nanmedian(geo['gsd'][fl]):.2f} "
            f"cm/px (median); {int(geo['panel'].sum())} panel / ground shots set aside", "WARN")
        dn = decode_name(meta)
        if dn["fields"]:
            f_ = dn["fields"]
            day = pd.to_datetime(meta.time, format="%Y:%m:%d %H:%M:%S", errors="coerce").dt.strftime("%Y%m%d").mode()
            nominal = float(f_["alt"])
            h_p, h_g = float(np.nanmedian(geo["agl"][fl])), float(np.nanmedian(geo["agl_gps"][fl]))
            add("folder name matches the images", len(day) > 0 and day.iloc[0] == f_["date"],
                f"{dn['folder']}: {f_['crop']}, season {f_['season']}, {f_['camera']}, flown {f_['date']} (images: "
                f"{day.iloc[0] if len(day) else '?'}), height set to {nominal:.0f} m", "WARN")
            add("set height vs measured height", min(abs(h_p - nominal), abs(h_g - nominal)) < 2.0,
                f"set {nominal:.0f} m; above the ground by GPS {h_g:.1f} m, by barometer {h_p:.1f} m (median). The image "
                "matching in step 5 measures the real ground scale, and the geotags use that", "WARN")
        if dn["gaps"]:
            add("capture numbers", True, f"IMG_{dn['first']:04d} to IMG_{dn['last']:04d}; left out: " +
                ", ".join(f"{a:04d}-{b:04d}" for a, b in dn["gaps"]) + "; the lowest captures at the end are the panel shots "
                "after landing", "WARN")
        ti = pd.to_datetime(meta.time, format="%Y:%m:%d %H:%M:%S", errors="coerce")
        add("one continuous flight", (ti.max() - ti.min()).total_seconds() < 3600, f"{ti.min()} to {ti.max()} (UTC)")
        irr = meta.irradiance_nir.to_numpy(float)
        add("sunlight steady during the flight", np.nanstd(irr) / np.nanmean(irr) < 0.3,
            f"near-infrared irradiance varies by {100 * np.nanstd(irr) / np.nanmean(irr):.0f}% (each capture is corrected "
            "with its own reading)", "WARN")
        tilt = np.degrees(np.nanmax(np.abs(np.c_[meta.pitch, meta.roll]), 1))
        add("camera close to straight down", np.nanmedian(tilt) < 15, f"median tilt {np.nanmedian(tilt):.1f}°, max "
            f"{np.nanmax(tilt):.1f}° (pitch/roll of the sunlight sensor; not corrected in the geotags)", "WARN")
        return pd.DataFrame(out)

    if TIHAN:
        GEO = geometry(TIHAN["meta"])
        CHECKS = checks(TIHAN["meta"], GEO, TIHAN)
        CHECKS.to_csv(ADIR / "checks.csv", index=False)
        _out = mo.vstack([mo.md(f"## 1 · Data checks: {int((CHECKS.result == 'PASS').sum())} pass, "
                                f"{int((CHECKS.result == 'WARN').sum())} warnings, {int((CHECKS.result == 'FAIL').sum())} failures"),
                          mo.ui.table(CHECKS, selection=None)])
    else:
        GEO, CHECKS = None, pd.DataFrame()
        _out = mo.md("## 1 · no data")
    _out
    return CHECKS, GEO


@app.cell
def _(ADIR, CFG, GEO, TIHAN, mo, ndi, np, pd):
    # ================================ 2 · targets from physics + spatial split ================================
    def indices(ms):
        ms = np.asarray(ms, np.float32)
        blue, green, red, nir, rededge = ms
        eps = 1e-6
        return {"ndvi": (nir - red) / (nir + red + eps), "ndre": (nir - rededge) / (nir + rededge + eps),
                "gndvi": (nir - green) / (nir + green + eps)}

    def otsu(values, bins=256):
        h, e = np.histogram(values, bins=bins)
        c = (e[:-1] + e[1:]) / 2
        w1 = np.cumsum(h)
        w2 = w1[-1] - w1
        m1 = np.cumsum(h * c) / np.maximum(w1, 1)
        m2 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w2, 1)
        return float(c[np.argmax(w1 * w2 * (m1 - m2) ** 2)])

    def targets(ds, geo):
        """Vegetation = NDVI above the plot's Otsu threshold. Low-vigour canopy = vegetation whose NDRE (smoothed over
        about 5 cm) is in the plot's lowest `low_pct` percent. Thresholds come from all flight captures at once."""
        n = len(ds["meta"])
        fl = np.flatnonzero(~geo["panel"])
        ndvi = np.stack([indices(ds["ms"][i])["ndvi"] for i in range(n)])
        ndre = np.stack([ndi.gaussian_filter(indices(ds["ms"][i])["ndre"], 1.0) for i in range(n)])
        t_veg = otsu(ndvi[fl].ravel())
        veg = ndvi > t_veg
        t_low = float(np.percentile(ndre[fl][veg[fl]], CFG["low_pct"]))
        low = veg & (ndre < t_low)
        return {"ndvi": ndvi, "ndre": ndre, "veg": veg.astype(np.uint8), "low": low.astype(np.uint8),
                "t_veg": t_veg, "t_low": t_low}

    def split(geo):
        """Spatial hold-out: the plot is cut into a grid of blocks; whole blocks go to test and validation. Training
        captures whose centre is within `buffer_m` of a test capture are dropped (their ground overlaps the test)."""
        rng = np.random.default_rng(CFG["seed"])
        fl = ~geo["panel"]
        e, n_ = geo["E"], geo["N"]
        g = CFG["grid"]
        bx = np.clip(((e - e[fl].min()) / (np.ptp(e[fl]) + 1e-9) * g).astype(int), 0, g - 1)
        by = np.clip(((n_ - n_[fl].min()) / (np.ptp(n_[fl]) + 1e-9) * g).astype(int), 0, g - 1)
        block = by * g + bx
        order = rng.permutation(g * g)
        test_b, val_b = set(order[:CFG["test_blocks"]]), set(order[CFG["test_blocks"]:CFG["test_blocks"] + CFG["val_blocks"]])
        sp = np.where(np.isin(block, list(test_b)), "test", np.where(np.isin(block, list(val_b)), "val", "train")).astype(object)
        sp[~fl] = "panel"
        te = np.flatnonzero(sp == "test")
        for i in np.flatnonzero(sp == "train"):
            if len(te) and np.hypot(e[te] - e[i], n_[te] - n_[i]).min() < CFG["buffer_m"]:
                sp[i] = "buffer"
        return sp, block

    if TIHAN:
        TGT = targets(TIHAN, GEO)
        SPLIT, BLOCK = split(GEO)
        _c = pd.Series(SPLIT).value_counts()
        _fl = SPLIT != "panel"
        _tab = pd.DataFrame([{"target": "vegetation (NDVI > %.3f)" % TGT["t_veg"], "share of pixels": float(TGT["veg"][_fl].mean())},
                             {"target": "low-vigour canopy (vegetation, NDRE < %.3f)" % TGT["t_low"],
                              "share of pixels": float(TGT["low"][_fl].mean())}])
        _tab.to_csv(ADIR / "targets.csv", index=False)
        _out = mo.vstack([mo.md("## 2 · Targets from the multispectral bands, and a spatial split\n"
                                "The models in step 3 see **only the RGB picture**; these targets come from the red-edge and "
                                "near-infrared bands they never see. Captures: " + ", ".join(f"{k} {v}" for k, v in _c.items())
                                + ". *buffer* = training captures dropped because their ground overlaps a test block.\n\n"
                                "**Read the low-vigour class with care.** The plot mixes young rice hills with dense grass on "
                                "the bunds, and the grass has the highest NDRE. So the plot's lowest-NDRE canopy is mostly "
                                "small or sparse rice hills: a canopy-density map relative to this plot, not a diagnosis of "
                                "stress. Labels from an agronomist (or ICAR-IIRR's annotated images) are needed for that."),
                          mo.ui.table(_tab.round(3), selection=None)])
    else:
        TGT, SPLIT, BLOCK = None, None, None
        _out = mo.md("")
    _out
    return BLOCK, SPLIT, TGT, indices


@app.cell
def _(ADIR, BLOCK, GEO, SPLIT, TGT, TIHAN, indices, mo, np, plt):
    # ================================ viewer: what the camera saw ================================
    def viewer():
        fl = np.flatnonzero(SPLIT != "panel")
        pick = [int(fl[len(fl) // 5]), int(fl[len(fl) // 2]), int(fl[4 * len(fl) // 5])]
        fig, ax = plt.subplots(len(pick), 5, figsize=(13, 2.3 * len(pick)), squeeze=False)
        for r, i in enumerate(pick):
            ms = np.asarray(TIHAN["ms"][i], np.float32)
            fc = np.stack([ms[3], ms[4], ms[1]], -1)
            fc = np.clip(fc / np.percentile(fc, 99), 0, 1)
            ix = indices(ms)
            ax[r, 0].imshow(TIHAN["rgb"][i].transpose(1, 2, 0))
            ax[r, 1].imshow(fc)
            ax[r, 2].imshow(ix["ndvi"], cmap="Greens", vmin=-0.2, vmax=0.9)
            ax[r, 3].imshow(TGT["ndre"][i], cmap="Greens", vmin=-0.1, vmax=0.5)
            ov = TIHAN["rgb"][i].transpose(1, 2, 0).copy()
            ov[TGT["low"][i] > 0] = (0.4 * ov[TGT["low"][i] > 0] + 0.6 * np.array([235, 104, 52])).astype(np.uint8)
            ax[r, 4].imshow(ov)
            ax[r, 0].set_ylabel(f"{TIHAN['meta'].capture.iloc[i]}\n{SPLIT[i]}", fontsize=7)
            for a in ax[r]:
                a.set_xticks([])
                a.set_yticks([])
        for c, t in enumerate(["RGB (what SCOUT sees)", "false colour (NIR, red edge, green)", "NDVI", "NDRE (smoothed)",
                               "low-vigour canopy (orange)"]):
            ax[0, c].set_title(t, fontsize=8)
        fig.tight_layout()
        fig.savefig(ADIR / "captures_preview.png", dpi=130)
        fig2, a2 = plt.subplots(figsize=(5, 4.6))
        colors = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a", "buffer": "#c3c2b7", "panel": "#898781"}
        for s_, c in colors.items():
            k = SPLIT == s_
            a2.scatter(GEO["E"][k], GEO["N"][k], s=10, color=c, label=s_)
        a2.set_aspect("equal")
        a2.set_xlabel("m east", fontsize=8)
        a2.set_ylabel("m north", fontsize=8)
        a2.set_title("capture centres and the spatial split", fontsize=9, loc="left")
        a2.legend(fontsize=7, frameon=False, ncol=3)
        fig2.tight_layout()
        fig2.savefig(ADIR / "flight_split.png", dpi=130)
        return fig, fig2

    if TIHAN:
        _f1, _f2 = viewer()
        _out = mo.vstack([mo.md("### What the camera saw (three captures)"), _f1, _f2])
    else:
        _out = mo.md("")
    _out
    return


@app.cell
def _(AMP, CFG, DEVICE, F, copy, math, nn, np, time, timm, torch):
    # ================================ models (same as notebook 04, segmentation part) ================================
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def autocast():
        return torch.autocast("cuda", dtype=AMP) if AMP is not None else torch.autocast("cpu", enabled=False)

    def _blk(i, o, s):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class SmallEnc(nn.Module):
        def __init__(self, cin, chs=(32, 64, 128, 256), stem_stride=1):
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
        def __init__(self, name, in_chans=3, pretrained=True):
            super().__init__()
            red = timm.create_model(name, pretrained=False, features_only=True).feature_info.reduction()
            idx = tuple(i for i, r in enumerate(red) if r in (4, 8, 16, 32))
            self.m = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=idx, in_chans=in_chans)
            self.channels = self.m.feature_info.channels()

        def forward(self, x):
            return self.m(x)

    class SlabNet(nn.Module):
        """P1 SCOUT-Fusion, segmentation head (identical to notebook 04, so the Jetson runtime runs it unchanged)."""
        def __init__(self, n_out, encoder="convnext_tiny.dinov3_lvd1689m", dims=(64, 96, 128, 192), emb_dim=128,
                     pretrained=True, freeze=False):
            super().__init__()
            self.enc = nn.ModuleDict({"rgb": SmallEnc(3, stem_stride=4) if encoder == "tiny" else TimmEnc(encoder, 3, pretrained)})
            self.enc["thermal"] = SmallEnc(2, chs=(32, 64, 96, 128))
            self.enc["lidar"] = SmallEnc(2, chs=(32, 64, 96, 128))
            if freeze:
                for p in self.enc["rgb"].parameters():
                    p.requires_grad_(False)
            self.layers = list(self.enc.keys())
            self.proj = nn.ModuleList([nn.ModuleDict({m: nn.Sequential(nn.Conv2d(self.enc[m].channels[l], dims[l], 1, bias=False),
                                                                        nn.BatchNorm2d(dims[l]), nn.ReLU(inplace=True))
                                                      for m in self.layers}) for l in range(4)])
            self.gate = nn.ModuleList([nn.ModuleDict({m: nn.Conv2d(dims[l], 1, 1) for m in self.layers}) for l in range(4)])
            self.lat = nn.ModuleList([nn.Conv2d(dims[l], dims[0], 1) for l in range(4)])
            self.smooth = nn.Sequential(nn.Conv2d(dims[0], dims[0], 3, 1, 1, bias=False), nn.BatchNorm2d(dims[0]),
                                        nn.ReLU(inplace=True))
            self.head = nn.Conv2d(dims[0], n_out, 1)
            self.emb = nn.Conv2d(dims[2], emb_dim, 1)

        def forward(self, rgb, thermal, lidar, present):
            flag = {"rgb": present[:, 0], "thermal": present[:, 1], "lidar": present[:, 2]}
            src = {"rgb": rgb, "thermal": thermal, "lidar": lidar}
            feats = {m: self.enc[m](src[m]) for m in self.layers}
            fused = []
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
                g = torch.softmax(torch.cat(gl, 1), 1)
                fused.append(sum(g[:, k:k + 1] * ps[k] for k in range(len(ps))))
            p = self.lat[3](fused[3])
            for l in (2, 1, 0):
                p = F.interpolate(p, size=fused[l].shape[-2:], mode="bilinear", align_corners=False) + self.lat[l](fused[l])
            logits = F.interpolate(self.head(self.smooth(p)), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            return {"logits": logits, "emb": F.normalize(self.emb(fused[2]), dim=1)}

    def batch(ds, idx, aug=False, rng=None, crop=None):
        idx = np.asarray(idx)
        rgb = torch.from_numpy(np.ascontiguousarray(ds["rgb"][idx]))
        mk = torch.from_numpy(np.ascontiguousarray(ds["mask"][idx]).astype(np.int64))
        if crop:
            H, W = rgb.shape[-2:]
            ys = rng.integers(0, (H - crop) // 4 + 1, len(idx)) * 4
            xs = rng.integers(0, (W - crop) // 4 + 1, len(idx)) * 4
            rgb = torch.stack([rgb[k, :, ys[k]:ys[k] + crop, xs[k]:xs[k] + crop] for k in range(len(idx))])
            mk = torch.stack([mk[k, ys[k]:ys[k] + crop, xs[k]:xs[k] + crop] for k in range(len(idx))])
        rgb = rgb.to(DEVICE).float().div_(255)
        mk = mk.to(DEVICE)
        if aug:
            for k in range(len(idx)):
                if rng.random() < 0.5:
                    rgb[k], mk[k] = rgb[k].flip(-1), mk[k].flip(-1)
                if rng.random() < 0.5:
                    rgb[k], mk[k] = rgb[k].flip(-2), mk[k].flip(-2)
                if rgb.shape[-1] == rgb.shape[-2]:
                    r = int(rng.integers(0, 4))
                    rgb[k], mk[k] = torch.rot90(rgb[k], r, dims=(-2, -1)), torch.rot90(mk[k], r, dims=(-2, -1))
            b_ = torch.empty(len(idx), 1, 1, 1, device=DEVICE).uniform_(0.85, 1.15)
            rgb = (rgb * b_).clamp_(0, 1)
        n, _c, H, W = rgb.shape
        th = torch.zeros(n, 2, H // 4, W // 4, device=DEVICE)
        pr = torch.tensor([[1.0, 0.0, 0.0]], device=DEVICE).repeat(n, 1)
        return {"rgb": (rgb - MEAN) / STD, "thermal": th, "lidar": th, "present": pr, "mask": mk}

    def dice_loss(logits, target):
        p = logits.float().softmax(1)[:, 1]
        t = (target == 1).float()
        return 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)

    @torch.no_grad()
    def predict(model, ds, idx, bs=8):
        """Whole captures (padded to a multiple of 32) -> probability of class 1."""
        model.eval()
        out = []
        for i0 in range(0, len(idx), bs):
            b = batch(ds, idx[i0:i0 + bs])
            H, W = b["rgb"].shape[-2:]
            ph, pw = (-H) % 32, (-W) % 32
            rgb = F.pad(b["rgb"], (0, pw, 0, ph), mode="reflect")
            th = torch.zeros(len(b["rgb"]), 2, (H + ph) // 4, (W + pw) // 4, device=DEVICE)
            with autocast():
                o = model(rgb, th, th, b["present"])
            out.append(o["logits"].float().softmax(1)[:, 1, :H, :W].cpu().numpy())
        return np.concatenate(out)

    def iou_of(pred, true):
        tp, fp, fn = (pred & true).sum(), (pred & ~true).sum(), (~pred & true).sum()
        return float(tp / max(tp + fp + fn, 1))

    FIT_LOG = []          # one row per training run: fit check and remedy (section 4 reports it)
    REMEDY = {"regularised": "CutMix copy-paste + weight EMA + weight decay 1e-2", "longer": "1.5x the epochs"}

    class Ema:
        """Moving average of the weights, as in COCO detector training: the averaged copy is validated and kept."""
        def __init__(self, model):
            self.m = copy.deepcopy(model).eval()
            self.n = 0
            for p in self.m.parameters():
                p.requires_grad_(False)

        @torch.no_grad()
        def update(self, model):
            self.n += 1
            d = min(0.999, (1 + self.n) / (10 + self.n))
            for e, v in zip(self.m.state_dict().values(), model.state_dict().values()):
                if e.dtype.is_floating_point:
                    e.mul_(d).add_(v.detach(), alpha=1 - d)
                else:
                    e.copy_(v)

    def cutmix(b, rng):
        """On half the batches, a box from another capture of the batch is pasted with its mask (copy-paste, as in COCO
        segmentation training)."""
        B = len(b["rgb"])
        if B < 2 or rng.random() < 0.5:
            return b
        perm = torch.from_numpy(rng.permutation(B)).to(b["rgb"].device)
        H, W = b["rgb"].shape[-2:]
        cut = math.sqrt(1 - float(rng.beta(1.0, 1.0)))
        h, w = int(H * cut) // 4 * 4, int(W * cut) // 4 * 4
        y0, x0 = int(rng.integers(0, (H - h) // 4 + 1)) * 4, int(rng.integers(0, (W - w) // 4 + 1)) * 4
        out = dict(b)
        for k in ("rgb", "mask"):
            t = b[k].clone()
            t[..., y0:y0 + h, x0:x0 + w] = b[k][perm][..., y0:y0 + h, x0:x0 + w]
            out[k] = t
        return out

    def fit_check(hist):
        """Train IoU (clean training captures) against validation IoU at the kept epoch, or at the last epoch when
        validation peaked in the first half (an early peak and the curves parting)."""
        h = [x for x in hist if x["val_iou"] == x["val_iou"]]
        if not h:
            return {"verdict": "no validation set", "train": float("nan"), "val": float("nan"), "gap": float("nan"),
                    "best epoch": len(hist), "epochs run": len(hist)}
        b = max(h, key=lambda x: x["val_iou"])
        gap = b["train_iou"] - b["val_iou"]
        early = b["epoch"] <= 0.5 * h[-1]["epoch"] and h[-1]["train_iou"] - h[-1]["val_iou"] > CFG["overfit_gap"]
        verdict = ("overfitting" if gap > CFG["overfit_gap"] or early else
                   "underfitting" if b["train_iou"] < CFG["underfit_seg"] else "good fit")
        return {"verdict": verdict, "train": b["train_iou"], "val": b["val_iou"], "gap": gap, "best epoch": b["epoch"],
                "epochs run": h[-1]["epoch"]}

    def train_seg(model, ds, tr, va, epochs, batch_size, lr, seed, crop, log=print, name="", recipe="base"):
        """recipe 'base' (checked by the fit guard), 'regularised' or 'longer' (the two remedies). Every epoch logs the IoU
        on up to 12 clean training captures next to the validation IoU; the best validation epoch is kept and training
        stops after `patience` epochs without a gain."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model.to(DEVICE)
        init = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if CFG["fit_guard"] and recipe == "base" and len(va) else None)
        epochs = int(round(1.5 * epochs)) if recipe == "longer" else epochs
        bs = max(2, min(batch_size, len(tr)))
        per_epoch = max(1, (2 * len(tr)) // bs)
        pre = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("enc.rgb.m.")]
        rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("enc.rgb.m.")]
        groups = ([{"params": pre, "lr": lr * 0.1}] if pre else []) + [{"params": rest, "lr": lr}]
        opt = torch.optim.AdamW(groups, weight_decay=1e-2 if recipe == "regularised" else 1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * per_epoch,
                                                    pct_start=0.2)
        pos = float(np.mean(np.asarray(ds["mask"][tr[:64]])))
        cw = torch.tensor([1.0, min(4.0, ((1 - pos) / max(pos, 1e-3)) ** 0.5)], device=DEVICE)
        warm = max(1, round(0.15 * epochs)) if (pre and epochs >= 3) else 0
        ema = Ema(model) if recipe == "regularised" else None
        tr_chk = np.sort(np.random.default_rng(seed + 1).permutation(tr)[:12])
        patience = CFG["patience"] or max(4, epochs // 3)
        best, best_state, hist, t0, since = -1.0, None, [], time.time(), 0
        for ep in range(epochs):
            for p in pre:
                p.requires_grad_(ep >= warm)
            model.train()
            order = np.concatenate([rng.permutation(tr), rng.permutation(tr)])
            tot = 0.0
            for k in range(per_epoch):
                b = batch(ds, order[k * bs:(k + 1) * bs], True, rng, crop)
                b = cutmix(b, rng) if ema is not None else b
                with autocast():
                    lg = model(b["rgb"], b["thermal"], b["lidar"], b["present"])["logits"].float()
                    loss = F.cross_entropy(lg, b["mask"], weight=cw) + dice_loss(lg, b["mask"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
                tot += loss.item()
            judge = ema.m if ema is not None else model
            prob = predict(judge, ds, va) if len(va) else None
            iou = iou_of(prob > 0.5, np.asarray(ds["mask"][va]) > 0) if prob is not None else float("nan")
            tri = iou_of(predict(judge, ds, tr_chk) > 0.5, np.asarray(ds["mask"][tr_chk]) > 0)
            hist.append({"epoch": ep + 1, "train_loss": tot / per_epoch, "train_iou": tri, "val_iou": iou, "recipe": recipe,
                         "seconds": round(time.time() - t0, 1)})
            log(f"  epoch {ep + 1}/{epochs} loss {tot / per_epoch:.3f} train IoU {tri:.3f} val IoU {iou:.3f} "
                f"({time.time() - t0:.0f}s)")
            if iou > best or best_state is None:
                best, best_state, since = iou, {k: v.detach().cpu().clone() for k, v in judge.state_dict().items()}, 0
            else:
                since += 1
                if since >= patience and warm + 2 <= ep + 1 < epochs:
                    log(f"  early stop: no validation gain for {patience} epochs")
                    break
        model.load_state_dict(best_state)
        model.history, model.fit, model.fit_best = hist, fit_check(hist), best
        if recipe != "base":
            return model.eval()
        fit0, hist0 = model.fit, hist
        row = {"model": name, "verdict": fit0["verdict"], "train": fit0["train"], "val": fit0["val"], "gap": fit0["gap"],
               "best epoch": fit0["best epoch"], "epochs run": fit0["epochs run"], "remedy": "",
               "val after remedy": float("nan"), "verdict after remedy": "", "kept": "first run"}
        if init is not None and fit0["verdict"] in ("overfitting", "underfitting"):
            fix = "regularised" if fit0["verdict"] == "overfitting" else "longer"
            log(f"  fit check: {fit0['verdict']} (train {fit0['train']:.3f}, val {fit0['val']:.3f}); retraining once with "
                f"{REMEDY[fix]}")
            first = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(init)
            model = train_seg(model, ds, tr, va, epochs, batch_size, lr, seed, crop, log, name, fix)
            keep = model.fit_best > best
            row.update({"remedy": REMEDY[fix], "val after remedy": model.fit_best, "verdict after remedy": model.fit["verdict"],
                        "kept": "remedy" if keep else "first run"})
            if not keep:
                model.load_state_dict(first)
                model.fit, model.fit_best, model.history = fit0, best, hist0
        FIT_LOG.append(row)
        return model.eval()

    def n_params(m):
        return sum(p.numel() for p in m.parameters()) / 1e6
    return FIT_LOG, SlabNet, iou_of, n_params, predict, train_seg


@app.cell
def _(ADIR, CFG, FIT_LOG, SPLIT, SlabNet, TGT, TIHAN, indices, iou_of, mo, n_params, np, pd, plt, predict, time,
      torch, traceback, train_seg):
    # ================================ 3 · can the RGB camera see it? traditional vs proposed ================================
    def colour_features(rgb8):
        """Per-pixel colour features a traditional method uses: chromatic r, g, b, excess green, VARI, GLI and a 5x5
        local mean of excess green."""
        import cv2
        x = rgb8.astype(np.float32) / 255
        s = x.sum(0) + 1e-6
        r, g, b = x / s
        exg = 2 * g - r - b
        vari = (x[1] - x[0]) / (x[1] + x[0] - x[2] + 1e-6)
        gli = (2 * x[1] - x[0] - x[2]) / (2 * x[1] + x[0] + x[2] + 1e-6)
        return np.stack([r, g, b, exg, np.clip(vari, -2, 2), gli, cv2.blur(exg, (5, 5))], -1)

    def pixel_sample(idx, mask, n, rng):
        feats, ys = [], []
        per = max(1, n // max(len(idx), 1))
        for i in idx:
            f = colour_features(np.asarray(TIHAN["rgb"][i])).reshape(-1, 7)
            t = mask[i].ravel()
            k = rng.choice(len(t), min(per, len(t)), replace=False)
            feats.append(f[k])
            ys.append(t[k])
        return np.concatenate(feats), np.concatenate(ys)

    def boot_iou(pred, true, n=1000, seed=0):
        """95% interval over test captures."""
        c = np.array([[(p & t).sum(), (p & ~t).sum(), (~p & t).sum()] for p, t in zip(pred, true)], float)
        ids = np.random.default_rng(seed).integers(0, len(c), (n, len(c)))
        s_ = c[ids].sum(1)
        v = s_[:, 0] / np.maximum(s_.sum(1), 1)
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    def run_task(task, mask, rng):
        tr, va, te = (np.flatnonzero(SPLIT == s_) for s_ in ("train", "val", "test"))
        ds = {"rgb": TIHAN["rgb"], "mask": mask, "meta": TIHAN["meta"]}
        true = mask[te] > 0
        rows, models, logs = [], {}, []

        def add(name, fam, pred, t0, extra=None):
            lo, hi = boot_iou(pred, true)
            rows.append({"task": task, "model": name, "family": fam, "IoU": iou_of(pred, true), "iou_ci_low": lo,
                         "iou_ci_high": hi, "seconds": round(time.time() - t0, 1)} | (extra or {}))
        # traditional 1: a colour-index rule. Vegetation: excess green above an Otsu threshold. Low vigour: inside that,
        # VARI below a cut tuned on the training captures.
        t0 = time.time()
        idx_tr = tr[:: max(1, len(tr) // 80)]
        f_tr = [colour_features(np.asarray(TIHAN["rgb"][i])) for i in idx_tr]
        h, e = np.histogram(np.concatenate([f[..., 3].ravel() for f in f_tr]), 256)
        c = (e[:-1] + e[1:]) / 2
        w1 = np.cumsum(h)
        w2 = w1[-1] - w1
        m1 = np.cumsum(h * c) / np.maximum(w1, 1)
        m2 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w2, 1)
        thr = float(c[np.argmax(w1 * w2 * (m1 - m2) ** 2)])
        if task == "vegetation":
            pred = np.stack([colour_features(np.asarray(TIHAN["rgb"][i]))[..., 3] > thr for i in te])
            add("T0 excess-green rule (Otsu)", "traditional", pred, t0)
        else:
            best = (-1.0, None)
            for q in range(5, 60, 5):
                cut = float(np.percentile(np.concatenate([f[..., 4][f[..., 3] > thr] for f in f_tr]), q))
                pr = np.stack([(f[..., 3] > thr) & (f[..., 4] < cut) for f in f_tr])
                best = max(best, (iou_of(pr, mask[idx_tr] > 0), cut))
            cut = best[1]
            pred = np.stack([(lambda f: (f[..., 3] > thr) & (f[..., 4] < cut))(colour_features(np.asarray(TIHAN["rgb"][i])))
                             for i in te])
            add("T0 VARI rule (cut tuned on training captures)", "traditional", pred, t0)
        # traditional 2: random forest on per-pixel colour features, with the same fit check as the deep model: if its
        # training IoU runs ahead of validation by more than overfit_gap, shallower trees (depth 12, >= 20 pixels a leaf)
        # are tried and the better validation IoU is kept
        from sklearn.ensemble import RandomForestClassifier
        t0 = time.time()
        X, y = pixel_sample(tr, mask, CFG["rf_pixels"], rng)
        tr_sub = tr[:: max(1, len(tr) // 40)]
        rf_iou = lambda f, idx: iou_of(np.stack([f.predict(colour_features(np.asarray(TIHAN["rgb"][i])).reshape(-1, 7))
                                                 .reshape(mask.shape[1:]) > 0 for i in idx]), mask[idx] > 0)
        forest = lambda depth, leaf: RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=leaf, n_jobs=-1,
                                                            random_state=CFG["seed"], class_weight="balanced").fit(X, y)
        rf = forest(16, 1)
        f_tr, f_va = rf_iou(rf, tr_sub), rf_iou(rf, va)
        verdict = ("overfitting" if f_tr - f_va > CFG["overfit_gap"] else
                   "underfitting" if f_tr < CFG["underfit_seg"] else "good fit")
        row = {"model": f"{task} · T1 random forest", "verdict": verdict, "train": f_tr, "val": f_va, "gap": f_tr - f_va,
               "best epoch": float("nan"), "epochs run": float("nan"), "remedy": "", "val after remedy": float("nan"),
               "verdict after remedy": "", "kept": "first run"}
        if verdict == "overfitting" and CFG["fit_guard"]:
            rf2 = forest(12, 20)
            t2, v2 = rf_iou(rf2, tr_sub), rf_iou(rf2, va)
            row.update({"remedy": "shallower trees (depth 12, >= 20 pixels per leaf)", "val after remedy": v2,
                        "verdict after remedy": "overfitting" if t2 - v2 > CFG["overfit_gap"] else "good fit",
                        "kept": "remedy" if v2 > f_va else "first run"})
            rf, f_tr = (rf2, t2) if v2 > f_va else (rf, f_tr)
        FIT_LOG.append(row)
        pred = np.stack([rf.predict(colour_features(np.asarray(TIHAN["rgb"][i])).reshape(-1, 7)).reshape(mask.shape[1:]) > 0
                         for i in te])
        add("T1 random forest on colour features", "traditional", pred, t0, {"train IoU": f_tr})
        models["T1 random forest on colour features"] = rf      # the best method on this flight: kept and exported
        # deep model: P1. Removed after the 6 Oct run: the ResNet-34 CNN (IoU 0.599 / 0.306) and P1 with the encoder frozen
        # (0.627 / 0.321), both below the random forest and P1 on both tasks.
        for name, fam, make in [("P1 SCOUT-Fusion (DINOv3 encoder)", "proposed", lambda: SlabNet(2, CFG["encoder"]))]:
            print(f"3 · {task} · training {name}")
            t0 = time.time()
            m = train_seg(make(), ds, tr, va, CFG["epochs"], CFG["batch"], CFG["lr"], CFG["seed"], CFG["crop"],
                          name=f"{task} · {name}")
            prob = predict(m, ds, te)
            add(name, fam, prob > 0.5, t0, {"train IoU": iou_of(predict(m, ds, tr_sub) > 0.5, mask[tr_sub] > 0),
                                             "best val IoU": m.fit_best, "params_M": n_params(m)})
            logs += [{"task": task, "model": name} | h for h in m.history]
            models[name] = m.cpu() if "P1 SCOUT" in name else None
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return rows, models, logs

    def r2_table(rng):
        """How much of the red-edge index (NDRE) can a model rebuild from RGB colour alone, on held-out blocks?"""
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
        tr, te = np.flatnonzero(SPLIT == "train"), np.flatnonzero(SPLIT == "test")
        veg = TGT["veg"]

        def sample(idx, n):
            X, y = [], []
            for i in idx:
                f = colour_features(np.asarray(TIHAN["rgb"][i])).reshape(-1, 7)
                v = veg[i].ravel() > 0
                t = TGT["ndre"][i].ravel()
                k = rng.choice(np.flatnonzero(v), min(n, int(v.sum())), replace=False) if v.any() else []
                X.append(f[k])
                y.append(t[k])
            return np.concatenate(X), np.concatenate(y)
        Xtr, ytr = sample(tr, max(200, CFG["rf_pixels"] // max(len(tr), 1)))
        Xte, yte = sample(te, 2000)
        rows = []
        for name, mdl in [("linear regression on colour features", LinearRegression()),
                          ("random forest on colour features", RandomForestRegressor(n_estimators=100, max_depth=16, n_jobs=-1,
                                                                                    random_state=CFG["seed"]))]:
            mdl.fit(Xtr, ytr)
            rows.append({"model": name, "R² on test blocks (NDRE of vegetation pixels)": float(r2_score(yte, mdl.predict(Xte)))})
        return pd.DataFrame(rows)

    def figure(R):
        fam = {"traditional": "#2a78d6", "proposed": "#eb6834", "ablation": "#1baf7a"}
        tasks = list(dict.fromkeys(R.task))
        fig, ax = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 3.6), squeeze=False)
        for a, t in zip(ax[0], tasks):
            g = R[R.task == t]
            yy = np.arange(len(g))[::-1]
            a.barh(yy, g.IoU, color=[fam[f] for f in g.family], height=0.6,
                   xerr=[g.IoU - g.iou_ci_low, g.iou_ci_high - g.IoU], error_kw=dict(ecolor="#52514e", lw=1, capsize=2))
            for y0, v in zip(yy, g.IoU):
                a.text(v + 0.02, y0, f"{v:.3f}", va="center", fontsize=7, color="#52514e")
            a.set_yticks(yy, g.model, fontsize=8)
            a.set_xlim(0, 1.05)
            a.set_xlabel("IoU on the test blocks (95% interval over captures)", fontsize=8)
            a.set_title(f"3 · {t} from RGB only", fontsize=9, loc="left")
            for s_ in ("top", "right"):
                a.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(ADIR / "rgb_vs_multispectral.png", dpi=150)
        return fig

    def run_models():
        rng = np.random.default_rng(CFG["seed"])
        rows, logs, models = [], [], {}
        for task, mask in (("vegetation", TGT["veg"]), ("low-vigour canopy", TGT["low"])):
            r, mo_, lg = run_task(task, mask, rng)
            rows += r
            logs += lg
            models[task] = mo_
        R = pd.DataFrame(rows)
        R.to_csv(ADIR / "rgb_vs_multispectral.csv", index=False)
        pd.DataFrame(logs).to_csv(ADIR / "training_log.csv", index=False)
        R2 = r2_table(rng)
        R2.to_csv(ADIR / "ndre_from_rgb_r2.csv", index=False)
        return {"table": R, "r2": R2, "fig": figure(R), "models": models, "logs": pd.DataFrame(logs)}

    try:
        EXP = run_models() if TIHAN else None
    except Exception:
        traceback.print_exc()
        EXP = None
    if EXP:
        _out = mo.vstack([mo.md("## 3 · Can SCOUT's RGB camera find what the multispectral bands see?\n"
                                "All models see only the RGB picture; the targets come from the red-edge and near-infrared "
                                "bands. Test = whole blocks of the plot never used in training."),
                          EXP["fig"], mo.ui.table(EXP["table"].round(3), selection=None),
                          mo.md("**How much of the red-edge index is in the RGB colours at all?** (vegetation pixels, "
                                "test blocks)"),
                          mo.ui.table(EXP["r2"].round(3), selection=None)])
    else:
        _out = mo.md("## 3 · skipped (no data, or the run failed; see the log)")
    _out
    return (EXP,)


@app.cell
def _(ADIR, CFG, EXP, FIT_LOG, mo, np, pd, plt):
    # ================================ 4 · is it real? train vs test, learning curves, fit check ================================
    def run_gap():
        R = EXP["table"]
        gap = R[R["train IoU"].notna()][["task", "model", "train IoU", "best val IoU", "IoU"]].rename(columns={"IoU": "test IoU"})
        gap["train minus test"] = gap["train IoU"] - gap["test IoU"]
        gap.to_csv(ADIR / "train_vs_test.csv", index=False)
        L = EXP["logs"]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]
        for k, ((t, m), g) in enumerate(L.groupby(["task", "model"], sort=False)):
            g = g[g.recipe == g.recipe.iloc[-1]] if "recipe" in g else g      # the run that was kept last
            ax.plot(g.epoch, g.train_iou, color=cols[k % len(cols)], lw=1.1, ls="--")
            ax.plot(g.epoch, g.val_iou, color=cols[k % len(cols)], lw=1.6, label=f"{t} · {m[:30]}")
        ax.set_xlabel("epoch", fontsize=8)
        ax.set_ylabel("IoU (dashed: train, solid: validation)", fontsize=8)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=6.5, frameon=False, loc="lower right")
        ax.set_title("4 · learning curves (lines that part = overfitting; both low = underfitting)", fontsize=9, loc="left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(ADIR / "learning_curves.png", dpi=150)
        fit = pd.DataFrame(FIT_LOG)
        if len(fit):
            fit.to_csv(ADIR / "fit_check.csv", index=False)
        return gap, fig, fit

    if EXP:
        GAP, _fig, _fit = run_gap()
        _out = mo.vstack([mo.md("## 4 · Is it real?"), _fig, mo.ui.table(GAP.round(3), selection=None),
                          mo.md(f"**Fit check** (overfitting = train IoU above validation by more than {CFG['overfit_gap']}; "
                                f"underfitting = train IoU below {CFG['underfit_seg']}; a failing run was retrained once and "
                                "the better validation IoU kept):"),
                          mo.ui.table(_fit.round(3), selection=None) if len(_fit) else mo.md("no model checked"),
                          mo.md("When the remedy does not lift the validation score, the limit is what the RGB picture "
                                "carries, not the training: the low-vigour class comes from the red-edge band, and RGB "
                                "colours rebuild only about half of that index (the R² table in section 3)."),
                          mo.md("The test blocks are other parts of the same plot on the same morning, so this is a fair "
                                "spatial test, not a test on another field or season. It still needs more flights.")])
    else:
        GAP = pd.DataFrame()
        _out = mo.md("")
    _out
    return (GAP,)


@app.cell
def _(ADIR, CFG, DEVICE, EXP, GEO, OUT_DIR, SPLIT, TGT, TIHAN, json, math, mo, ndi, np, pd, plt, predict, traceback):
    # ================================ 5 · map: low-vigour patches -> lat/lon, tested on held-out capture pairs ==========
    def match_pairs():
        """Consecutive flight captures matched by image features (ORB + RANSAC). Where one capture's centre lands inside
        the next, compared with the GPS step, gives the camera heading and the ground scale (as in notebook 04). The matched
        points are kept for the geotag test: a ground point seen in both captures should get the same lat/lon from each."""
        import cv2
        fl = np.flatnonzero(SPLIT != "panel")
        H, W = TIHAN["rgb"].shape[-2:]
        orb = cv2.ORB_create(nfeatures=2000, fastThreshold=10)
        feats = {}
        for i in fl:
            g = cv2.cvtColor(np.ascontiguousarray(np.asarray(TIHAN["rgb"][i]).transpose(1, 2, 0)), cv2.COLOR_RGB2GRAY)
            kp, des = orb.detectAndCompute(g, None)
            feats[i] = (np.float32([k.pt for k in kp]), des)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        out = []
        for a_, b_ in zip(fl[:-1], fl[1:]):
            (pa, da), (pb, db) = feats[a_], feats[b_]
            d = complex(GEO["E"][b_] - GEO["E"][a_], GEO["N"][b_] - GEO["N"][a_])
            if da is None or db is None or len(pa) < 30 or len(pb) < 30 or abs(d) < 1.0:
                continue
            good = [m[0] for m in bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            if len(good) < 20:
                continue
            qa, qb = pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]]
            M, inl = cv2.estimateAffinePartial2D(qa, qb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if M is None or int(inl.sum()) < 20 or not 0.85 <= math.hypot(M[0, 0], M[1, 0]) <= 1.15:
                continue
            c = cv2.invertAffineTransform(M) @ np.array([W / 2, H / 2, 1.0])
            w = complex(c[0] - W / 2, -(c[1] - H / 2))
            if abs(w) < 1:
                continue
            k = inl.ravel() > 0
            out.append({"a": int(a_), "b": int(b_), "w": w, "d": d, "pa": qa[k], "pb": qb[k]})
        return out

    def fit_pose(P):
        """From matched pairs P: the camera's heading offset from the sunlight-sensor yaw (rad) and the ground scale
        (m per px per m of height). Heading of a pair = angle of the centre shift in the image minus angle of the GPS step."""
        import cmath
        yaw = TIHAN["meta"].yaw.to_numpy(float)
        if not P:
            return 0.0, float("nan"), float("nan")
        diffs = np.array([cmath.exp(1j * (cmath.phase(p["w"]) - cmath.phase(p["d"]) - yaw[p["a"]])) for p in P])
        off = cmath.phase(diffs.sum())
        spread = float(np.degrees(np.median(np.abs(np.angle(diffs * cmath.exp(-1j * off))))))
        k = float(np.median([abs(p["d"]) / abs(p["w"]) / max(GEO["agl"][p["a"]], 0.5) for p in P]))
        return off, k, spread

    def pair_error(p, off, k):
        """Median distance (m) between the two geotags of the points matched in pair p. off: heading offset added to the
        sensor yaw (rad); k: ground scale (m per px per m of height), None = the lens model."""
        H, W = TIHAN["rgb"].shape[-2:]
        yaw = TIHAN["meta"].yaw.to_numpy(float)

        def en(i, pts):
            gsd = GEO["gsd"][i] if k is None else k * GEO["agl"][i]
            z = gsd * np.exp(-1j * (yaw[i] + off)) * ((pts[:, 0] - W / 2) - 1j * (pts[:, 1] - H / 2))
            return (GEO["E"][i] + z.real) + 1j * (GEO["N"][i] + z.imag)
        return float(np.median(np.abs(en(p["a"], p["pa"]) - en(p["b"], p["pb"]))))

    def geotag_test(P, folds=5):
        """Train / test for the geotags. The matched pairs are cut into `folds` runs along the flight; heading offset and
        ground scale are fitted on the other runs (training) and scored on the held-out run (test), so no test pair helps
        to set the numbers it is scored with. 'As recorded' fits nothing: sensor yaw and the lens model."""
        meta = TIHAN["meta"]
        rows = []
        for f, test_idx in enumerate(np.array_split(np.arange(len(P)), folds)):
            hold = set(int(j) for j in test_idx)
            train = [P[j] for j in range(len(P)) if j not in hold]
            off, k, _s = fit_pose(train)
            for j, p in enumerate(P):
                for name, (use_off, use_k) in GEO_VARIANTS.items():
                    rows.append({"fold": f, "pair": f"{meta.capture.iloc[p['a']]}/{meta.capture.iloc[p['b']]}", "method": name,
                                 "set": "test" if j in hold else "train",
                                 "error_m": pair_error(p, off if use_off else 0.0, k if use_k else None),
                                 "gps_step_m": abs(p["d"]), "points": len(p["pa"])})
        R = pd.DataFrame(rows)
        T = (R.groupby(["method", "set"], sort=False).error_m.agg(median="median", p90=lambda s: s.quantile(0.9))
             .unstack("set"))
        T.columns = [f"{s} {m} (m)" for m, s in T.columns]
        T = T.reset_index()[["method", "train median (m)", "test median (m)", "test p90 (m)"]]
        T["test pairs"] = len(P)
        best = str(T.loc[T["test median (m)"].idxmin(), "method"])
        T["used for the map"] = np.where(T.method == best, "yes (lowest test error)", "")
        return T, R[R.set == "test"], best

    def tiles(lat_min, lat_max, lon_min, lon_max, max_tiles=4, zoom_max=19):
        """Satellite picture of a box: Esri World Imagery tiles (free to view, credited on the figure, no key), else
        OpenStreetMap. Returns (image, extent in Web-Mercator metres, credit) or None when offline. Where Esri has no
        imagery at a zoom it sends a grey 'not available' tile; then the next zoom out is tried."""
        import io
        import requests
        from PIL import Image
        R0 = 6378137.0

        def txy(lat, lon, z):
            n = 2 ** z
            return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n

        def box(z):
            (x0, y0), (x1, y1) = txy(lat_max, lon_min, z), txy(lat_min, lon_max, z)
            return range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)
        z0 = zoom_max
        while z0 > 3 and max(len(r) for r in box(z0)) > max_tiles:
            z0 -= 1
        srcs = [("imagery: Esri, Maxar, Earthstar Geographics", True,
                 "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"),
                ("map: © OpenStreetMap contributors", False, "https://tile.openstreetmap.org/{z}/{x}/{y}.png")]
        for credit, check, url in srcs:
            for z in range(z0, max(z0 - 5, 2), -1):
                xs, ys = box(z)
                try:
                    img, blank = Image.new("RGB", (256 * len(xs), 256 * len(ys))), 0
                    for cx, tx in enumerate(xs):
                        for cy, ty in enumerate(ys):
                            r = requests.get(url.format(z=z, x=tx, y=ty), timeout=20,
                                             headers={"User-Agent": "SCOUT-research-notebook"})
                            r.raise_for_status()
                            tile = Image.open(io.BytesIO(r.content)).convert("RGB")
                            blank += bool(check and np.asarray(tile).std() < 8)
                            img.paste(tile, (256 * cx, 256 * cy))
                except Exception as e:
                    print("satellite tiles:", credit.split(":")[0], repr(e)[:120])
                    break                                           # offline or refused: next source
                if blank > 0.2 * len(xs) * len(ys):
                    continue                                        # placeholders: zoom out
                n = 2 ** z
                lon_ = lambda tx: tx / n * 360 - 180
                lat_ = lambda ty: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty / n))))
                mx = lambda lo: R0 * math.radians(lo)
                my = lambda la: R0 * math.log(math.tan(math.pi / 4 + math.radians(la) / 2))
                return (np.asarray(img), (mx(lon_(xs[0])), mx(lon_(xs[-1] + 1)), my(lat_(ys[-1] + 1)), my(lat_(ys[0]))),
                        f"{credit} (zoom {z})")
        return None

    def merc(lon, lat):
        R0 = 6378137.0
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        return R0 * np.radians(lon), R0 * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))

    def satellite_picture(psi, gsd, feats, te, fl):
        """Where the tags land: every capture footprint, the test captures and the low-vigour patches over satellite
        imagery. Left: the surroundings (about 600 m); right: the plot. Saved to analysis/geotag_satellite.png."""
        meta = TIHAN["meta"]
        lat0, lon0 = float(meta.lat[fl].mean()), float(meta.lon[fl].mean())
        to_ll = lambda e, n: (lon0 + np.asarray(e) / (111320 * math.cos(math.radians(lat0))), lat0 + np.asarray(n) / 110574)
        fps = {i: to_ll(*footprint(i, psi[i], gsd[i])) for i in fl}
        lo = np.concatenate([v[0] for v in fps.values()])
        la = np.concatenate([v[1] for v in fps.values()])
        fig, ax = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
        scale = 1 / math.cos(math.radians(lat0))                    # Web-Mercator metres per ground metre
        for a_, pad in zip(ax, (300.0, 6.0)):
            dlat, dlon = pad / 110574, pad / (111320 * math.cos(math.radians(lat0)))
            t = tiles(la.min() - dlat, la.max() + dlat, lo.min() - dlon, lo.max() + dlon)
            credit = "no internet: no background"
            if t is not None:
                img, ext, credit = t
                a_.imshow(img, extent=ext, interpolation="bilinear")
            if pad > 50:
                x, y = merc(lo, la)
                a_.add_patch(plt.Rectangle((x.min(), y.min()), np.ptp(x), np.ptp(y), fill=False, ec="#ffd400", lw=1.6))
                a_.annotate("TiHAN flight, 17 Sep 2019", (x.max(), y.max()), xytext=(6, 6), textcoords="offset points",
                            color="#ffd400", fontsize=8, weight="bold")
            else:
                for i in fl:
                    x, y = merc(*fps[i])
                    a_.plot(x, y, color="white", lw=0.4, alpha=0.6)
                for i in te:
                    x, y = merc(*fps[i])
                    a_.plot(x, y, color="#1baf7a", lw=1.0)
                for f_ in feats:
                    x, y = merc(*np.array(f_["geometry"]["coordinates"][0]).T)
                    ref = f_["properties"]["source"].startswith("NDRE")
                    a_.fill(x, y, color="#eb6834" if ref else "#e040fb", alpha=0.55 if ref else 0.8, lw=0)
                x, y = merc(meta.lon.to_numpy()[fl], meta.lat.to_numpy()[fl])
                a_.plot(x, y, color="#ffd400", lw=0.6, ls=":", alpha=0.9)
                a_.plot([], [], color="white", lw=1, label="capture footprints")
                a_.plot([], [], color="#1baf7a", lw=1, label="test captures")
                a_.fill([], [], color="#eb6834", label="low vigour (NDRE reference)")
                a_.fill([], [], color="#e040fb", label="low vigour (P1 from RGB, test)")
                a_.plot([], [], color="#ffd400", ls=":", label="flight path (GPS)")
                a_.legend(fontsize=6.5, loc="lower left", framealpha=0.85)
            x, y = merc(lo, la)
            (x0_, x1_), (y0_, y1_) = (x.min() - pad * scale, x.max() + pad * scale), (y.min() - pad * scale, y.max() + pad * scale)
            a_.set_xlim(x0_, x1_)
            a_.set_ylim(y0_, y1_)
            bar = 100.0 if pad > 50 else 10.0                        # scale bar in ground metres
            bx, by = x0_ + 0.05 * (x1_ - x0_), y0_ + 0.93 * (y1_ - y0_)
            a_.plot([bx, bx + bar * scale], [by, by], color="white", lw=3)
            a_.text(bx, by - 0.02 * (y1_ - y0_), f"{bar:.0f} m", color="white", fontsize=8, va="top", weight="bold")
            a_.set_xticks([])
            a_.set_yticks([])
            a_.set_aspect("equal")
            a_.set_title(("surroundings · " if pad > 50 else "the plot · ") + credit, fontsize=7.5, loc="left")
        fig.suptitle(f"5 · where the geotags land: Rajendranagar, Hyderabad ({lat0:.5f} N, {lon0:.5f} E); north up",
                     fontsize=9.5, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(ADIR / "geotag_satellite.png", dpi=160)
        return fig

    def write_kml(feats, path):
        """The patches as KML (Google Earth, QGIS); written by hand so no extra package is needed."""
        cols = {"NDRE (multispectral reference)": "8c3468eb", "P1 from RGB": "ccfb40e0"}       # aabbggrr
        pm = []
        for f_ in feats:
            p = f_["properties"]
            ring = " ".join(f"{x:.8f},{y:.8f},0" for x, y in f_["geometry"]["coordinates"][0])
            pm.append(f"<Placemark><name>{p['source']} {p['area_m2']} m2</name><description>{p['capture']}, lat {p['lat']}, "
                      f"lon {p['lon']}</description><Style><PolyStyle><color>{cols.get(p['source'], '8c3468eb')}</color>"
                      f"</PolyStyle><LineStyle><width>0</width></LineStyle></Style><Polygon><outerBoundaryIs><LinearRing>"
                      f"<coordinates>{ring}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>")
        path.write_text('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                        "<name>SCOUT low-vigour patches (TiHAN flight)</name>" + "".join(pm) + "</Document></kml>",
                        encoding="utf-8")

    def patches(mask_prob, i, psi, gsd, kind):
        """Connected patches of one capture -> polygons in lat/lon (heading psi: image up, clockwise from north)."""
        import cmath
        import rasterio.features as rfeat
        from pyproj import CRS, Transformer
        from shapely.geometry import shape
        r = TIHAN["meta"].iloc[i]
        H, W = mask_prob.shape
        tr = Transformer.from_crs(CRS.from_proj4(f"+proj=aeqd +lat_0={r.lat} +lon_0={r.lon} +datum=WGS84 +units=m +no_defs"),
                                  "EPSG:4326", always_xy=True)
        rot = gsd * cmath.exp(-1j * psi)

        def ll(xs, ys):
            z = rot * ((np.asarray(xs, float) - W / 2) - 1j * (np.asarray(ys, float) - H / 2))
            return tr.transform(np.real(z), np.imag(z))
        pred = mask_prob > 0.5
        lab, n = ndi.label(pred)
        out = []
        for geom, val in rfeat.shapes(lab.astype(np.int32), mask=lab > 0):
            poly = shape(geom).simplify(0.7)
            area = poly.area * gsd * gsd
            if poly.is_empty or area < CFG["min_patch_m2"]:
                continue
            lon, lat = ll(*np.array(poly.exterior.coords).T)
            clon, clat = ll(poly.centroid.x, poly.centroid.y)
            out.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[float(a), float(b)] for a, b in zip(lon, lat)]]},
                        "properties": {"problem": "low_vigour_canopy", "source": kind, "capture": r.capture,
                                       "area_m2": round(area, 3), "lat": round(float(clat), 7), "lon": round(float(clon), 7),
                                       "heading_deg": round(math.degrees(psi), 1), "gsd_cm": round(100 * gsd, 2)}})
        return out

    def footprint(i, psi, gsd):
        import cmath
        H, W = TIHAN["rgb"].shape[-2:]
        z = [gsd * cmath.exp(-1j * psi) * complex(u - W / 2, -(v - H / 2)) for u, v in [(0, 0), (W, 0), (W, H), (0, H), (0, 0)]]
        return [GEO["E"][i] + q.real for q in z], [GEO["N"][i] + q.imag for q in z]

    # which corrections each geotag method applies: (heading offset from matching, ground scale from matching)
    GEO_VARIANTS = {"as recorded: sensor yaw, lens model": (False, False), "+ measured heading offset": (True, False),
                    "+ measured ground scale": (False, True), "+ measured heading offset and ground scale": (True, True)}

    def run_map():
        fl = np.flatnonzero(SPLIT != "panel")
        pairs = match_pairs()
        off, k_img, spread = fit_pose(pairs)
        k_lens = float(np.nanmedian(GEO["gsd"][fl] / GEO["agl"][fl]))
        # the map applies the corrections that won on held-out pairs (fitted on all pairs); too few pairs -> as recorded
        if len(pairs) >= 10:
            gtest, gper, best = geotag_test(pairs)
            gtest.to_csv(ADIR / "geotag_train_test.csv", index=False)
            gper.to_csv(ADIR / "geotag_test_pairs.csv", index=False)
        else:
            gtest, best = pd.DataFrame(), "as recorded: sensor yaw, lens model"
        use_off, use_k = GEO_VARIANTS[best]
        psi = (TIHAN["meta"].yaw.to_numpy(float) + (off if use_off else 0.0)) % (2 * math.pi)
        gsd = GEO["gsd"] * (k_img / k_lens if use_k else 1.0)
        hinfo = {"pairs matched": len(pairs), "camera offset from sensor yaw (deg)": math.degrees(off),
                 "spread of the offset (deg, median)": spread, "ground scale from matching (cm/px per m height)": 100 * k_img,
                 "ground scale from the lens model (cm/px per m height)": 100 * k_lens,
                 "ground scale used": "image matching" if use_k else "lens model",
                 "heading used": "sensor yaw + offset" if use_off else "sensor yaw", "chosen by": "lowest held-out error"}
        te = np.flatnonzero(SPLIT == "test")
        model = (EXP or {}).get("models", {}).get("low-vigour canopy", {}).get("P1 SCOUT-Fusion (DINOv3 encoder)")
        ds = {"rgb": TIHAN["rgb"], "mask": TGT["low"]}
        prob = predict(model.to(DEVICE), ds, te) if model is not None else None
        feats = []
        for i in fl:
            feats += patches(TGT["low"][i].astype(np.float32), i, psi[i], gsd[i], "NDRE (multispectral reference)")
        if prob is not None:
            for k, i in enumerate(te):
                feats += patches(prob[k], i, psi[i], gsd[i], "P1 from RGB")
        gdir = OUT_DIR / "geotags"
        fc = {"type": "FeatureCollection", "features": feats}
        (gdir / "low_vigour_patches.geojson").write_text(json.dumps(fc))
        pd.DataFrame([f["properties"] for f in feats]).to_csv(gdir / "low_vigour_patches.csv", index=False)
        write_kml(feats, gdir / "low_vigour_patches.kml")
        try:
            sat = satellite_picture(psi, gsd, feats, te, fl)
        except Exception:
            traceback.print_exc()
            sat = None
        try:                                         # interactive map over satellite imagery, written to a file only
            import folium
            meta = TIHAN["meta"]
            fmap = folium.Map(location=[float(meta.lat.iloc[fl].mean()), float(meta.lon.iloc[fl].mean())], zoom_start=20,
                              max_zoom=23, tiles=None)
            folium.TileLayer(tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                             attr="Esri, Maxar, Earthstar Geographics", name="satellite", max_zoom=23, max_native_zoom=19).add_to(fmap)
            colors = {"NDRE (multispectral reference)": "#2a78d6", "P1 from RGB": "#eb6834"}
            for kind, c in colors.items():
                sub = {"type": "FeatureCollection", "features": [f for f in feats if f["properties"]["source"] == kind]}
                if sub["features"]:
                    folium.GeoJson(sub, name=kind, style_function=lambda _f, c=c: {"color": c, "weight": 0.5, "fillOpacity": 0.5}).add_to(fmap)
            folium.LayerControl().add_to(fmap)
            fmap.save(str(gdir / "low_vigour_map.html"))
        except ImportError:
            pass
        # static map: low-vigour share of every capture footprint (reference), test footprints outlined
        from matplotlib.collections import PolyCollection
        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        polys = [list(zip(*footprint(i, psi[i], gsd[i]))) for i in fl]
        share = np.array([TGT["low"][i].mean() / max(TGT["veg"][i].mean(), 1e-6) for i in fl])
        pc = PolyCollection(polys, array=share, cmap="Oranges", edgecolors="none", alpha=0.85)
        ax.add_collection(pc)
        for i in te:
            xs, ys = footprint(i, psi[i], gsd[i])
            ax.plot(xs, ys, color="#1baf7a", lw=0.8)
        ax.autoscale()
        ax.set_aspect("equal")
        cb = fig.colorbar(pc, ax=ax, fraction=0.04)
        cb.set_label("share of the canopy with low NDRE", fontsize=7)
        ax.set_xlabel("m east", fontsize=8)
        ax.set_ylabel("m north", fontsize=8)
        ax.set_title("5 · low-vigour canopy across the plot (test captures outlined in green)", fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(ADIR / "plot_map.png", dpi=150)
        H = pd.DataFrame([hinfo])
        H.to_csv(ADIR / "geotag_heading_check.csv", index=False)
        return {"heading": H, "fig": fig, "patches": len(feats), "psi": psi, "geotag_test": gtest, "sat_fig": sat}

    try:
        MAP = run_map() if TIHAN else None
    except Exception:
        traceback.print_exc()
        MAP = None
    if MAP:
        _out = mo.vstack([mo.md(f"## 5 · Map\n{MAP['patches']} low-vigour patches written to `geotags/low_vigour_patches.geojson` "
                                "(`.csv`, and `.kml` for Google Earth or QGIS). Heading = sunlight-sensor yaw plus the offset "
                                "found by image matching:"),
                          mo.ui.table(MAP["heading"].round(3), selection=None),
                          mo.md("**Where the tags land** (also `analysis/geotag_satellite.png`):"),
                          MAP["sat_fig"] if MAP["sat_fig"] is not None else mo.md("satellite picture failed (see the log)"),
                          mo.md("**Is the geotagging accurate? Train / test.** A ground point seen in two overlapping captures "
                                "should get the same lat/lon from each. Heading offset and ground scale are fitted on four "
                                "runs of the flight and scored on the fifth, in turn; the map uses the method with the lowest "
                                "held-out error. This measures how well the captures "
                                "agree with each other; the absolute position also carries the camera's GPS error (a few "
                                "metres for a standard GPS, a few cm with RTK)."),
                          mo.ui.table(MAP["geotag_test"].round(3), selection=None) if len(MAP["geotag_test"])
                          else mo.md("fewer than 10 matched pairs: no geotag test"),
                          MAP["fig"]])
    else:
        _out = mo.md("## 5 · map skipped (see the log)")
    _out
    return (MAP,)


@app.cell
def _(ADIR, CFG, CHECKS, EXP, GAP, MAP, TGT, mo, pd):
    # ================================ findings, from this run's numbers ================================
    def findings():
        out = []
        if len(CHECKS):
            out.append(f"**Data:** {int((CHECKS.result == 'PASS').sum())} checks pass, {int((CHECKS.result == 'WARN').sum())} "
                       f"warnings, {int((CHECKS.result == 'FAIL').sum())} failures.")
        if TGT:
            out.append(f"**Targets:** vegetation = NDVI > {TGT['t_veg']:.3f}; low-vigour canopy = vegetation with NDRE < "
                       f"{TGT['t_low']:.3f} (the plot's lowest {CFG['low_pct']}%).")
        if EXP:
            for task, g in EXP["table"].groupby("task", sort=False):
                out.append(f"**{task} from RGB** (IoU, test blocks): " + "; ".join(f"{r.model} {r.IoU:.3f}" for r in g.itertuples()) + ".")
            r2 = EXP["r2"]
            out.append("NDRE rebuilt from RGB colours (R² on test blocks): " + "; ".join(
                f"{r.model} {r[2]:.3f}" for r in r2.itertuples()) + ".")
        if len(GAP):
            out.append("Train vs test IoU: " + "; ".join(f"{r.task} · {r.model.split(' (')[0]} {r[3]:.3f} → {r[5]:.3f}"
                                                        for r in GAP.itertuples()) + ".")
        if MAP:
            h = MAP["heading"].iloc[0]
            out.append(f"**Map:** {MAP['patches']} patches geotagged; camera heading = sensor yaw {h['camera offset from sensor yaw (deg)']:+.0f}° "
                       f"(from {int(h['pairs matched'])} matched capture pairs, spread {h['spread of the offset (deg, median)']:.0f}°).")
            g = MAP.get("geotag_test")
            if g is not None and len(g):
                r_ = g.set_index("method")
                out.append("**Geotag train / test** (the same ground point seen in two captures; median distance between its "
                           "two tags on held-out pairs): " + "; ".join(f"{m} {r_.loc[m, 'test median (m)']:.2f} m (train "
                           f"{r_.loc[m, 'train median (m)']:.2f} m)" for m in r_.index) + ".")
        return out
    FINDINGS = findings()
    (ADIR / "findings.md").write_text("\n".join(f"- {f}" for f in FINDINGS), encoding="utf-8")
    mo.md("## Findings (generated from this run's numbers)\n" + "\n".join(f"- {f}" for f in FINDINGS))
    return (FINDINGS,)


@app.cell
def _(CFG, EXP, GEO, MAP, OUT_DIR, SPLIT, TGT, json, mo, np, torch, traceback):
    # ================================ 6 · export for the Jetson (same interface as notebook 04) ================================
    def export():
        import copy
        m = EXP["models"]["low-vigour canopy"]["P1 SCOUT-Fusion (DINOv3 encoder)"]

        class _W(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, rgb, thermal, lidar, present):
                return torch.softmax(self.m(rgb, thermal, lidar, present)["logits"], 1)

        w = _W(copy.deepcopy(m).float().cpu()).eval()
        c = CFG["crop"]
        args = (torch.randn(1, 3, c, c), torch.zeros(1, 2, c // 4, c // 4), torch.zeros(1, 2, c // 4, c // 4),
                torch.tensor([[1.0, 0.0, 0.0]]))
        path = OUT_DIR / "scout_tihan_low_vigour.onnx"
        names = ["rgb", "thermal", "lidar", "present"]
        try:
            torch.onnx.export(w, args, str(path), input_names=names, output_names=["probs"], opset_version=18, dynamo=True)
        except Exception as e:
            print("dynamo export failed, legacy exporter:", repr(e)[:120])
            torch.onnx.export(w, args, str(path), input_names=names, output_names=["probs"], opset_version=17, dynamo=False)
        import onnxruntime as ort
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = w(*args).numpy()
        out = sess.run(None, {i.name: a.numpy() for i, a in zip(sess.get_inputs(), args)})[0]
        fl = SPLIT != "panel"
        h = MAP["heading"].iloc[0] if MAP else None           # the ground scale the map used (image matching if possible)
        scale = (h["ground scale from matching (cm/px per m height)"] / h["ground scale from the lens model (cm/px per m height)"]
                 if h is not None and h.get("ground scale used") == "image matching" else 1.0)
        cfg = {"inputs": {"rgb": f"[1,3,{c},{c}] RGB/255 then ImageNet mean/std", "thermal": f"[1,2,{c // 4},{c // 4}] (unused)",
                          "lidar": f"[1,2,{c // 4},{c // 4}] (unused)", "present": "[1,3] flags rgb, thermal, lidar"},
               "output": "probs [1,2,H,W]: other, low-vigour canopy", "problem": "low_vigour_canopy",
               "trained_on": "TiHAN MicaSense RedEdge flight, Rajendranagar (Hyderabad), 17 Sep 2019; targets from NDRE",
               "input_note": "RGB made from the camera's narrow blue/green/red bands (reflectance, gamma 2.2); a consumer RGB "
                             "camera looks different, so check on SCOUT's own frames before trusting it",
               "gsd_cm_train": float(100 * np.nanmedian(GEO["gsd"][fl]) * scale), "tile_px": c, "encoder": CFG["encoder"],
               "thresholds": {"ndvi_vegetation": TGT["t_veg"], "ndre_low": TGT["t_low"]},
               "max_abs_error_vs_pytorch": float(np.abs(out - ref).max())}
        # the random forest won both tasks on this flight (6 Oct runs), so it ships too: per-pixel colour features
        # (colour_features, 7 values) -> class; load with joblib on the Jetson (scikit-learn)
        import joblib
        cfg["best_method"] = {}
        for task, mods in EXP["models"].items():
            rf = mods.get("T1 random forest on colour features")
            if rf is not None:
                f = OUT_DIR / f"scout_tihan_rf_{task.replace(' ', '_').replace('-', '_')}.joblib"
                joblib.dump(rf, f, compress=3)
                cfg["best_method"][task] = {"model": f.name, "features": "colour_features(rgb8): 7 per-pixel colour values"}
        (OUT_DIR / "scout_tihan_low_vigour_config.json").write_text(json.dumps(cfg, indent=2))
        return cfg

    try:
        ONNX_INFO = export() if (EXP and EXP["models"].get("low-vigour canopy", {}).get("P1 SCOUT-Fusion (DINOv3 encoder)") is not None) else None
    except Exception:
        traceback.print_exc()
        ONNX_INFO = None
    mo.md(f"**Exported** `scout_tihan_low_vigour.onnx` (max difference from PyTorch {ONNX_INFO['max_abs_error_vs_pytorch']:.1e}); "
          "run it on the Jetson with `jetson/scout_pipeline_infer.py`." if ONNX_INFO else "Export skipped.")
    return (ONNX_INFO,)


@app.cell
def _(ADIR, CFG, DEVICE, EXP, FINDINGS, MAP, ONNX_INFO, OUT_DIR, Path, T_START, json, mo, time, timm, torch, zipfile):
    # ================================ results zip + download ================================
    import platform

    def write_run_info():
        info = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes_total": round((time.time() - T_START) / 60, 1),
                "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
                "python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                "marimo": mo.__version__,
                # the Drive link opens the TiHAN data, whose licence is unstated: never write it into shareable results
                "config": CFG | {"pack_url": "(set)" if CFG["pack_url"] else ""},
                "parts_completed": {"models": EXP is not None, "map": MAP is not None, "export": ONNX_INFO is not None},
                "findings": FINDINGS}
        (ADIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    def results_zip():
        zp = OUT_DIR.parent / f"scout_results_tihan_{time.strftime('%Y%m%d-%H%M')}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and p.suffix not in {".onnx", ".data", ".pt", ".npy"}:
                    z.write(p, Path("scout_tihan_outputs") / p.relative_to(OUT_DIR))
        return zp

    def models_zip():
        zp = OUT_DIR.parent / "scout_tihan_models.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and (p.suffix in {".onnx", ".data", ".joblib"} or p.name.endswith("_config.json")):
                    z.write(p, Path("scout_tihan_models") / p.relative_to(OUT_DIR))
        return zp.read_bytes()

    write_run_info()
    RESULTS_ZIP = results_zip()
    mo.vstack([mo.md(f"## Download results\n`{RESULTS_ZIP.name}` ({RESULTS_ZIP.stat().st_size / 1e6:.1f} MB): every table, figure, "
                     "geotag file and `analysis/run_info.json`. Press the button once, then on your PC run "
                     "`python tools/fetch_results.py` to unpack it into `08_Code_Notebooks/results/`."),
               mo.hstack([mo.download(data=RESULTS_ZIP.read_bytes(), filename=RESULTS_ZIP.name, mimetype="application/zip",
                                      label="Download results (zip)"),
                          mo.download(data=models_zip, filename="scout_tihan_models.zip", mimetype="application/zip",
                                      label="Download model + ONNX (zip)")], justify="start")])
    return (RESULTS_ZIP,)


if __name__ == "__main__":
    app.run()
