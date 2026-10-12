# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.20",
#     "torch>=2.7",
#     "torchvision>=0.22",
#     "timm>=1.0.20",
#     "numpy>=1.26",
#     "pandas>=2.0",
#     "scikit-learn>=1.4",
#     "matplotlib>=3.8",
#     "pillow>=10",
#     "opencv-python-headless>=4.9",
#     "openpyxl>=3.1",
#     "pyproj>=3.6",
#     "folium>=0.16",
#     "onnx>=1.16",
#     "onnxscript>=0.3",
#     "onnxruntime>=1.18",
#     "gdown>=5.2",
# ]
# ///
"""SCOUT-IMPaCT: the IMPaCT-UAV multi-stage paddy dataset (IIT Tirupati, Vijayawada region, Kharif 2025; DJI Mavic 3
Multispectral: 20 MP RGB + green, red, red-edge, NIR) with the same strategy as notebooks 04 and 05: data checks, slabs,
traditional vs proposed, a test on a field the models never saw, vigour by stage, geotags, ONNX export, results zip.

The full dataset is 415 GB, so this notebook samples a few captures from every flight and packs them small.
on the PC:  SCOUT_IMPACT_DIR=<folder with Field001_3acres, Field002_2acres> python 06_impact_multistage_paddy.py
            (a Google Drive for desktop folder works; only the sampled files are read) -> writes impact_pack.zip
molab:      upload impact_pack.zip next to this notebook, or set SCOUT_IMPACT_URL to its Google Drive share link; Run all.
"""

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import copy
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
    import timm
    T_START = time.time()
    return (F, Image, Path, T_START, ThreadPoolExecutor, copy, json, math, mo, nn, np, os, pd, plt, re, shutil, time,
            timm, torch, traceback, zipfile)


@app.cell
def _(mo):
    mo.md(r"""
    # SCOUT-IMPaCT: growth stages from the air, on a field the model never saw

    **The data.** IMPaCT-UAV-MsRGB (Sukanya, Sai, Neshika, Sarvendranath; IIT Tirupati with DroneHub; IEEE DataPort
    10.21227/475s-fq42; CC BY 4.0): two paddy fields (3 and 2 acres) in the **Vijayawada region of Andhra Pradesh**, flown
    from nursery to harvest in **Kharif 2025** with a DJI Mavic 3 Multispectral (20 MP RGB; green, red, red-edge and
    near-infrared at 5 MP; about 1 cm per pixel). Each flight folder is named with its field, date and **growth stage**
    (nursery, vegetative, booting, flowering, mature, harvest). It is the nearest public multi-stage drone set to Telangana:
    same Kharif calendar, same Krishna-Godavari rice belt.

    **What it answers for SCOUT**

    | Step | Question |
    |---|---|
    | **1** data and checks | Which flights and stages are there; is every capture complete, calibrated and geolocated? |
    | **2** growth stage from RGB | Traditional CNN vs P1 (DINOv3 encoder), and P1 with the multispectral layer added. Tested two ways: photos of the same fields (easy) and **a field the model never saw** (honest) |
    | **3** vigour by stage | NDVI and NDRE through the season, per field; the flight dates against the team's DAT table |
    | **4** map | Every sampled capture's footprint with its predicted stage |
    | **5** Jetson | The RGB stage model exported: on the drone it can set the crop stage for the stage prior automatically |

    No pests or diseases are labelled in this release, so it cannot score detection; it gives SCOUT the one thing no
    other public set had: **the crop stage on every flight**.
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
    DATA_DIR = Path(os.environ.get("SCOUT_DATA", "scout_impact_data")).resolve()
    OUT_DIR = Path(os.environ.get("SCOUT_OUT", "scout_impact_outputs")).resolve()
    ADIR = OUT_DIR / "analysis"
    for _d in (DATA_DIR, ADIR, OUT_DIR / "geotags"):
        _d.mkdir(parents=True, exist_ok=True)
    CFG = dict(
        seed=11,
        raw_dir=os.environ.get("SCOUT_IMPACT_DIR", ""),               # folder with Field001_3acres / Field002_2acres
        pack=os.environ.get("SCOUT_IMPACT_PACK", "impact_pack.zip"),
        pack_url=os.environ.get("SCOUT_IMPACT_URL", ""),              # optional Google Drive share link of the pack
        per_flight=6 if SMOKE else 24,                                # captures sampled from every flight folder
        rgb_size=(512, 384), ms_size=(128, 96),                       # stored sizes (the same ground area)
        rgb_keep=0.50, ms_keep=0.60,                                  # centre share kept: the MS camera sees less ground
        rgb_hfov=70.3,                                                # Mavic 3M RGB horizontal field of view, deg
        encoder=os.environ.get("SCOUT_ENCODER", "tiny" if SMOKE else "convnext_tiny.dinov3_lvd1689m"),
        epochs=1 if SMOKE else 20, batch=4 if SMOKE else 32, lr=3e-4, img=(256, 192) if SMOKE else (448, 336),
        transplant_dates={},                                          # e.g. {"F1": "2025-07-20"}: these win over everything
        # the dataset paper's crop calendar (Sukanya et al., arXiv 2601.01084, Table III): seedlings transplanted on 12 July
        # 2025 on the 5-acre study area (both fields); used when Field_Records.xlsx gives no date
        transplant_paper={"F1": "2025-07-12", "F2": "2025-07-12"},
        # fit guard (as in notebooks 04 and 05): overfitting = train accuracy above validation by more than overfit_gap;
        # underfitting = train accuracy below underfit; one retrain with the remedy, the better validation kept
        fit_guard=True, overfit_gap=0.10, underfit=0.80, patience=0,
        # 3b sensor plan: thermal off below 40% canopy cover or above 50% open water, on from 70% cover; LiDAR on once the
        # lowest documented plant height (02 Kharif table) reaches 30 cm
        thermal_off_cover=0.40, thermal_on_cover=0.70, thermal_max_water=0.50, lidar_min_height_cm=30.0,
    )
    CFG.update(json.loads(os.environ.get("SCOUT_CFG", "{}")))
    _gpu = torch.cuda.get_device_name(0) if GPU else "none (CPU)"
    mo.vstack([mo.md(f"### Settings\nMode **{MODE}** on **{_gpu}**; encoder `{CFG['encoder']}`; data `{DATA_DIR}`; results `{OUT_DIR}`."),
               mo.ui.table(pd.DataFrame({"setting": list(CFG), "value": [str(v) for v in CFG.values()]}), selection=None, page_size=8)])
    return ADIR, AMP, CFG, DATA_DIR, DEVICE, GPU, MODE, OUT_DIR, SMOKE


@app.cell
def _(Image, np, re):
    # ================================ DJI Mavic 3M files: names, XMP, relative reflectance ================================
    FOLDER = re.compile(r"F(\d+)_(\d+)_(\d{4})_(\d{2})_(\d{2})_(\d{4})_(.+)$")
    RGB_FILE = re.compile(r"(?:DJI_)?(\d{14})_(\d{4})_D\.jpe?g$", re.I)
    MS_FILE = re.compile(r"(?:DJI_)?(\d{14})_(\d{4})_MS[_ ](G|R|RE|NIR)\.tiff?$", re.I)
    MS_BANDS = ["G", "R", "RE", "NIR"]

    def stage_name(s):
        s = s.lower().replace("_stage", "").replace("stage", "").strip("_ ")
        return {"veg": "vegetative", "vegetation": "vegetative", "maturity": "mature", "harvesting": "harvest"}.get(s, s)

    def xmp_text(raw, key):
        m = re.search(rf'{key}="([^"]*)"', raw) or re.search(rf"<{key}>([^<]*)</{key}>", raw)
        return m.group(1).strip() if m else None

    def xmp_num(raw, *keys):
        for k in keys:
            v = xmp_text(raw, k)
            if v is not None:
                try:
                    return float(v.replace("+", ""))
                except ValueError:
                    pass
        return None

    def xmp_raw(path):
        """DJI XMP text: JPEGs keep it in a header block; TIFFs in tag 700, which can sit after the pixel data."""
        if path.suffix.lower() in (".tif", ".tiff"):
            try:
                with Image.open(path) as im:
                    x = im.tag_v2.get(700)
                if isinstance(x, tuple):
                    x = b"".join(v if isinstance(v, (bytes, bytearray)) else str(v).encode() for v in x)
                if x:
                    return x.decode("utf-8", "ignore") if isinstance(x, (bytes, bytearray)) else str(x)
            except Exception:
                pass
            return path.read_bytes().decode("latin-1", "ignore")
        return path.read_bytes()[:600_000].decode("latin-1", "ignore")

    def dji_meta(path):
        """GPS, height above take-off and gimbal angles from DJI's XMP (falls back to EXIF GPS)."""
        raw = xmp_raw(path)
        md = {"lat": xmp_num(raw, "drone-dji:GpsLatitude"), "lon": xmp_num(raw, "drone-dji:GpsLongitude", "drone-dji:GpsLongtitude"),
              "rel_alt": xmp_num(raw, "drone-dji:RelativeAltitude"), "abs_alt": xmp_num(raw, "drone-dji:AbsoluteAltitude"),
              "gimbal_yaw": xmp_num(raw, "drone-dji:GimbalYawDegree"), "gimbal_pitch": xmp_num(raw, "drone-dji:GimbalPitchDegree"),
              "flight_yaw": xmp_num(raw, "drone-dji:FlightYawDegree"), "black": xmp_num(raw, "drone-dji:BlackLevel"),
              "gain": xmp_num(raw, "drone-dji:SensorGain"), "exposure_us": xmp_num(raw, "drone-dji:ExposureTime"),
              "irradiance": xmp_num(raw, "drone-dji:Irradiance"), "gain_adj": xmp_num(raw, "drone-dji:SensorGainAdjustment"),
              "cx": xmp_num(raw, "drone-dji:CalibratedOpticalCenterX"), "cy": xmp_num(raw, "drone-dji:CalibratedOpticalCenterY")}
        vig = xmp_text(raw, "drone-dji:VignettingData")
        md["vignetting"] = [float(v) for v in re.split(r"[,\s]+", vig.strip()) if v] if vig else []
        if md["lat"] is None:
            try:
                with Image.open(path) as im:
                    gps = im.getexif().get_ifd(0x8825)
                dms = lambda v: sum(float(t) / 60 ** i for i, t in enumerate(v))
                md["lat"] = dms(gps[2]) * (-1 if gps.get(1) == "S" else 1)
                md["lon"] = dms(gps[4]) * (-1 if gps.get(3) == "W" else 1)
            except Exception:
                pass
        if md["exposure_us"] is None:
            try:
                with Image.open(path) as im:
                    e = im.getexif().get_ifd(0x8769).get(33434)
                md["exposure_us"] = float(e) * 1e6 if e else None
            except Exception:
                pass
        return md

    def ms_reflectance(path, md):
        """DJI's multispectral model: (DN - black) / 65535, vignetting correction around the calibrated optical centre,
        divided by gain x exposure, times SensorGainAdjustment, over the sunlight sensor's irradiance. The result is a
        relative reflectance: band ratios (NDVI, NDRE) are what this notebook uses."""
        with Image.open(path) as im:
            p = np.asarray(im, np.float32)
        h, w = p.shape
        p = (p - (md["black"] or 0.0)) / 65535.0
        if md["vignetting"]:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r = np.hypot(xx - (md["cx"] or w / 2), yy - (md["cy"] or h / 2))
            corr = np.ones_like(r)
            for i, k in enumerate(md["vignetting"][:6]):
                corr += k * r ** (i + 1)
            p = p * corr
        p = p / max((md["gain"] or 1.0) * (md["exposure_us"] or 1e6) / 1e6, 1e-9)
        return (p * (md["gain_adj"] or 1.0) / max(md["irradiance"] or 1.0, 1e-9)).astype(np.float32)

    def centre(img, keep):
        h, w = img.shape[:2]
        dh, dw = int(h * (1 - keep) / 2), int(w * (1 - keep) / 2)
        return img[dh:h - dh, dw:w - dw]
    return FOLDER, MS_BANDS, MS_FILE, RGB_FILE, centre, dji_meta, ms_reflectance, stage_name


@app.cell
def _(CFG, DATA_DIR, FOLDER, Image, MS_BANDS, MS_FILE, Path, RGB_FILE, SMOKE, ThreadPoolExecutor, centre, dji_meta,
      json, mo, ms_reflectance, np, pd, shutil, stage_name, traceback, zipfile):
    # ================================ the data: flight folders -> sampled slabs (or the pack on molab) ================================
    STORE = DATA_DIR / "impact_slabs"
    SIG = json.loads(json.dumps({"v": 1, "per_flight": CFG["per_flight"], "rgb": CFG["rgb_size"], "ms": CFG["ms_size"],
                                 "rgb_keep": CFG["rgb_keep"], "ms_keep": CFG["ms_keep"]}))

    def load_store():
        info = json.loads((STORE / "info.json").read_text())
        if info.get("sig") != SIG:
            return None
        return {"rgb": np.load(STORE / "rgb.npy", mmap_mode="r"), "ms": np.load(STORE / "ms.npy", mmap_mode="r"),
                "meta": pd.read_csv(STORE / "meta.csv"), "info": info}

    def index(raw):
        """Flight folders (F1_03_2025_08_16_1639_Vegetative_Stage) -> captures with one RGB and four MS files."""
        rows = []
        for d in sorted(p for p in raw.rglob("*") if p.is_dir() and FOLDER.match(p.name)):
            f, n, y, mth, day, hm, stage = FOLDER.match(d.name).groups()
            caps = {}
            for p in d.iterdir():
                m = RGB_FILE.match(p.name)
                if m:
                    caps.setdefault((m.group(1), m.group(2)), {})["rgb"] = p
                m = MS_FILE.match(p.name)
                if m:
                    caps.setdefault((m.group(1), m.group(2)), {})[m.group(3).upper()] = p
            for (ts, num), files in sorted(caps.items()):
                if "rgb" in files and all(b in files for b in MS_BANDS):
                    rows.append({"field": f"F{int(f)}", "survey": int(n), "flight": d.name, "date": f"{y}-{mth}-{day}",
                                 "stage": stage_name(stage), "stage_folder": stage, "stamp": ts, "number": int(num), **files})
        return pd.DataFrame(rows)

    def build(raw):
        import cv2
        idx = index(raw)
        if not len(idx):
            raise FileNotFoundError(f"no flight folders with RGB + 4 MS files under {raw}")
        rng = np.random.default_rng(CFG["seed"])
        take = []
        for _f, g in idx.groupby("flight"):                    # evenly spread captures from every flight
            k = np.linspace(0, len(g) - 1, min(CFG["per_flight"], len(g))).round().astype(int)
            take.append(g.iloc[np.unique(k)])
        sel = pd.concat(take, ignore_index=True)
        W, H = CFG["rgb_size"]
        w, h = CFG["ms_size"]

        def one(r):
            md = dji_meta(Path(r["rgb"]))
            with Image.open(r["rgb"]) as im:
                rgb = np.asarray(im.convert("RGB"))
            rgb = cv2.resize(centre(rgb, CFG["rgb_keep"]), (W, H), interpolation=cv2.INTER_AREA)
            bands, mmd = [], {}
            for b in MS_BANDS:
                bm = dji_meta(Path(r[b]))
                mmd[b] = bm
                bands.append(ms_reflectance(Path(r[b]), bm))
            ref = cv2.resize(bands[0], (bands[0].shape[1] // 2, bands[0].shape[0] // 2), interpolation=cv2.INTER_AREA)
            gref = cv2.magnitude(cv2.Sobel(ref, cv2.CV_32F, 1, 0), cv2.Sobel(ref, cv2.CV_32F, 0, 1))
            out, ok = [], True
            for k, b in enumerate(bands):
                bh = cv2.resize(b, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
                if k:
                    g = cv2.magnitude(cv2.Sobel(bh, cv2.CV_32F, 1, 0), cv2.Sobel(bh, cv2.CV_32F, 0, 1))
                    try:
                        _c, M = cv2.findTransformECC(gref / (gref.max() + 1e-6), g / (g.max() + 1e-6), np.eye(2, 3, dtype=np.float32),
                                                     cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
                        bh = cv2.warpAffine(bh, M, (bh.shape[1], bh.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
                    except cv2.error:
                        ok = False
                out.append(cv2.resize(centre(bh, CFG["ms_keep"]), (w, h), interpolation=cv2.INTER_AREA))
            return rgb.transpose(2, 0, 1), np.stack(out).astype(np.float16), md, mmd, ok
        STORE.mkdir(parents=True, exist_ok=True)
        rgb_arr = np.lib.format.open_memmap(STORE / "rgb.npy", "w+", np.uint8, (len(sel), 3, H, W))
        ms_arr = np.lib.format.open_memmap(STORE / "ms.npy", "w+", np.float16, (len(sel), 4, h, w))
        rows = []
        with ThreadPoolExecutor(4 if SMOKE else 8) as pool:
            for i, (r, (rgb, ms, md, mmd, ok)) in enumerate(zip(sel.to_dict("records"), pool.map(one, sel.to_dict("records")))):
                rgb_arr[i], ms_arr[i] = rgb, ms
                rows.append({k: r[k] for k in ("field", "survey", "flight", "date", "stage", "stage_folder", "stamp", "number")}
                            | {k: md[k] for k in ("lat", "lon", "rel_alt", "abs_alt", "gimbal_yaw", "gimbal_pitch", "flight_yaw")}
                            | {f"irradiance_{b}": mmd[b]["irradiance"] for b in MS_BANDS} | {"ms_aligned": ok, "rgb_file": Path(r["rgb"]).name})
        rgb_arr.flush()
        ms_arr.flush()
        pd.DataFrame(rows).to_csv(STORE / "meta.csv", index=False)
        recs = sorted(raw.rglob("Field_Records.xlsx"))
        if recs:
            shutil.copy(recs[0], STORE / "Field_Records.xlsx")
        info = {"sig": SIG, "title": "IMPaCT-UAV-MsRGB (IIT Tirupati), Vijayawada region, Kharif 2025", "ms_bands": MS_BANDS,
                "source": "https://doi.org/10.21227/475s-fq42", "licence": "CC BY 4.0", "flights": int(sel.flight.nunique()),
                "captures_in_flights": int(len(idx))}
        (STORE / "info.json").write_text(json.dumps(info, indent=2))
        with zipfile.ZipFile(DATA_DIR / "impact_pack.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in STORE.iterdir():
                z.write(f, f"impact_slabs/{f.name}")
        return load_store()

    def get_data():
        if (STORE / "info.json").exists():
            ds = load_store()
            if ds is not None:
                return ds, "cached slabs"
        if CFG["raw_dir"] and Path(CFG["raw_dir"]).exists():
            return build(Path(CFG["raw_dir"])), f"sampled from {CFG['raw_dir']}"
        pack = Path(CFG["pack"])
        if not pack.exists() and CFG["pack_url"]:
            import gdown
            m = __import__("re").search(r"(?:/d/|[?&]id=)([\w-]{20,})", CFG["pack_url"])   # file id from a share link
            got = (gdown.download(id=m.group(1), output=str(DATA_DIR / "impact_pack.zip"), quiet=True) if m else
                   gdown.download(CFG["pack_url"], str(DATA_DIR / "impact_pack.zip"), quiet=True))
            pack = DATA_DIR / "impact_pack.zip"
            if not got or not pack.exists() or not zipfile.is_zipfile(pack):
                raise RuntimeError("could not download impact_pack.zip: in Google Drive set Share -> General access -> "
                                   "'Anyone with the link', and paste the file's share link (not a folder link)")
        if pack.exists():
            if STORE.exists():
                shutil.rmtree(STORE)
            with zipfile.ZipFile(pack) as z:
                z.extractall(DATA_DIR)
            ds = load_store()
            if ds is None:
                raise RuntimeError("impact_pack.zip was made with other settings; rebuild it from the flight folders")
            return ds, f"unpacked {pack.name}"
        raise FileNotFoundError("no IMPaCT data: set SCOUT_IMPACT_DIR to the folder with the flight folders (on the PC), "
                                "or put impact_pack.zip next to this notebook, or set SCOUT_IMPACT_URL to its share link")

    try:
        IMPACT, _how = get_data()
    except Exception:
        traceback.print_exc()
        IMPACT, _how = None, "not found (see the log for how to provide it)"
    mo.md(f"**Data:** {len(IMPACT['meta']) if IMPACT else 0} sampled captures, {_how}." +
          (f" Pack for molab: `{DATA_DIR / 'impact_pack.zip'}`." if IMPACT and (DATA_DIR / 'impact_pack.zip').exists() else ""))
    return (IMPACT,)


@app.cell
def _(ADIR, CFG, DATA_DIR, IMPACT, mo, np, pd, re):
    # ================================ 1 · checks, flights per stage, days after transplanting ================================
    STAGE_ORDER = ["nursery", "vegetative", "tillering", "booting", "heading", "flowering", "milking", "dough", "mature", "harvest"]

    def records_transplant():
        """Transplanting date per field from Field_Records.xlsx (best effort: a row that mentions transplanting and holds a
        date; the sheet or a cell names the field), else the paper's crop calendar. Dates in `transplant_dates` win."""
        import datetime as dt
        out = {k: pd.Timestamp(v) for k, v in CFG["transplant_paper"].items()}
        p = DATA_DIR / "impact_slabs" / "Field_Records.xlsx"
        if p.exists():
            try:
                for sheet, df in pd.read_excel(p, sheet_name=None, header=None).items():
                    for row in df.itertuples(index=False):
                        txt = " ".join(str(v) for v in row if isinstance(v, str)).lower()
                        if "transplant" not in txt:
                            continue
                        dates = [pd.Timestamp(v) for v in row if isinstance(v, (dt.date, dt.datetime, pd.Timestamp))]
                        dates += [pd.Timestamp(m) for v in row if isinstance(v, str)
                                  for m in re.findall(r"20\d\d-\d\d-\d\d", v)]
                        f = "F1" if ("001" in sheet or "field 1" in txt or "f1" in txt) else (
                            "F2" if ("002" in sheet or "field 2" in txt or "f2" in txt) else None)
                        if dates and f:
                            out.setdefault(f, min(dates))
            except Exception as e:
                print("Field_Records.xlsx not read:", repr(e)[:120])
        out.update({k: pd.Timestamp(v) for k, v in CFG["transplant_dates"].items()})
        return out

    def ndvi_stats(ms):
        ms = np.asarray(ms, np.float32)
        g, r, re_, nir = ms
        ndvi = (nir - r) / (nir + r + 1e-6)
        ndre = (nir - re_) / (nir + re_ + 1e-6)
        veg = ndvi > 0.3
        return (float(np.median(ndvi[veg])) if veg.any() else np.nan, float(np.median(ndre[veg])) if veg.any() else np.nan,
                float(veg.mean()))

    def run_checks():
        meta = IMPACT["meta"].copy()
        st = np.array([ndvi_stats(IMPACT["ms"][i]) for i in range(len(meta))])
        meta["ndvi_veg"], meta["ndre_veg"], meta["veg_frac"] = st[:, 0], st[:, 1], st[:, 2]
        out = []

        def add(check, ok, detail, level="FAIL"):
            out.append({"check": check, "result": "PASS" if ok else level, "detail": detail})
        add("RGB + 4 multispectral bands per capture", IMPACT["ms"].shape[1] == 4, f"{len(meta)} captures")
        add("two fields, several stages", meta.field.nunique() >= 1 and meta.stage.nunique() >= 2,
            f"fields {sorted(meta.field.unique())}; stages {sorted(meta.stage.unique())}", "WARN")
        add("GPS present", meta.lat.notna().mean() > 0.95, f"{meta.lat.notna().mean():.0%} of captures")
        ok_gps = meta.lat.between(15.5, 17.5).all() and meta.lon.between(80.0, 81.5).all()
        add("GPS in the Vijayawada region (15.5-17.5 N, 80-81.5 E)", bool(ok_gps),
            f"lat {meta.lat.min():.4f}-{meta.lat.max():.4f}, lon {meta.lon.min():.4f}-{meta.lon.max():.4f}", "WARN")
        add("height above take-off recorded", meta.rel_alt.notna().mean() > 0.9,
            f"median {meta.rel_alt.median():.1f} m" if meta.rel_alt.notna().any() else "missing", "WARN")
        add("multispectral bands aligned", meta.ms_aligned.mean() > 0.9, f"{(~meta.ms_aligned.astype(bool)).sum()} captures "
            "kept unaligned bands", "WARN")
        add("NDVI of vegetation plausible (0.3-0.95)", bool(meta.ndvi_veg.between(0.3, 0.95).mean() > 0.8),
            f"median per capture {meta.ndvi_veg.median():.3f}", "WARN")
        C = pd.DataFrame(out)
        flights = (meta.groupby(["field", "flight", "date", "stage"]).agg(captures=("stamp", "size"), ndvi=("ndvi_veg", "median"),
                                                                        ndre=("ndre_veg", "median"), cover=("veg_frac", "median"))
                   .reset_index().sort_values(["field", "date"]))
        td = records_transplant()
        flights["DAT"] = [(pd.Timestamp(d) - td[f]).days if f in td else np.nan for f, d in zip(flights.field, flights.date)]
        C.to_csv(ADIR / "checks.csv", index=False)
        flights.to_csv(ADIR / "flights.csv", index=False)
        return C, flights, meta

    if IMPACT:
        CHECKS, FLIGHTS, META = run_checks()
        _out = mo.vstack([mo.md(f"## 1 · Data: {len(FLIGHTS)} flights, {META.stage.nunique()} stages, {META.field.nunique()} fields"),
                          mo.ui.table(CHECKS, selection=None), mo.ui.table(FLIGHTS.round(3), selection=None, page_size=12)])
    else:
        CHECKS, FLIGHTS, META = pd.DataFrame(), pd.DataFrame(), None
        _out = mo.md("## 1 · no data yet: see the message above for how to provide it")
    _out
    return CHECKS, FLIGHTS, META, STAGE_ORDER


@app.cell
def _(AMP, CFG, DEVICE, F, copy, nn, np, time, timm, torch):
    # ================================ models: traditional CNN and P1 (DINOv3 encoder, optional multispectral branch) =====
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def autocast():
        return torch.autocast("cuda", dtype=AMP) if AMP is not None else torch.autocast("cpu", enabled=False)

    def small(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                             nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                             nn.Conv2d(64, cout, 3, 2, 1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class StageNet(nn.Module):
        """P1 for frame-level stage: RGB through the visual encoder; optionally the multispectral layer (NDVI, NDRE, NIR,
        red-edge) through a small CNN; a gate weighs the two (a missing layer gets zero weight), then a linear head."""
        def __init__(self, n, encoder="convnext_tiny.dinov3_lvd1689m", use_ms=False, freeze=False):
            super().__init__()
            self.rgb = (timm.create_model(encoder, pretrained=True, num_classes=0) if encoder != "tiny"
                        else nn.Sequential(small(3, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten()))
            d = self.rgb.num_features if hasattr(self.rgb, "num_features") else 128
            if freeze:
                for p in self.rgb.parameters():
                    p.requires_grad_(False)
            self.use_ms = use_ms
            self.ms = nn.Sequential(small(4, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten()) if use_ms else None
            self.p_rgb, self.p_ms = nn.Linear(d, 256), nn.Linear(128, 256)
            self.gate = nn.Linear(256, 1)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, n))

        def forward(self, rgb, ms=None, present_ms=None):
            z = [self.p_rgb(self.rgb(rgb))]
            if self.use_ms and ms is not None:
                z.append(self.p_ms(self.ms(ms)))
            if len(z) == 1:
                return self.head(z[0])
            g = torch.cat([self.gate(v) for v in z], 1)
            if present_ms is not None:
                g = g + torch.log(torch.stack([torch.ones_like(present_ms), present_ms], 1).clamp_min(1e-4))
            g = torch.softmax(g, 1)
            return self.head(g[:, :1] * z[0] + g[:, 1:] * z[1])

    class TimmCls(nn.Module):
        def __init__(self, name, n):
            super().__init__()
            self.m = timm.create_model(name, pretrained=True, num_classes=n)

        def forward(self, rgb, ms=None, present_ms=None):
            return self.m(rgb)

    def ms_input(ms):
        ms = ms.float()
        g, r, re_, nir = ms[:, 0], ms[:, 1], ms[:, 2], ms[:, 3]
        ndvi = (nir - r) / (nir + r + 1e-6)
        ndre = (nir - re_) / (nir + re_ + 1e-6)
        scale = nir.flatten(1).median(1).values.clamp_min(1e-6).view(-1, 1, 1)
        return torch.stack([ndvi, ndre, nir / scale - 1, re_ / scale - 1], 1).clamp(-3, 3)

    def batch(ds, idx, y, img, aug=False, rng=None):
        idx = np.asarray(idx)
        rgb = torch.from_numpy(np.ascontiguousarray(ds["rgb"][idx])).to(DEVICE).float().div_(255)
        ms = torch.from_numpy(np.ascontiguousarray(ds["ms"][idx]).astype(np.float32)).to(DEVICE)
        if aug:
            if rng.random() < 0.5:
                rgb, ms = rgb.flip(-1), ms.flip(-1)
            if rng.random() < 0.5:
                rgb, ms = rgb.flip(-2), ms.flip(-2)
            rgb = (rgb * torch.empty(len(idx), 1, 1, 1, device=DEVICE).uniform_(0.85, 1.15)).clamp_(0, 1)
        rgb = F.interpolate(rgb, size=(img[1], img[0]), mode="bilinear", align_corners=False)
        return (rgb - MEAN) / STD, ms_input(ms), torch.as_tensor(y[idx], device=DEVICE)

    @torch.no_grad()
    def predict(model, ds, idx, y, img, bs=32):
        model.eval()
        out = []
        for i in range(0, len(idx), bs):
            rgb, ms, _y = batch(ds, idx[i:i + bs], y, img)
            with autocast():
                out.append(model(rgb, ms, torch.ones(len(rgb), device=DEVICE)).float().softmax(1).cpu().numpy())
        return np.concatenate(out)

    FIT_LOG = []          # one row per training run: fit check and remedy (section 2 reports it)
    REMEDY = {"regularised": "MixUp + weight EMA + weight decay x2", "longer": "1.5x the epochs"}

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

    def fit_check(hist):
        """Train accuracy (clean training captures) against validation accuracy at the kept epoch, or at the last epoch
        when validation peaked in the first half (an early peak and the curves parting)."""
        h = [x for x in hist if x["val_accuracy"] == x["val_accuracy"]]
        if not h:
            return {"verdict": "no validation set", "train": float("nan"), "val": float("nan"), "gap": float("nan"),
                    "best epoch": len(hist), "epochs run": len(hist)}
        b = max(h, key=lambda x: x["val_accuracy"])
        gap = b["train_accuracy"] - b["val_accuracy"]
        early = b["epoch"] <= 0.5 * h[-1]["epoch"] and h[-1]["train_accuracy"] - h[-1]["val_accuracy"] > CFG["overfit_gap"]
        verdict = ("overfitting" if gap > CFG["overfit_gap"] or early else
                   "underfitting" if b["train_accuracy"] < CFG["underfit"] else "good fit")
        return {"verdict": verdict, "train": b["train_accuracy"], "val": b["val_accuracy"], "gap": gap,
                "best epoch": b["epoch"], "epochs run": h[-1]["epoch"]}

    def train(model, ds, tr, va, y, n, epochs, bs, lr, img, seed, name="", recipe="base"):
        """recipe 'base' (checked by the fit guard), 'regularised' (MixUp + weight EMA + weight decay 0.1) or 'longer'
        (1.5x epochs): the two remedies. Every epoch logs the accuracy on up to 256 clean training captures next to the
        validation accuracy; the best validation epoch is kept and training stops after `patience` epochs without a gain."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model.to(DEVICE)
        init = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if CFG["fit_guard"] and recipe == "base" and len(va) else None)
        epochs = int(round(1.5 * epochs)) if recipe == "longer" else epochs
        pre = [p for nm, p in model.named_parameters() if p.requires_grad and (nm.startswith("rgb.") or nm.startswith("m."))]
        rest = [p for nm, p in model.named_parameters() if p.requires_grad and not (nm.startswith("rgb.") or nm.startswith("m."))]
        groups = ([{"params": pre, "lr": lr * (0.1 if isinstance(model, StageNet) else 1.0)}] if pre else []) + \
            [{"params": rest, "lr": lr}]
        opt = torch.optim.AdamW(groups, weight_decay=0.1 if recipe == "regularised" else 0.05)
        steps = max(1, len(tr) // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * steps, pct_start=0.2)
        ema = Ema(model) if recipe == "regularised" else None
        tr_chk = np.sort(np.random.default_rng(seed + 1).permutation(tr)[:256])
        patience = CFG["patience"] or max(4, epochs // 3)
        best, state, hist, since = -1.0, None, [], 0
        for ep in range(epochs):
            model.train()
            perm = rng.permutation(tr)
            tot = 0.0
            for k in range(steps):
                rgb, ms, yy = batch(ds, perm[k * bs:(k + 1) * bs], y, img, True, rng)
                lam, y2 = 1.0, None
                if ema is not None and len(yy) > 1 and rng.random() < 0.5:          # MixUp on half the batches
                    lam = float(rng.beta(0.4, 0.4))
                    pm = torch.from_numpy(rng.permutation(len(yy))).to(yy.device)
                    rgb, ms, y2 = lam * rgb + (1 - lam) * rgb[pm], lam * ms + (1 - lam) * ms[pm], yy[pm]
                with autocast():
                    lg = model(rgb, ms, torch.ones(len(rgb), device=DEVICE)).float()
                    loss = F.cross_entropy(lg, yy, label_smoothing=0.1)
                    if y2 is not None:
                        loss = lam * loss + (1 - lam) * F.cross_entropy(lg, y2, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
                tot += loss.item()
            judge = ema.m if ema is not None else model
            acc = float((predict(judge, ds, va, y, img).argmax(1) == y[va]).mean()) if len(va) else float("nan")
            tra = float((predict(judge, ds, tr_chk, y, img).argmax(1) == y[tr_chk]).mean())
            hist.append({"epoch": ep + 1, "train_loss": tot / steps, "train_accuracy": tra, "val_accuracy": acc, "recipe": recipe})
            if acc > best or state is None:
                best, state, since = acc, {k: v.detach().cpu().clone() for k, v in judge.state_dict().items()}, 0
            else:
                since += 1
                if since >= patience and 2 <= ep + 1 < epochs:
                    break
        model.load_state_dict(state)
        model.history, model.fit, model.fit_best = hist, fit_check(hist), best
        if recipe != "base":
            return model.eval()
        fit0, hist0 = model.fit, hist
        row = {"model": name, "verdict": fit0["verdict"], "train": fit0["train"], "val": fit0["val"], "gap": fit0["gap"],
               "best epoch": fit0["best epoch"], "epochs run": fit0["epochs run"], "remedy": "",
               "val after remedy": float("nan"), "verdict after remedy": "", "kept": "first run"}
        if init is not None and fit0["verdict"] in ("overfitting", "underfitting"):
            fix = "regularised" if fit0["verdict"] == "overfitting" else "longer"
            print(f"  fit check: {fit0['verdict']} (train {fit0['train']:.3f}, val {fit0['val']:.3f}); retraining once with "
                  f"{REMEDY[fix]}")
            first = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(init)
            model = train(model, ds, tr, va, y, n, epochs, bs, lr, img, seed, name, fix)
            keep = model.fit_best > best
            row.update({"remedy": REMEDY[fix], "val after remedy": model.fit_best, "verdict after remedy": model.fit["verdict"],
                        "kept": "remedy" if keep else "first run"})
            if not keep:
                model.load_state_dict(first)
                model.fit, model.fit_best, model.history = fit0, best, hist0
        FIT_LOG.append(row)
        return model.eval()
    return FIT_LOG, StageNet, TimmCls, predict, train


@app.cell
def _(ADIR, CFG, FIT_LOG, IMPACT, META, STAGE_ORDER, StageNet, TimmCls, mo, np, pd, plt, predict, time, traceback,
      train):
    # ================================ 2 · growth stage from the air: same fields vs a field never seen ================================
    def run_stages():
        meta = META
        stages = [s for s in STAGE_ORDER if s in set(meta.stage)] + sorted(set(meta.stage) - set(STAGE_ORDER))
        y = meta.stage.map({s: i for i, s in enumerate(stages)}).to_numpy()
        n = len(stages)
        fields = sorted(meta.field.unique())
        rng = np.random.default_rng(CFG["seed"])
        splits = []
        # (a) the easy test: captures of the same fields and flights, split at random (neighbouring captures can overlap)
        perm = rng.permutation(len(meta))
        k1, k2 = int(0.7 * len(perm)), int(0.85 * len(perm))
        splits.append(("same fields (random captures)", perm[:k1], perm[k1:k2], perm[k2:]))
        # (b) the honest test: train on one field, test on the other (and the reverse)
        if len(fields) >= 2:
            for f_test in fields:
                tr_all = np.flatnonzero(meta.field.to_numpy() != f_test)
                te = np.flatnonzero(meta.field.to_numpy() == f_test)
                tr_all = rng.permutation(tr_all)
                cut = int(0.85 * len(tr_all))
                splits.append((f"new field: train {'+'.join(f for f in fields if f != f_test)}, test {f_test}", tr_all[:cut],
                               tr_all[cut:], te))
        # (c) a flight date never seen: every stage was flown twice (the paper's Tables V-VI); the later flight of each
        # stage is the test, so the model must recognise the stage on a day with other light, wind and water
        last = meta.groupby(["field", "stage"]).date.transform("max").to_numpy()
        two = meta.groupby(["field", "stage"]).date.transform("nunique").to_numpy() >= 2
        te = np.flatnonzero(two & (meta.date.to_numpy() == last))
        if len(te) and len(set(meta.stage.to_numpy()[te])) >= 2:
            tr_all = rng.permutation(np.setdiff1d(np.arange(len(meta)), te))
            cut = int(0.85 * len(tr_all))
            splits.append(("new date: the later flight of each stage", tr_all[:cut], tr_all[cut:], te))
        variants = [("T1 CNN · EfficientNet-B0 (RGB)", "traditional", lambda: TimmCls("efficientnet_b0.ra_in1k", n)),
                    ("P1 · DINOv3 encoder (RGB)", "proposed", lambda: StageNet(n, CFG["encoder"])),
                    ("P1 + multispectral layer", "proposed", lambda: StageNet(n, CFG["encoder"], use_ms=True))]
        rows, models, logs = [], {}, []
        for sname, tr, va, te in splits:
            for name, fam, make in variants:
                t0 = time.time()
                m = train(make(), IMPACT, tr, va, y, n, CFG["epochs"], CFG["batch"], CFG["lr"], CFG["img"], CFG["seed"],
                          name=f"{sname} · {name}")
                p = predict(m, IMPACT, te, y, CFG["img"])
                acc = float((p.argmax(1) == y[te]).mean())
                near = float((np.abs(p.argmax(1) - y[te]) <= 1).mean())
                rows.append({"test": sname, "model": name, "family": fam, "accuracy": acc, "within one stage": near,
                             "test captures": len(te), "train accuracy": float((predict(m, IMPACT, tr[:200], y, CFG["img"]).argmax(1) == y[tr[:200]]).mean()),
                             "seconds": round(time.time() - t0, 1)})
                logs += [{"test": sname, "model": name} | h for h in m.history]
                if sname.startswith("same fields") and name.startswith("P1 · DINOv3"):
                    models["stage_rgb"] = m.cpu()
                print(f"2 · {sname} · {name}: accuracy {acc:.3f}")
        R = pd.DataFrame(rows)
        R.to_csv(ADIR / "stage_accuracy.csv", index=False)
        pd.DataFrame(logs).to_csv(ADIR / "training_log.csv", index=False)
        fit = pd.DataFrame(FIT_LOG)
        if len(fit):
            fit.to_csv(ADIR / "fit_check.csv", index=False)
        tests = list(dict.fromkeys(R.test))
        fig, ax = plt.subplots(figsize=(2.6 * len(tests) + 1.5, 3.6))
        names = list(dict.fromkeys(R.model))
        cols = ["#2a78d6", "#eb6834", "#1baf7a"]
        xx = np.arange(len(tests))
        for j, nm in enumerate(names):
            v = [float(R[(R.test == t) & (R.model == nm)].accuracy.mean()) for t in tests]
            ax.bar(xx + (j - 1) * 0.26, v, width=0.24, color=cols[j % 3], label=nm)
            for x_, vv in zip(xx + (j - 1) * 0.26, v):
                ax.text(x_, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=7)
        ax.set_xticks(xx, [t.replace(": ", ":\n") for t in tests], fontsize=7)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(f"stage accuracy ({n} stages)", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.set_title("2 · growth stage from one drone photo: same fields vs a field never seen", fontsize=9, loc="left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(ADIR / "stage_accuracy.png", dpi=150)
        return {"table": R, "fig": fig, "models": models, "stages": stages, "fit": fit}

    try:
        STAGES = run_stages() if (IMPACT and META is not None and META.stage.nunique() >= 2) else None
    except Exception:
        traceback.print_exc()
        STAGES = None
    (mo.vstack([mo.md("## 2 · Growth stage from one drone photo\nThe same-field number is the easy one (neighbouring captures "
                      "look alike); the **new-field** rows are the honest measure of how the model would do over a farm it "
                      "has never seen. *Within one stage* counts a neighbouring stage as close."),
                STAGES["fig"], mo.ui.table(STAGES["table"].round(3), selection=None),
                mo.md(f"**Fit check** (overfitting = train accuracy above validation by more than {CFG['overfit_gap']}; "
                      f"underfitting = train accuracy below {CFG['underfit']}; a failing run was retrained once and the "
                      "better validation kept):"),
                mo.ui.table(STAGES["fit"].round(3), selection=None) if len(STAGES["fit"]) else mo.md("no runs logged")])
     if STAGES else mo.md("## 2 · skipped (needs at least two stages)"))
    return (STAGES,)


@app.cell
def _(ADIR, FLIGHTS, STAGE_ORDER, mo, np, plt):
    # ================================ 3 · vigour through the season ================================
    def season_plot():
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
        for a, col, lab in ((ax[0], "ndvi", "NDVI of vegetation (median per flight)"), (ax[1], "ndre", "NDRE of vegetation")):
            for k, (f, g) in enumerate(FLIGHTS.groupby("field")):
                g = g.sort_values("date")
                a.plot(range(len(g)), g[col], marker="o", lw=1.6, color=["#2a78d6", "#eb6834"][k % 2], label=f)
                for x_, (d, s) in enumerate(zip(g.date, g.stage)):
                    a.annotate(f"{s}\n{d[5:]}", (x_, g[col].iloc[x_]), textcoords="offset points", xytext=(0, 6),
                               fontsize=6, ha="center")
            a.set_xlabel("flight, in date order", fontsize=8)
            a.set_ylabel(lab, fontsize=8)
            a.legend(fontsize=7, frameon=False)
            for s_ in ("top", "right"):
                a.spines[s_].set_visible(False)
        fig.suptitle("3 · vigour through the season (each point = one flight)", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(ADIR / "season_vigour.png", dpi=150)
        return fig

    (mo.vstack([mo.md("## 3 · Vigour through the season\nNDVI should rise from nursery to booting/flowering and fall at "
                      "maturity. With transplanting dates (Field_Records.xlsx, or `transplant_dates` in the settings) the "
                      "table above also gives days after transplanting for each stage, to compare with the team's DAT table "
                      "(02 documents: booting-heading 65-80 DAT)."), season_plot()])
     if len(FLIGHTS) else mo.md(""))
    return


@app.cell
def _(ADIR, CFG, FLIGHTS, IMPACT, META, STAGE_ORDER, json, mo, np, pd, plt, traceback):
    # ================================ 3b · which sensor at which stage ================================
    # Each sensor needs something from the crop before it can see a problem:
    #  - thermal reads the temperature of whatever fills the pixel. While water shows between the hills it mostly reads the
    #    water (an almost perfect emitter, cooled by evaporation), so canopy heat (water stress, hopperburn, dead tillers)
    #    only shows once the canopy covers the water, unless the pixels are fine enough to mask the water out with RGB.
    #  - LiDAR (905 nm) gets few returns from standing water and cannot measure plants shorter than its noise, so height,
    #    stunting and lodging only show once the crop is tall; the ground level has to come from the bunds or a pre-flood survey.
    #  - multispectral red edge keeps varying after NDVI saturates over a closed canopy, and the N top-dressing decisions in
    #    the 02 documents fall at early tillering and panicle initiation.
    # IMPaCT has RGB + multispectral at every stage, so cover, open water and the spread of NDVI / NDRE are measured here;
    # the lowest documented plant height comes from the Kharif table in the 02 documents.
    TEAM_STAGE = {"nursery": "nursery", "vegetative": "seedling (0-20 DAT)", "tillering": "tillering (21-45 DAT)",
                  "booting": "max tillering-booting (45-65 DAT)", "heading": "booting-heading (65-80 DAT)",
                  "flowering": "flowering-grain filling (80-100 DAT)", "milking": "flowering-grain filling (80-100 DAT)",
                  "dough": "flowering-grain filling (80-100 DAT)", "mature": "maturity (100-120 DAT)",
                  "harvest": "maturity (100-120 DAT)"}
    TYPICAL_DAT = {"nursery": (-25, -1), "vegetative": (0, 20), "tillering": (21, 45), "booting": (46, 65), "heading": (66, 80),
                   "flowering": (81, 90), "milking": (91, 95), "dough": (96, 100), "mature": (101, 115), "harvest": (116, 125)}
    LOW_HEIGHT_CM = {0: 15.0, 30: 25.29, 60: 67.90, 90: 91.31, 120: 91.7}   # 0 DAT: seedling; 30-120: 02 Kharif table, lower bound
    # problems from the team's DAT table (02) that each sensor helps with, by stage
    WATCH = {   # the stage lists in 02/Paddy_Pest_Dat_Details (pestdetails_dat_6feb26), by the sensor that can see them
        "seedling (0-20 DAT)": {"rgb": "leaf blast, brown spot, hispa, thrips, tungro yellowing (14-21 DAT), gaps from "
                                       "cutworms and golden apple snail, weeds",
                                "multispectral": "N status before the early-tillering top dressing", "thermal": "-", "lidar": "-"},
        "tillering (21-45 DAT)": {"rgb": "dead hearts (stem borer), leaf folder, gall midge silver shoots, BLB, armyworm, weeds",
                                  "multispectral": "N status (leaf colour chart), tungro and grassy stunt yellowing",
                                  "thermal": "dead hearts and BLB wilting, once the canopy closes",
                                  "lidar": "stunting (gall midge, tungro, grassy stunt) against the height table, weedy rice"},
        "max tillering-booting (45-65 DAT)": {"rgb": "sheath blight where visible, BLB kresek, leaf folder (peak)",
                                              "multispectral": "N at panicle initiation, chlorophyll loss from BLB and sheath blight",
                                              "thermal": "planthopper build-up (hopperburn starts warm), BLB wilting, water stress",
                                              "lidar": "stunting, early lodging"},
        "booting-heading (65-80 DAT)": {"rgb": "neck blast, sheath rot, bacterial panicle blight, white ears (stem borer)",
                                        "multispectral": "red edge after NDVI saturates",
                                        "thermal": "white ears and BPH patches, water stress before flowering",
                                        "lidar": "lodging, uneven heading"},
        "flowering-grain filling (80-100 DAT)": {"rgb": "false smut balls (fly low), bacterial panicle blight, seed bug damage",
                                                 "multispectral": "how fast the canopy senesces",
                                                 "thermal": "BPH hopperburn, water stress at flowering", "lidar": "lodging"},
        "maturity (100-120 DAT)": {"rgb": "lodging, grain colour for harvest timing", "multispectral": "-", "thermal": "-",
                                   "lidar": "lodging before harvest"},
        "nursery": {"rgb": "nursery blast, thrips, white tip, seedling health", "multispectral": "-", "thermal": "-", "lidar": "-"},
    }

    def low_height_cm(dat):
        days = sorted(LOW_HEIGHT_CM)
        return float(np.interp(max(dat, 0), days, [LOW_HEIGHT_CM[d] for d in days])) if dat >= 0 else 10.0

    def canopy(ms):
        g, r, re_, nir = np.asarray(ms, np.float32)
        ndvi = (nir - r) / (nir + r + 1e-6)
        ndre = (nir - re_) / (nir + re_ + 1e-6)
        ndwi = (g - nir) / (g + nir + 1e-6)                       # McFeeters NDWI: open water > 0
        veg = ndvi > 0.3

        def spread(x):                                            # 10th-90th percentile range over the canopy
            return float(np.subtract(*np.percentile(x[veg], [90, 10]))) if veg.sum() > 50 else np.nan
        return float(veg.mean()), float((ndwi > 0).mean()), spread(ndvi), spread(ndre)

    def rules(stage, cover, water, ndvi_sp, ndre_sp, h_low):
        if stage == "nursery":
            return {"rgb": "on", "multispectral": "optional", "thermal": "off", "lidar": "off"}, "small nursery beds: RGB is enough"
        out, why = {"rgb": "on"}, []
        if stage in ("mature", "harvest"):
            out["thermal"] = "off"
            why.append("thermal off: a senescent canopy transpires little")
        elif water >= CFG["thermal_max_water"] or cover < CFG["thermal_off_cover"]:
            out["thermal"] = "off"
            why.append(f"thermal off: {water:.0%} open water, {cover:.0%} cover")
        elif cover < CFG["thermal_on_cover"]:
            out["thermal"] = "optional"
            why.append(f"thermal only if flown low enough to mask the water ({cover:.0%} cover)")
        else:
            out["thermal"] = "on"
            why.append(f"thermal on: canopy covers {cover:.0%}")
        out["lidar"] = "on" if h_low >= CFG["lidar_min_height_cm"] else "off"
        why.append(f"LiDAR {out['lidar']}: crop at least {h_low:.0f} cm")
        if cover < 0.05:
            out["multispectral"] = "optional"
        elif stage in ("vegetative", "tillering", "booting") or (ndre_sp > ndvi_sp):
            out["multispectral"] = "on"
        else:
            out["multispectral"] = "optional"
        return out, "; ".join(why)

    def sensor_plan():
        st = np.array([canopy(IMPACT["ms"][i]) for i in range(len(META))])
        m = META.assign(cover=st[:, 0], water=st[:, 1], ndvi_spread=st[:, 2], ndre_spread=st[:, 3])
        rows = []
        for s in [x for x in STAGE_ORDER if x in set(m.stage)]:
            g = m[m.stage == s]
            fd = FLIGHTS[FLIGHTS.stage == s].DAT.dropna() if "DAT" in FLIGHTS else pd.Series(dtype=float)
            lo, hi = (int(fd.min()), int(fd.max())) if len(fd) else TYPICAL_DAT.get(s, (np.nan, np.nan))
            cover, water = float(g.cover.median()), float(g.water.median())
            ndvi_sp, ndre_sp = float(g.ndvi_spread.median()), float(g.ndre_spread.median())
            h_low = low_height_cm((lo + hi) / 2)
            plan, why = rules(s, cover, water, ndvi_sp, ndre_sp, h_low)
            team = TEAM_STAGE.get(s, s)
            rows.append({"stage": s, "team stage (02)": team, "DAT": f"{lo} to {hi}" + ("" if len(fd) else " (typical)"),
                         "captures": len(g), "canopy cover": cover, "open water": water, "NDVI spread": ndvi_sp,
                         "NDRE spread": ndre_sp, "lowest height cm (02)": h_low, **plan, "why": why,
                         **{f"{k} watches": v for k, v in WATCH.get(team, {}).items()}, "_dat": [lo, hi]})
        P = pd.DataFrame(rows)
        P.drop(columns=["_dat"]).to_csv(ADIR / "sensor_plan_by_stage.csv", index=False)
        plan = {r["stage"]: {"team_stage": r["team stage (02)"], "dat": [int(x) for x in r["_dat"]],
                             **{k: r[k] for k in ("rgb", "multispectral", "thermal", "lidar")},
                             "watch": WATCH.get(r["team stage (02)"], {})} for r in rows}
        (ADIR / "sensor_plan.json").write_text(json.dumps({"sensor_plan": plan, "rules": {k: CFG[k] for k in (
            "thermal_off_cover", "thermal_on_cover", "thermal_max_water", "lidar_min_height_cm")}}, indent=2))
        # figure: the plan, and the two measurements that drive thermal and LiDAR
        sens = ["rgb", "multispectral", "thermal", "lidar"]
        lvl = {"off": 0, "optional": 1, "on": 2}
        grid = np.array([[lvl[r[k]] for r in rows] for k in sens])
        fig, ax = plt.subplots(2, 1, figsize=(10, 5.2), height_ratios=[1.1, 1], sharex=True)
        from matplotlib.colors import ListedColormap
        ax[0].imshow(grid, aspect="auto", cmap=ListedColormap(["#f0efec", "#86b6ef", "#2a78d6"]), vmin=0, vmax=2)
        for i, k in enumerate(sens):
            for j, r in enumerate(rows):
                ax[0].text(j, i, r[k], ha="center", va="center", fontsize=7.5, color="#ffffff" if r[k] == "on" else "#0b0b0b")
        ax[0].set_yticks(range(len(sens)), ["RGB", "multispectral", "thermal", "LiDAR"], fontsize=8)
        ax[0].set_title("3b · which sensor to switch on at each stage (from cover, open water and documented height)",
                        fontsize=9, loc="left")
        x = np.arange(len(rows))
        ax[1].plot(x, P["canopy cover"], marker="o", lw=2, color="#2a78d6", label="canopy cover (NDVI > 0.3)")
        ax[1].plot(x, P["open water"], marker="o", lw=2, color="#eb6834", label="open water (NDWI > 0)")
        ax[1].axhline(CFG["thermal_on_cover"], color="#c3c2b7", lw=1)
        ax[1].set_ylim(0, 1.02)
        ax[1].set_ylabel("share of the frame", fontsize=8)
        ax[1].set_xticks(x, [f"{r['stage']}\n{r['DAT'].replace(' (typical)', '*')}" for r in rows], fontsize=7)
        ax[1].legend(fontsize=7, frameon=False, loc="center right")
        for s_ in ("top", "right"):
            ax[1].spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(ADIR / "sensor_plan_by_stage.png", dpi=150)
        return {"table": P.drop(columns=["_dat"]), "plan": plan, "fig": fig}

    try:
        SENSOR_PLAN = sensor_plan() if (IMPACT and META is not None and len(META)) else None
    except Exception:
        traceback.print_exc()
        SENSOR_PLAN = None
    (mo.vstack([mo.md("## 3b · Which sensor at which stage\nThermal needs the canopy to cover the water; LiDAR needs plants "
                      "taller than its noise and a ground level from the bunds; the multispectral camera matters most for the "
                      "N decisions at tillering and panicle initiation and after NDVI saturates. `*` = typical DAT (no "
                      "transplanting date). The plan is written to `sensor_plan.json` and into the exported stage-model config; "
                      "`jetson/scout_pipeline_infer.py --sensor-plan` uses it to leave thermal or LiDAR out at stages where "
                      "they would mislead."), SENSOR_PLAN["fig"],
                mo.ui.table(SENSOR_PLAN["table"].round(3), selection=None, page_size=12)])
     if SENSOR_PLAN else mo.md("3b skipped (no data or see the log above)."))
    return (SENSOR_PLAN,)


@app.cell
def _(ADIR, CFG, META, OUT_DIR, STAGES, json, math, mo, np, pd, plt, traceback):
    # ================================ 4 · map: every sampled capture's footprint ================================
    def run_map():
        import cmath
        meta = META
        feats = []
        for r in meta.itertuples():
            if not (r.lat == r.lat and r.rel_alt == r.rel_alt):
                continue
            yaw = math.radians(r.gimbal_yaw if r.gimbal_yaw == r.gimbal_yaw else (r.flight_yaw if r.flight_yaw == r.flight_yaw else 0.0))
            half_w = r.rel_alt * math.tan(math.radians(CFG["rgb_hfov"] / 2)) * CFG["rgb_keep"]
            half_h = half_w * CFG["rgb_size"][1] / CFG["rgb_size"][0]
            corners = [complex(-half_w, half_h), complex(half_w, half_h), complex(half_w, -half_h), complex(-half_w, -half_h)]
            z = [c * cmath.exp(-1j * yaw) for c in corners]
            lat0 = math.radians(r.lat)
            ring = [[r.lon + q.real / (111320 * math.cos(lat0)), r.lat + q.imag / 110574] for q in z]
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
                          "properties": {"field": r.field, "date": r.date, "stage": r.stage, "capture": r.rgb_file,
                                         "height_m": r.rel_alt, "heading_deg": round(math.degrees(yaw), 1)}})
        (OUT_DIR / "geotags" / "capture_footprints.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        fig, ax = plt.subplots(1, max(1, meta.field.nunique()), figsize=(5.5 * max(1, meta.field.nunique()), 4.4), squeeze=False)
        stages = STAGES["stages"] if STAGES else sorted(meta.stage.unique())
        cmap = plt.get_cmap("viridis", len(stages))
        for a, f in zip(ax[0], sorted(meta.field.unique())):
            sub = [ft for ft in feats if ft["properties"]["field"] == f]
            if not sub:
                continue
            lon0 = np.mean([ft["geometry"]["coordinates"][0][0][0] for ft in sub])
            lat0 = np.mean([ft["geometry"]["coordinates"][0][0][1] for ft in sub])
            for ft in sub:
                xy = np.array(ft["geometry"]["coordinates"][0])
                a.fill((xy[:, 0] - lon0) * 111320 * math.cos(math.radians(lat0)), (xy[:, 1] - lat0) * 110574,
                       color=cmap(stages.index(ft["properties"]["stage"]) if ft["properties"]["stage"] in stages else 0),
                       alpha=0.35, lw=0.4, ec="#52514e")
            a.set_aspect("equal")
            a.set_title(f"{f}: sampled capture footprints, coloured by stage", fontsize=8, loc="left")
            a.set_xlabel("m east", fontsize=7)
            a.set_ylabel("m north", fontsize=7)
        fig.tight_layout()
        fig.savefig(ADIR / "footprints.png", dpi=140)
        return {"fig": fig, "n": len(feats)}

    try:
        MAP = run_map() if META is not None else None
    except Exception:
        traceback.print_exc()
        MAP = None
    (mo.vstack([mo.md(f"## 4 · Map\n{MAP['n']} capture footprints (gimbal heading, height above take-off) in "
                      "`geotags/capture_footprints.geojson`."), MAP["fig"]]) if MAP else mo.md(""))
    return (MAP,)


@app.cell
def _(ADIR, CFG, CHECKS, FLIGHTS, MAP, SENSOR_PLAN, STAGES, mo):
    # ================================ findings ================================
    def findings():
        out = []
        if len(CHECKS):
            out.append(f"**Data:** {len(FLIGHTS)} flights; {int((CHECKS.result == 'PASS').sum())} checks pass, "
                       f"{int((CHECKS.result == 'WARN').sum())} warnings, {int((CHECKS.result == 'FAIL').sum())} failures.")
        if STAGES:
            for t, g in STAGES["table"].groupby("test", sort=False):
                out.append(f"**Stage, {t}** (accuracy): " + "; ".join(f"{r.model} {r.accuracy:.3f}" for r in g.itertuples()) + ".")
        if SENSOR_PLAN:
            T = SENSOR_PLAN["table"]
            on = {k: ", ".join(T.stage[T[k] == "on"]) or "never" for k in ("thermal", "lidar", "multispectral")}
            out.append(f"**Sensor plan:** thermal on at {on['thermal']}; LiDAR on at {on['lidar']}; multispectral on at "
                       f"{on['multispectral']}. Canopy cover rises from {T['canopy cover'].iloc[0]:.0%} to "
                       f"{T['canopy cover'].max():.0%}; open water falls from {T['open water'].iloc[0]:.0%} to "
                       f"{T['open water'].min():.0%}.")
        if MAP:
            out.append(f"**Map:** {MAP['n']} capture footprints geotagged.")
        return out
    FINDINGS = findings()
    (ADIR / "findings.md").write_text("\n".join(f"- {f}" for f in FINDINGS), encoding="utf-8")
    mo.md("## Findings (generated from this run's numbers)\n" + "\n".join(f"- {f}" for f in FINDINGS))
    return (FINDINGS,)


@app.cell
def _(CFG, OUT_DIR, SENSOR_PLAN, STAGES, json, mo, np, torch, traceback):
    # ================================ 5 · export the RGB stage model (sets the crop stage on the drone) ================================
    def export():
        import copy
        m = copy.deepcopy(STAGES["models"]["stage_rgb"]).float().cpu().eval()

        class _W(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, rgb):
                return torch.softmax(self.m(rgb), 1)
        w = _W(m).eval()
        W, H = CFG["img"]
        x = torch.randn(1, 3, H, W)
        path = OUT_DIR / "scout_stage_rgb.onnx"
        try:
            torch.onnx.export(w, (x,), str(path), input_names=["rgb"], output_names=["stage_probs"], opset_version=18, dynamo=True)
        except Exception as e:
            print("dynamo export failed, legacy exporter:", repr(e)[:120])
            torch.onnx.export(w, (x,), str(path), input_names=["rgb"], output_names=["stage_probs"], opset_version=17, dynamo=False)
        import onnxruntime as ort
        out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"rgb": x.numpy()})[0]
        with torch.no_grad():
            ref = w(x).numpy()
        cfg = {"input": f"rgb [1,3,{H},{W}]: the central {int(100 * CFG['rgb_keep'])}% of a nadir RGB frame, RGB/255 then "
                        "ImageNet mean/std", "output": "stage_probs", "stages": STAGES["stages"],
               "trained_on": "IMPaCT-UAV-MsRGB, Vijayawada region, Kharif 2025", "encoder": CFG["encoder"],
               "max_abs_error_vs_pytorch": float(np.abs(out - ref).max())}
        if SENSOR_PLAN:                                   # which layers the slab model should use at each stage (3b)
            cfg["sensor_plan"] = SENSOR_PLAN["plan"]
        (OUT_DIR / "scout_stage_rgb_config.json").write_text(json.dumps(cfg, indent=2))
        return cfg

    try:
        ONNX_INFO = export() if (STAGES and "stage_rgb" in STAGES["models"]) else None
    except Exception:
        traceback.print_exc()
        ONNX_INFO = None
    mo.md(f"**Exported** `scout_stage_rgb.onnx` (max difference from PyTorch {ONNX_INFO['max_abs_error_vs_pytorch']:.1e})."
          if ONNX_INFO else "Export skipped.")
    return (ONNX_INFO,)


@app.cell
def _(ADIR, CFG, DEVICE, FINDINGS, MAP, ONNX_INFO, OUT_DIR, Path, STAGES, T_START, json, mo, time, timm, torch, zipfile):
    # ================================ results zip + download ================================
    import platform
    info = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes_total": round((time.time() - T_START) / 60, 1),
            "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
            "python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__, "marimo": mo.__version__,
            "config": CFG | {"pack_url": "(set)" if CFG.get("pack_url") else ""},   # keep the Drive link out of shared results
            "parts_completed": {"stages": STAGES is not None, "map": MAP is not None, "export": ONNX_INFO is not None},
            "findings": FINDINGS}
    (ADIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    RESULTS_ZIP = OUT_DIR.parent / f"scout_results_impact_{time.strftime('%Y%m%d-%H%M')}.zip"
    with zipfile.ZipFile(RESULTS_ZIP, "w", zipfile.ZIP_DEFLATED) as _z:
        for _p in sorted(OUT_DIR.rglob("*")):
            if _p.is_file() and _p.suffix not in {".onnx", ".data", ".pt", ".npy"}:
                _z.write(_p, Path("scout_impact_outputs") / _p.relative_to(OUT_DIR))

    def models_zip():
        zp = OUT_DIR.parent / "scout_impact_models.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and (p.suffix in {".onnx", ".data"} or p.name.endswith("_config.json")):
                    z.write(p, Path("scout_impact_models") / p.relative_to(OUT_DIR))
        return zp.read_bytes()
    mo.vstack([mo.md(f"## Download results\n`{RESULTS_ZIP.name}` ({RESULTS_ZIP.stat().st_size / 1e6:.1f} MB). Press once, then "
                     "run `python tools/fetch_results.py` on your PC."),
               mo.hstack([mo.download(data=RESULTS_ZIP.read_bytes(), filename=RESULTS_ZIP.name, mimetype="application/zip",
                                      label="Download results (zip)"),
                          mo.download(data=models_zip, filename="scout_impact_models.zip", mimetype="application/zip",
                                      label="Download model + ONNX (zip)")], justify="start")])
    return (RESULTS_ZIP,)


if __name__ == "__main__":
    app.run()
