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
#     "pyarrow>=15",
#     "huggingface_hub>=0.30",
#     "requests>=2.31",
#     "pyproj>=3.6",
#     "rasterio>=1.3",
#     "shapely>=2.0",
#     "folium>=0.16",
#     "simplekml>=1.3",
#     "onnx>=1.16",
#     "onnxscript>=0.3",
#     "onnxruntime>=1.18",
#     "py7zr>=0.21",
# ]
# ///
"""SCOUT-Real: real public paddy datasets packed as RGB + thermal + LiDAR slabs, traditional vs proposed models with
ablations, and geotagged output on real drone tiles. No buttons: every cell runs in order.

molab:     open the notebook, choose "Run all" once (marimo never starts cells by itself when a notebook opens).
terminal:  python 04_scout_real_slabs.py        (runs everything, no clicks; SCOUT_MODE=smoke for a quick CPU check)
"""

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")    # public downloads need no token; hide the "no token" notice
    import copy
    import io
    import json
    import logging
    import math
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
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    T_START = time.time()
    return (F, Image, Path, T_START, ThreadPoolExecutor, copy, io, json, math, mo, ndi, nn, np, os, pd, plt, time,
            timm, torch, traceback, zipfile)


@app.cell
def _(mo):
    mo.md(r"""
    # SCOUT-Real — real paddy data as RGB · thermal · LiDAR slabs

    Everything below runs in order with no buttons (on molab: **Run all** once; or `python 04_scout_real_slabs.py`).

    **The slab.** Every sample, from every source, is one ground patch with three layers, the way the SCOUT drone will
    deliver them: **RGB** (3 channels), **thermal** (2 channels at ¼ resolution: difference from the patch median, and
    absolute level) and **LiDAR** (canopy height in m and point density, ¼ resolution), plus a **present** flag per layer.
    A source that lacks a sensor keeps that layer empty with *present = False*, and the model switches that branch off.
    The same slab goes through data checks, the viewer, every model, the geotagging and the ONNX export.

    | Source | Layers filled | Labels | Download |
    |---|---|---|---|
    | Rice blast drone plots (Plant Phenomics 2026, figshare 30585938) | RGB + thermal | blast grade DL1–DL3, 530 plots | 5 MB |
    | Weedy-rice drone tiles (Nguyen et al. 2025, Mekong Delta, 12–20 m) | RGB | weedy-rice pixel masks, GPS, 734 tiles | 3.9 GB |
    | Paddy Doctor (Petchiammal et al. 2023, Tamil Nadu) | RGB | 10 classes, 10,407 field photos | 0.8 GB |
    | VineLiDAR (DJI L1 drone LiDAR, vineyard) | RGB + LiDAR | none (structure only) | 0.2 GB |
    | Rice Pest Dataset (Quach et al. 2024, FPT University Can Tho; photos gathered from ImageNet, COCO, IP102 and the web; Zenodo 8418217) | RGB | 10 pests incl. brown planthopper, 3,156 photos | 70 MB |
    | PaddyNet leaf colour chart (Siddique et al. 2023) | RGB | nitrogen status, LCC 2-5, 560 original photos | 76 MB |
    | RICE FALSE SMUT (Sethy et al. 2020, Mendeley gpsft4c2zy) | RGB | false smut, 44 photos | 51 MB |

    **No public dataset has paddy RGB + thermal + LiDAR on the same patch**, so no slab here has all three layers filled;
    each layer is filled from real data where a source has that sensor. Crop age is not public without a login, so the
    stage-aware part of SCOUT is not tested here.

    | Part | Question |
    |---|---|
    | **A** · drone RGB + thermal | Does the proposed fusion beat traditional models on real multi-sensor paddy data? Missing-thermal test, 5 seeds |
    | **B** · Paddy Doctor | Traditional CNN vs proposed on 8 diseases; add 2 unseen diseases from 1/5/10 photos |
    | **C** · weedy-rice tiles | The pipeline on real drone tiles: segmentation → patch outlines → GPS map, with each frame's heading and ground scale measured from overlapping frames |
    | **E** · ICAR-IIRR priorities | Brown planthopper among 10 pests; nitrogen deficiency vs blast, brown spot, BLB (biotic vs abiotic); false smut from a few photos |
    | **P** · edge compression | The team's PMP-DACIS pruning (arXiv 2601.02353) on the part C model that flies on the Jetson: how much smaller and faster, for how much IoU? Against L1-magnitude and random pruning at the same size |
    | **G** · is the accuracy real? | The fit check of every training run (overfitting / underfitting, with one automatic retrain); learning curves and train-vs-test gap; the Paddy Doctor models tested on a different dataset (Odisha, 4 shared diseases); accuracy on test photos with and without a near-copy in training |
    | **S** · what can RGB stand in for? | Thermal and canopy height (real LiDAR) predicted from RGB on held-out slabs: what is left is what only the real sensor measures |

    Every training run is checked for over- and underfitting (train score on clean training images against validation).
    A run that fails is retrained once, from the same start: overfitting with MixUp/CutMix, a moving average of the
    weights and stronger weight decay (the COCO / ImageNet training recipes); underfitting with 1.5x the epochs. The
    better validation score is kept. Removed after the 6 Oct run because they repeated another method: YOLO26-cls (tied
    EfficientNet), part D (the same question as part S), the frozen-encoder ablation, the far few-shot queries.

    **Follows the project documents** (`02_Project_Documentation`): ICAR-IIRR's five priority problems (brown spot, blast,
    BLB, false smut, BPH) and its biotic-vs-abiotic challenge (part E); the pest vulnerability windows by days after
    transplanting and the expected plant height by stage (a stage prior and a stunting reference, both in the exported
    config); nitrogen status by leaf colour chart, as in the nutrient-management notes. The Kaggle nitrogen datasets listed
    there need a login, so the leaf-colour-chart photos stand in for them.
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
    DATA_DIR = Path(os.environ.get("SCOUT_DATA", "scout_real_data")).resolve()
    OUT_DIR = Path(os.environ.get("SCOUT_OUT", "scout_real_outputs")).resolve()
    ADIR = OUT_DIR / "analysis"
    for _d in (DATA_DIR, ADIR, OUT_DIR / "geotags"):
        _d.mkdir(parents=True, exist_ok=True)
    CFG = dict(
        seed=11,
        parts="ABFCEPGS",                    # A, B (+F few-shot), C, E, P, G, S; e.g. SCOUT_CFG='{"parts": "AC"}'
        a_only=[], b_only=[],                # optional model-name prefixes to run a subset in A / B
        encoder=os.environ.get("SCOUT_ENCODER", "tiny" if SMOKE else "convnext_tiny.dinov3_lvd1689m"),
        encoder_classic_seg="resnet34.a1_in1k",
        # A: rice blast RGB + thermal plots
        a_px=128, a_seeds=1 if SMOKE else 5, a_epochs=1 if SMOKE else 40, a_batch=32, a_lr=3e-4,
        # B: Paddy Doctor
        b_h=256, b_w=192, b_max=500 if SMOKE else 0, b_epochs=1 if SMOKE else 15, b_batch=16 if SMOKE else 96,
        b_lr=3e-4, b_novel=["bacterial_panicle_blight", "downy_mildew"],
        shots=[1, 5] if SMOKE else [1, 5, 10], episodes=40 if SMOKE else 600,
        # C: weedy-rice drone tiles
        c_scale=0.75, c_max=36 if SMOKE else 0, c_crop=256 if SMOKE else 384, c_epochs=1 if SMOKE else 30,
        c_batch=4 if SMOKE else 16, c_lr=3e-4, c_hfov=61.2, c_min_m2=0.5,   # c_hfov: fallback only; scale is measured
        c_pose_max_m=12.0, c_pose_neighbours=6,                           # frames compared to find heading and scale
        # VineLiDAR drone point clouds (real RGB + LiDAR; part S learns RGB -> canopy height on them)
        d_files=1 if SMOKE else 2, d_cell=0.08, d_tile=256, d_max_per_file=12 if SMOKE else 0,
        # E: ICAR-IIRR priorities (pests incl. BPH; blast, brown spot, BLB; N deficiency by leaf colour; false smut few-shot)
        e_px=256, e_max=40 if SMOKE else 800, e_epochs=1 if SMOKE else 15, e_batch=16 if SMOKE else 96, e_lr=3e-4,
        e_tasks=["E1", "E2"],
        # P: edge compression with the team's PMP-DACIS (arXiv 2601.02353) on the part C model that goes to the Jetson
        p_target1=0.4, p_target=0.7,         # share of the encoder's MLP weights removed after stage 1 / at the end
        p_lambda=[0.3, 0.2, 0.5], p_alpha=0.5, p_gamma=1.0,  # DACIS weights (G, V, D); deeper-layer factor; meta weight
        p_calib_batches=2 if SMOKE else 16, p_calib_bs=2 if SMOKE else 8,
        p_meta_iters=2 if SMOKE else 150, p_meta_tasks=2 if SMOKE else 4, p_kshot=2 if SMOKE else 4,
        p_inner_lr=0.01, p_outer_lr=1e-3,    # the paper's FO-MAML learning rates (alpha, beta)
        p_ft1=1 if SMOKE else 10, p_ft2=1 if SMOKE else 10, p_ft_lr=1e-4,
        # G: generalisation checks (cross-dataset test on Odisha leaves, near-copy audit, far few-shot queries)
        g_odisha_max=80 if SMOKE else 0, g_near_cos=0.95,
        s_epochs=2 if SMOKE else 25,          # S: epochs for the RGB -> thermal and RGB -> height translators
        stage_prior_floor=0.25,              # weight of a class outside its documented vulnerability window
        # fit guard: after every training run the learning curves are checked; overfitting = train score above validation
        # by more than overfit_gap; underfitting = train score below underfit_cls / underfit_seg. A failing run is
        # retrained once (overfitting: MixUp/CutMix + weight EMA + double weight decay; underfitting: 1.5x the epochs)
        # and the better validation score is kept. patience: epochs without a validation gain before stopping (0 = a third)
        fit_guard=True, overfit_gap=0.10, underfit_cls=0.80, underfit_seg=0.55, patience=0,
        workers=0 if (SMOKE or os.name == "nt") else 8,
    )
    CFG.update(json.loads(os.environ.get("SCOUT_CFG", "{}")))
    _gpu = torch.cuda.get_device_name(0) if GPU else "none (CPU)"
    mo.vstack([mo.md(f"### Settings\nMode **{MODE}** on **{_gpu}**; visual encoder `{CFG['encoder']}`; data in `{DATA_DIR}`, "
                     f"results in `{OUT_DIR}`. Smoke mode (CPU) uses small subsets and 1 epoch only to test the code."),
               mo.ui.table(pd.DataFrame({"setting": list(CFG), "value": [str(v) for v in CFG.values()]}), selection=None,
                           page_size=8)])
    return ADIR, AMP, CFG, DATA_DIR, DEVICE, GPU, MODE, OUT_DIR, SMOKE


@app.cell
def _(DATA_DIR, Image, json, np, pd):
    # ================================ the slab: storage, access and duplicate hashing ================================
    LAYERS = {"rgb": 3, "thermal": 2, "lidar": 2}         # channels per layer; thermal and LiDAR at 1/4 resolution

    def slab_store(name, n, h, w, seg=False):
        """Memory-mapped arrays for one source: rgb uint8 [N,3,H,W]; thermal, lidar float16 [N,2,H/4,W/4];
        present bool [N,3]; y int64 [N]; mask uint8 [N,H,W] for segmentation sources."""
        root = DATA_DIR / "slabs" / name
        root.mkdir(parents=True, exist_ok=True)
        (root / "info.json").unlink(missing_ok=True)

        def mm(f, dt, shape):
            return np.lib.format.open_memmap(root / f"{f}.npy", mode="w+", dtype=dt, shape=shape)
        arr = {"rgb": mm("rgb", np.uint8, (n, 3, h, w)), "thermal": mm("thermal", np.float16, (n, 2, h // 4, w // 4)),
               "lidar": mm("lidar", np.float16, (n, 2, h // 4, w // 4)), "present": mm("present", np.bool_, (n, 3)),
               "y": mm("y", np.int64, (n,))}
        if seg:
            arr["mask"] = mm("mask", np.uint8, (n, h, w))
        return root, arr

    def slab_finish(root, arr, meta, info):
        for a in arr.values():
            a.flush()
        meta.to_csv(root / "meta.csv", index=False)
        (root / "info.json").write_text(json.dumps(info, indent=2, default=str))   # written last = cache is complete

    def slab_open(name, sig):
        root = DATA_DIR / "slabs" / name
        f = root / "info.json"
        if not f.exists() or json.loads(f.read_text()).get("sig") != sig:
            return None
        ds = {p.stem: np.load(p, mmap_mode="r") for p in root.glob("*.npy")}
        ds["meta"] = pd.read_csv(root / "meta.csv")
        ds["info"] = json.loads(f.read_text())
        return ds

    def get_slab(ds, i):
        """One slab: all three layers are always there; a layer the source lacks is zeros with present = False."""
        return {"rgb": np.asarray(ds["rgb"][i]), "thermal": np.asarray(ds["thermal"][i], np.float32),
                "lidar": np.asarray(ds["lidar"][i], np.float32), "present": np.asarray(ds["present"][i]),
                "y": int(ds["y"][i]), "mask": np.asarray(ds["mask"][i]) if "mask" in ds else None,
                "meta": ds["meta"].iloc[i].to_dict()}

    def phash64(gray32):
        """64-bit perceptual hash of a 32x32 grey thumbnail (low-frequency DCT signs)."""
        from scipy.fft import dctn
        d = dctn(np.asarray(gray32, np.float32), norm="ortho")[:8, :8].ravel()
        return int.from_bytes(np.packbits(d > np.median(d[1:])).tobytes(), "big")

    def hamming_pairs(hashes, thr=4):
        """All pairs (i < j) whose 64-bit hashes differ in at most `thr` bits (near-duplicate images)."""
        h = np.array([int(x) for x in hashes], dtype=np.uint64).view(np.uint8).reshape(-1, 8)
        pop = np.array([bin(i).count("1") for i in range(256)], np.uint8)
        out = []
        for i0 in range(0, len(h), 256):
            d = pop[h[i0:i0 + 256, None, :] ^ h[None, :, :]].sum(-1, dtype=np.int32)
            ii, jj = np.nonzero(d <= thr)
            ii = ii + i0
            keep = jj > ii
            out += list(zip(ii[keep].tolist(), jj[keep].tolist()))
        return out

    def group_split(labels, hashes, seed, thr=4):
        """Near-duplicate photos stay together; stratified 70 / 15 / 15 split of the duplicate groups.
        Returns (split per photo, group id per photo, number of near-duplicate pairs)."""
        pairs = hamming_pairs(hashes, thr)
        parent = list(range(len(labels)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a, b in pairs:
            parent[find(a)] = find(b)
        group = np.array([find(a) for a in range(len(labels))])
        glabel = {}
        for k, g in enumerate(group):
            glabel.setdefault(g, labels[k])
        gsize = np.bincount(group, minlength=len(labels))
        rng = np.random.default_rng(seed)
        gsplit = {}
        for c in sorted(set(glabel.values())):
            gids = [g for g, lab in glabel.items() if lab == c]
            gids = [gids[k] for k in rng.permutation(len(gids))]
            total, acc = sum(int(gsize[g]) for g in gids), 0
            for g in gids:
                gsplit[g] = "train" if acc < 0.70 * total else ("val" if acc < 0.85 * total else "test")
                acc += int(gsize[g])
        return [gsplit[g] for g in group], group, len(pairs)

    def letterbox(im, size):
        """Whole photo kept: pad to a square with the photo's mean colour, then resize."""
        im = im.convert("RGB")
        w, h = im.size
        s = max(w, h)
        bg = Image.new("RGB", (s, s), tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0)))
        bg.paste(im, ((s - w) // 2, (s - h) // 2))
        return bg.resize((size, size), Image.BILINEAR)

    def fetch_file(url, path, tries=4):
        """Download once (public link, no login). Retried: on 6 Oct the Zenodo pest download failed once and part E1
        was lost; Zenodo answers busy moments with 429 and a Retry-After header."""
        import time
        import requests
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        for attempt in range(tries):
            if path.exists():
                break
            try:
                with requests.get(url, stream=True, timeout=600) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                tmp.replace(path)
            except (requests.RequestException, OSError) as e:
                if attempt == tries - 1:
                    raise
                wait = 30 * (attempt + 1)
                print(f"download of {path.name} failed ({type(e).__name__}); retry {attempt + 1} of {tries - 1} in {wait} s")
                time.sleep(wait)
        return path
    return (LAYERS, fetch_file, get_slab, group_split, hamming_pairs, letterbox, phash64, slab_finish, slab_open,
            slab_store)


@app.cell
def _(CFG, DATA_DIR, Image, io, mo, np, pd, phash64, slab_finish, slab_open, slab_store, traceback, zipfile):
    # ================================ source 1: rice blast drone plots, RGB + thermal ================================
    def build_blast():
        sig = {"v": 2, "px": CFG["a_px"]}
        ds = slab_open("blast_rgbt", sig)
        if ds is not None:
            return ds
        import requests
        zp = DATA_DIR / "raw" / "blast_rgbt_data.zip"
        zp.parent.mkdir(parents=True, exist_ok=True)
        if not zp.exists():
            files = requests.get("https://api.figshare.com/v2/articles/30585938/files", timeout=60).json()
            url = next(f["download_url"] for f in files if f["name"] == "data.zip")
            zp.write_bytes(requests.get(url, timeout=600).content)
        z = zipfile.ZipFile(zp)
        recs = [(ln.split()[0], int(ln.split()[1]), split) for split in ("train", "val", "test")
                for ln in z.read(f"data/{split}.txt").decode().splitlines() if ln.strip()]
        levels = sorted({r[1] for r in recs})

        def img(name):
            return np.array(Image.open(io.BytesIO(z.read(name))).convert("RGB"))
        rgbs = [img(f"data/visual3/v-{p}.png") for p, _, _ in recs]
        ths = [img(f"data/red3/r-{p}.png").astype(np.float32) for p, _, _ in recs]
        # pseudo-colour thermal -> one number per pixel: first principal component of the palette colours
        # (sign chosen so that "redder" = warmer, as in the H20T palettes); radiometric values are not in the release.
        # Fitted on the training plots only, so nothing about the test plots enters the preprocessing.
        pix = np.concatenate([t.reshape(-1, 3) for t, r in zip(ths, recs) if r[2] == "train"])
        mu = pix.mean(0)
        _u, sv, vt = np.linalg.svd(pix - mu, full_matrices=False)
        pc = vt[0] if np.corrcoef((pix - mu) @ vt[0], pix[:, 0])[0, 1] >= 0 else -vt[0]
        proj = (pix - mu) @ pc
        gm, gs = float(proj.mean()), float(proj.std() + 1e-6)
        S = CFG["a_px"]
        root, arr = slab_store("blast_rgbt", len(recs), S, S)
        hashes = []
        for i, (rgb, th) in enumerate(zip(rgbs, ths)):
            im = Image.fromarray(rgb)
            arr["rgb"][i] = np.array(im.resize((S, S), Image.BICUBIC)).transpose(2, 0, 1)
            t = ((th - mu) @ pc - gm) / gs
            t = np.array(Image.fromarray(t.astype(np.float32)).resize((S // 4, S // 4), Image.BILINEAR))
            arr["thermal"][i] = np.stack([t - np.median(t), t]).astype(np.float16)
            arr["present"][i] = (True, True, False)
            arr["y"][i] = levels.index(recs[i][1])
            hashes.append(phash64(np.array(im.convert("L").resize((32, 32), Image.BILINEAR))))
        meta = pd.DataFrame({"id": [r[0] for r in recs], "split": [r[2] for r in recs],
                             "label": [f"DL{levels.index(r[1]) + 1}" for r in recs], "rgb_px": [min(r.shape[:2]) for r in rgbs],
                             "thermal_px": [min(t.shape[:2]) for t in ths], "phash": [str(h) for h in hashes]})
        info = {"sig": sig, "title": "Rice blast drone plots (RGB + thermal)", "task": "cls",
                "classes": [f"DL{k + 1}" for k in range(len(levels))], "layers": {"rgb": True, "thermal": True, "lidar": False},
                "source": "Plant Phenomics 2026, 'parallel ResNet-transformer ... UAV-based visible-infrared imagery'",
                "url": "https://doi.org/10.6084/m9.figshare.30585938", "license": "CC BY 4.0",
                "view": "drone (DJI M300 RTK + Zenmuse H20T), one crop per field plot",
                "thermal_note": f"pseudo-colour mapped to a thermal index by PCA (PC1 = {sv[0] ** 2 / (sv ** 2).sum():.1%} of colour "
                                "variance), fitted on the training plots and z-scored; an index, not degrees C"}
        slab_finish(root, arr, meta, info)
        return slab_open("blast_rgbt", sig)

    try:
        SRC_BLAST = build_blast() if "A" in CFG["parts"] else None
    except Exception:
        traceback.print_exc()
        SRC_BLAST = None
    mo.md(f"**Source 1 · rice blast drone plots:** {len(SRC_BLAST['y']) if SRC_BLAST else 'not built (not requested, or download failed)'}"
          " slabs (RGB + thermal layers filled).")
    return (SRC_BLAST,)


@app.cell
def _(CFG, DATA_DIR, Image, SMOKE, ThreadPoolExecutor, io, mo, np, pd, phash64, slab_finish, slab_open, slab_store,
      traceback):
    # ================================ source 2: weedy-rice drone tiles with GPS ================================
    def build_weedy():
        sig = {"v": 1, "scale": CFG["c_scale"], "max": CFG["c_max"], "smoke": SMOKE}
        ds = slab_open("weedy_uav", sig)
        if ds is not None:
            return ds
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem, hf_hub_download
        repo = "Project-AgML/weedy_rice_segmentation"
        shards = [f"data/train-{k:05d}-of-00008.parquet" for k in range(8)]
        cols = ["rgb", "mask", "split", "acquisition_date", "time", "latitude", "longitude", "altitude"]
        if SMOKE:                                            # read only the row groups needed, over HTTP
            fs, files, rows_seen = HfFileSystem(), [], 0
            for s in shards:
                files.append(fs.open(f"datasets/{repo}/{s}", "rb", block_size=2 ** 22))
                rows_seen += pq.ParquetFile(files[-1]).metadata.num_rows
                if rows_seen >= (CFG["c_max"] or 10 ** 9):
                    break
        else:
            files = [hf_hub_download(repo, s, repo_type="dataset", cache_dir=DATA_DIR / "hf") for s in shards]
        pfs = [pq.ParquetFile(f) for f in files]
        n = sum(p.metadata.num_rows for p in pfs)
        n = min(n, CFG["c_max"]) if CFG["c_max"] else n
        W, H = int(1280 * CFG["c_scale"]), int(960 * CFG["c_scale"])
        root, arr = slab_store("weedy_uav", n, H, W, seg=True)

        def decode(r):
            rgb = Image.open(io.BytesIO(r["rgb"]["bytes"])).convert("RGB")
            m = Image.open(io.BytesIO(r["mask"]["bytes"])).convert("L")
            assert rgb.size == m.size, (rgb.size, m.size)
            thumb = np.array(rgb.convert("L").resize((32, 32), Image.BILINEAR))
            return (np.array(rgb.resize((W, H), Image.BILINEAR)).transpose(2, 0, 1),
                    (np.array(m.resize((W, H), Image.NEAREST)) > 127).astype(np.uint8), phash64(thumb))
        rows, i = [], 0
        Image.init()                      # load every format plugin once, before threads race to import them
        with ThreadPoolExecutor(8) as pool:
            for pf in pfs:
                for g in range(pf.num_row_groups):
                    if i >= n:
                        break
                    recs = pf.read_row_group(g, columns=cols).to_pylist()[: n - i]
                    for r, (rgb, m, h) in zip(recs, pool.map(decode, recs)):
                        arr["rgb"][i], arr["mask"][i] = rgb, m
                        arr["present"][i] = (True, False, False)
                        arr["y"][i] = -1
                        rows.append({"file": r["rgb"].get("path") or f"tile_{i}", "split": r["split"],
                                     "date": r["acquisition_date"], "time": r["time"], "lat": float(r["latitude"]),
                                     "lon": float(r["longitude"]), "alt_m": float(str(r["altitude"]).rstrip("m")),
                                     "weedy_frac": float(m.mean()), "phash": str(h)})
                        i += 1
        info = {"sig": sig, "title": "Weedy-rice drone tiles (RGB, GPS)", "task": "seg", "classes": ["other", "weedy_rice"],
                "layers": {"rgb": True, "thermal": False, "lidar": False},
                "source": "Nguyen et al. 2025, 'A dataset of aligned RGB and multispectral UAV imagery for semantic "
                          "segmentation of weedy rice' (Mekong Delta, DJI Mavic 3 Multispectral, 3 seasons)",
                "url": "https://huggingface.co/datasets/Project-AgML/weedy_rice_segmentation", "license": "CC BY 4.0",
                "view": f"drone, 12-20 m; tiles 1280x960 stored at {W}x{H}; mask 255 = weedy rice",
                "note": "multispectral bands exist in the source but are not part of the SCOUT slab (RGB/thermal/LiDAR)"}
        slab_finish(root, arr, pd.DataFrame(rows), info)
        return slab_open("weedy_uav", sig)

    try:
        SRC_WEEDY = build_weedy() if "C" in CFG["parts"] else None
    except Exception:
        traceback.print_exc()
        SRC_WEEDY = None
    mo.md(f"**Source 2 · weedy-rice drone tiles:** {len(SRC_WEEDY['y']) if SRC_WEEDY else 'not built (not requested, or download failed)'}"
          " slabs (RGB layer filled, pixel masks, GPS).")
    return (SRC_WEEDY,)


@app.cell
def _(CFG, DATA_DIR, Image, ThreadPoolExecutor, hamming_pairs, io, mo, np, pd, phash64, slab_finish, slab_open,
      slab_store, traceback):
    # ================================ source 3: Paddy Doctor field photos ================================
    PD_CLASSES = ["bacterial_leaf_blight", "bacterial_leaf_streak", "bacterial_panicle_blight", "blast", "brown_spot",
                  "dead_heart", "downy_mildew", "hispa", "normal", "tungro"]

    def build_paddy():
        sig = {"v": 1, "h": CFG["b_h"], "w": CFG["b_w"], "max": CFG["b_max"], "seed": CFG["seed"]}
        ds = slab_open("paddy_doctor", sig)
        if ds is not None:
            return ds
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        repo = "Project-AgML/paddy_disease_classification"
        files = [hf_hub_download(repo, f"data/train-{k:05d}-of-00002.parquet", repo_type="dataset",
                                 cache_dir=DATA_DIR / "hf") for k in range(2)]
        pfs = [pq.ParquetFile(f) for f in files]
        labels = np.concatenate([p.read(columns=["label"]).column("label").to_numpy() for p in pfs])
        rng = np.random.default_rng(CFG["seed"])
        keep = np.arange(len(labels))
        if CFG["b_max"]:
            per = max(4, CFG["b_max"] // len(PD_CLASSES))
            keep = np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:per] for c in range(len(PD_CLASSES))]))
        keep_set = set(keep.tolist())
        H, W = CFG["b_h"], CFG["b_w"]
        root, arr = slab_store("paddy_doctor", len(keep), H, W)

        def decode(r):
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            w0, h0 = im.size
            if w0 > h0:                                          # store every photo upright (portrait)
                im = im.transpose(Image.Transpose.ROTATE_90)
            thumb = np.array(im.convert("L").resize((32, 32), Image.BILINEAR))
            return np.array(im.resize((W, H), Image.BILINEAR)).transpose(2, 0, 1), phash64(thumb), w0, h0
        rows, gi, i = [], 0, 0
        Image.init()                      # load every format plugin once, before threads race to import them
        with ThreadPoolExecutor(8) as pool:
            for pf in pfs:
                for g in range(pf.num_row_groups):
                    t = pf.read_row_group(g, columns=["image", "label"])
                    sel = [k for k in range(t.num_rows) if gi + k in keep_set]
                    gi += t.num_rows
                    if not sel:
                        continue
                    recs = t.take(sel).to_pylist()
                    for r, (rgb, h, w0, h0) in zip(recs, pool.map(decode, recs)):
                        arr["rgb"][i] = rgb
                        arr["present"][i] = (True, False, False)
                        arr["y"][i] = r["label"]
                        rows.append({"image_id": r["image"].get("path"), "label": PD_CLASSES[r["label"]],
                                     "orig_w": w0, "orig_h": h0, "phash": str(h)})
                        i += 1
        meta = pd.DataFrame(rows)
        # near-duplicate photos (<= 4 of 64 hash bits) are kept together, so no copy of a photo is in train and test
        pairs = hamming_pairs([int(h) for h in meta.phash], thr=4)
        parent = list(range(len(meta)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a, b in pairs:
            parent[find(a)] = find(b)
        group = np.array([find(a) for a in range(len(meta))])
        glabel = {}
        for k, gid in enumerate(group):
            glabel.setdefault(gid, meta.label.iat[k])
        gsize = np.bincount(group, minlength=len(meta))
        gsplit = {}
        for c in PD_CLASSES:                                    # stratified 70 / 15 / 15 split of duplicate groups
            gids = [g for g, lab in glabel.items() if lab == c]
            gids = [gids[k] for k in rng.permutation(len(gids))]
            total, acc = sum(int(gsize[g]) for g in gids), 0
            for g in gids:
                gsplit[g] = "train" if acc < 0.70 * total else ("val" if acc < 0.85 * total else "test")
                acc += int(gsize[g])
        meta["dup_group"] = group
        meta["split"] = [gsplit[g] for g in group]
        mixed = sum(1 for g in set(group) if meta.label[group == g].nunique() > 1) if pairs else 0
        info = {"sig": sig, "title": "Paddy Doctor field photos (RGB)", "task": "cls", "classes": PD_CLASSES,
                "layers": {"rgb": True, "thermal": False, "lidar": False},
                "source": "Petchiammal et al. 2023, Paddy Doctor (Tirunelveli, Tamil Nadu), 10-class Kaggle release",
                "url": "https://huggingface.co/datasets/Project-AgML/paddy_disease_classification",
                "license": "see the dataset card (Paddy Doctor / Kaggle terms)", "view": "ground photos of plants and leaves",
                "near_duplicate_pairs": len(pairs), "duplicate_groups": int((np.bincount(group) > 1).sum()),
                "groups_with_mixed_labels": int(mixed)}
        slab_finish(root, arr, meta, info)
        return slab_open("paddy_doctor", sig)

    try:
        SRC_PADDY = build_paddy() if "B" in CFG["parts"] else None
    except Exception:
        traceback.print_exc()
        SRC_PADDY = None
    mo.md(f"**Source 3 · Paddy Doctor:** {len(SRC_PADDY['y']) if SRC_PADDY else 'not built (not requested, or download failed)'}"
          " slabs (RGB layer filled).")
    return PD_CLASSES, SRC_PADDY


@app.cell
def _(CFG, DATA_DIR, Image, PD_CLASSES, ThreadPoolExecutor, io, json, mo, np, pd, phash64, slab_finish, slab_open,
      slab_store, traceback):
    # ================================ source 7: Odisha rice leaves (another dataset; used only to test B's models) ===
    ODISHA_MAP = {"Bacterialblight": "bacterial_leaf_blight", "Blast": "blast", "Brownspot": "brown_spot", "Tungro": "tungro"}

    def build_odisha():
        sig = {"v": 1, "h": CFG["b_h"], "w": CFG["b_w"], "max": CFG["g_odisha_max"], "seed": CFG["seed"]}
        ds = slab_open("odisha_leaf", sig)
        if ds is not None:
            return ds
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        f = hf_hub_download("Project-AgML/rice_leaf_disease_classification_india", "data/train-00000-of-00001.parquet",
                            repo_type="dataset", cache_dir=DATA_DIR / "hf")
        pf = pq.ParquetFile(f)
        names = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]          # order on the dataset card
        try:
            names = json.loads(pf.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        except Exception:
            pass
        labels = pf.read(columns=["label"]).column("label").to_numpy()
        keep = np.arange(len(labels))
        if CFG["g_odisha_max"]:
            rng = np.random.default_rng(CFG["seed"])
            per = max(4, CFG["g_odisha_max"] // len(names))
            keep = np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:per] for c in range(len(names))]))
        keep_set = set(keep.tolist())
        H, W = CFG["b_h"], CFG["b_w"]
        root, arr = slab_store("odisha_leaf", len(keep), H, W)

        def decode(r):
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            w0, h0 = im.size
            if w0 > h0:                                          # upright, like the Paddy Doctor slabs
                im = im.transpose(Image.Transpose.ROTATE_90)
            w1, h1 = im.size                                     # centre-crop to Paddy Doctor's 3:4 shape, no stretching
            if abs(w1 / h1 - W / H) > 0.02:
                cw, ch = (w1, round(w1 * H / W)) if w1 / h1 < W / H else (round(h1 * W / H), h1)
                im = im.crop(((w1 - cw) // 2, (h1 - ch) // 2, (w1 - cw) // 2 + cw, (h1 - ch) // 2 + ch))
            thumb = np.array(im.convert("L").resize((32, 32), Image.BILINEAR))
            return np.array(im.resize((W, H), Image.BILINEAR)).transpose(2, 0, 1), phash64(thumb), w0, h0
        rows, gi, i = [], 0, 0
        Image.init()
        with ThreadPoolExecutor(8) as pool:
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g, columns=["image", "label"])
                sel = [k for k in range(t.num_rows) if gi + k in keep_set]
                gi += t.num_rows
                if not sel:
                    continue
                recs = t.take(sel).to_pylist()
                for r, (rgb, h, w0, h0) in zip(recs, pool.map(decode, recs)):
                    lab = ODISHA_MAP[names[r["label"]]]
                    arr["rgb"][i] = rgb
                    arr["present"][i] = (True, False, False)
                    arr["y"][i] = PD_CLASSES.index(lab)
                    rows.append({"image_id": r["image"].get("path") or f"odisha_{gi}", "label": lab,
                                 "source_label": names[r["label"]], "orig_w": w0, "orig_h": h0, "phash": str(h),
                                 "split": "external"})
                    i += 1
        info = {"sig": sig, "title": "Odisha rice leaf disease photos (RGB), test only", "task": "cls", "classes": PD_CLASSES,
                "layers": {"rgb": True, "thermal": False, "lidar": False},
                "source": "Sethy et al. 2020, Rice Leaf Disease Image Samples (Odisha), Mendeley fwcj7stb8r",
                "url": "https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india",
                "license": "CC BY 4.0", "view": "leaf photos from another state, camera and season",
                "external_test": True, "classes_present": sorted(set(ODISHA_MAP.values()))}
        slab_finish(root, arr, pd.DataFrame(rows), info)
        return slab_open("odisha_leaf", sig)

    try:
        SRC_ODISHA = build_odisha() if ("G" in CFG["parts"] and "B" in CFG["parts"]) else None
    except Exception:
        traceback.print_exc()
        SRC_ODISHA = None
    mo.md(f"**Source 7 · Odisha rice leaves (test only):** {len(SRC_ODISHA['y']) if SRC_ODISHA else 'not built'} slabs of "
          "4 diseases that Paddy Doctor also has; never used for training.")
    return (SRC_ODISHA,)


@app.cell
def _(CFG, DATA_DIR, SMOKE, mo, ndi, np, pd, slab_finish, slab_open, slab_store, traceback):
    # ================================ source 4: drone LiDAR point clouds (VineLiDAR) ================================
    VINE_FILES = ["data/20220714_FLEXIGROBOTS_L1_PRO_20M_4MS_B9.pcd", "data/20220908_FLEXIGROBOTS_L1_PRO_20M_4MS_B9.pcd"]

    def read_pcd(path):
        """Binary PCD with fields x y z rgb (float32; colour packed as 0x00RRGGBB)."""
        hdr = {}
        with open(path, "rb") as f:
            for _k in range(40):
                line = f.readline().decode("ascii", "replace").strip()
                if line and not line.startswith("#"):
                    key, _s, val = line.partition(" ")
                    hdr[key] = val
                    if key == "DATA":
                        break
            assert hdr.get("DATA") == "binary" and hdr["FIELDS"].split() == ["x", "y", "z", "rgb"], hdr
            a = np.fromfile(f, dtype="<f4", count=int(hdr["POINTS"]) * 4).reshape(-1, 4)
        c = a[:, 3].copy().view(np.uint32)
        return a[:, :3].astype(np.float64), np.stack([(c >> 16) & 255, (c >> 8) & 255, c & 255], 1).astype(np.uint8)

    def rasterise(xyz, col, cell):
        """Top-view rasters: RGB of the highest point, top surface, ground (lowest returns, 3 m window), point count."""
        x, y, z = xyz.T
        x0, y1 = x.min(), y.max()
        W, H = int((x.max() - x0) / cell) + 1, int((y1 - y.min()) / cell) + 1
        flat = ((y1 - y) / cell).astype(np.int64) * W + ((x - x0) / cell).astype(np.int64)     # row 0 = north
        o = np.argsort(z, kind="stable")
        top = np.full(H * W, np.nan, np.float32)
        top[flat[o]] = z[o]                                     # highest return wins
        rgb = np.zeros((H * W, 3), np.uint8)
        rgb[flat[o]] = col[o]
        low = np.full(H * W, np.inf, np.float32)
        np.minimum.at(low, flat, z.astype(np.float32))
        cnt = np.bincount(flat, minlength=H * W).reshape(H, W).astype(np.float32)
        top, rgb, low = top.reshape(H, W), rgb.reshape(H, W, 3), low.reshape(H, W)
        empty = np.isnan(top)
        if empty.any():
            ind = ndi.distance_transform_edt(empty, return_distances=False, return_indices=True)
            top, rgb, low = top[tuple(ind)], rgb[ind[0], ind[1]], low[tuple(ind)]
        k = max(3, int(round(3.0 / cell)))
        ground = ndi.uniform_filter(ndi.minimum_filter(low, size=k), size=k)
        return rgb, np.clip(top - ground, 0, None), cnt, empty

    def build_vine():
        sig = {"v": 2, "files": CFG["d_files"], "cell": CFG["d_cell"], "tile": CFG["d_tile"], "max": CFG["d_max_per_file"]}
        ds = slab_open("vine_lidar", sig)
        if ds is not None:
            return ds
        from huggingface_hub import hf_hub_download
        T, cell = CFG["d_tile"], CFG["d_cell"]
        tiles, rows = [], []
        for fname in VINE_FILES[: CFG["d_files"]]:
            xyz, col = read_pcd(hf_hub_download("Voxel51/VineLiDAR", fname, repo_type="dataset", cache_dir=DATA_DIR / "hf"))
            rgb, chm, cnt, empty = rasterise(xyz, col, cell)
            H, W = chm.shape
            n_before = len(tiles)
            for r0 in range(0, H - T + 1, T):
                for c0 in range(0, W - T + 1, T):
                    if empty[r0:r0 + T, c0:c0 + T].mean() > 0.3:
                        continue
                    ch = chm[r0:r0 + T, c0:c0 + T].reshape(T // 4, 4, T // 4, 4).max((1, 3))       # canopy top per 4x4
                    dn = cnt[r0:r0 + T, c0:c0 + T].reshape(T // 4, 4, T // 4, 4).sum((1, 3)) / (4 * cell) ** 2
                    tiles.append((rgb[r0:r0 + T, c0:c0 + T].transpose(2, 0, 1), np.stack([ch, dn / 300.0])))
                    stem = fname.split("/")[-1]
                    rows.append({"file": stem, "date": f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}", "altitude_m": 20,
                                 "row": r0 // T, "col": c0 // T, "x_m": c0 * cell, "y_m": r0 * cell,
                                 "valid_frac": float(1 - empty[r0:r0 + T, c0:c0 + T].mean()), "chm_p95_m": float(np.percentile(ch, 95))})
            if CFG["d_max_per_file"]:                            # smoke mode: a few tiles per flight
                tiles, rows = tiles[:n_before + CFG["d_max_per_file"]], rows[:n_before + CFG["d_max_per_file"]]
        root, arr = slab_store("vine_lidar", len(tiles), T, T)
        for i, (rgb_t, li) in enumerate(tiles):
            arr["rgb"][i] = rgb_t
            arr["lidar"][i] = li.astype(np.float16)
            arr["present"][i] = (True, False, True)
            arr["y"][i] = -1
        info = {"sig": sig, "title": "Drone LiDAR + RGB (VineLiDAR, vineyard)", "task": "none", "classes": [],
                "layers": {"rgb": True, "thermal": False, "lidar": True},
                "source": "VineLiDAR, DJI Matrice 300 + Zenmuse L1, 20 m AGL, block B9, July and September 2022",
                "url": "https://huggingface.co/datasets/Voxel51/VineLiDAR", "license": "CC BY 4.0",
                "view": f"drone LiDAR rasterised at {cell * 100:.0f} cm (RGB = colour of the highest return); "
                        "LiDAR layer = canopy height above a local ground surface (m) and returns per m2 / 300",
                "note": "vineyard, not paddy: no public paddy drone LiDAR exists; used to test the LiDAR layer only"}
        slab_finish(root, arr, pd.DataFrame(rows), info)
        return slab_open("vine_lidar", sig)

    try:
        SRC_VINE = build_vine() if "S" in CFG["parts"] else None
    except Exception:
        traceback.print_exc()
        SRC_VINE = None
    mo.md(f"**Source 4 · drone LiDAR (vineyard):** {len(SRC_VINE['y']) if SRC_VINE else 'not built (not requested, or download failed)'}"
          " slabs (RGB + LiDAR layers filled).")
    return (SRC_VINE,)


@app.cell
def _(CFG, DATA_DIR, Image, SMOKE, ThreadPoolExecutor, fetch_file, group_split, io, letterbox, mo, np, pd, phash64,
      slab_finish, slab_open, slab_store, traceback, zipfile):
    # ================================ sources 5-6: ICAR-IIRR priority problems and nitrogen status ================================
    PEST_URL = "https://zenodo.org/api/records/8418217/files/Rice%20Pest%20Dataset.zip/content"
    SMUT_URL = ("https://data.mendeley.com/public-files/datasets/gpsft4c2zy/files/332b30e3-8822-42ee-a701-ed0257f38fa2/"
                "file_downloaded")
    E_CLASSES = ["healthy", "n_deficiency", "blast", "brown_spot", "bacterial_leaf_blight"]   # trained; false smut = few-shot

    def decode_all(blobs, size):
        """Photos -> letterboxed RGB layers + perceptual hashes (threads)."""
        Image.init()                      # load every format plugin once, before threads race to import them

        def dec(b):
            im = Image.open(io.BytesIO(b))
            thumb = np.array(im.convert("L").resize((32, 32), Image.BILINEAR))
            return np.array(letterbox(im, size)).transpose(2, 0, 1), phash64(thumb)
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(dec, blobs))

    def cap_per_class(labels, cap, seed):
        labels = np.asarray(labels)
        rng = np.random.default_rng(seed)
        return np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:cap] for c in np.unique(labels)]))

    def store(name, blobs, rows, classes, split_override, sig, info):
        dec = decode_all(blobs, CFG["e_px"])
        root, arr = slab_store(name, len(blobs), CFG["e_px"], CFG["e_px"])
        for i, (r, (rgb, _h)) in enumerate(zip(rows, dec)):
            arr["rgb"][i] = rgb
            arr["present"][i] = (True, False, False)
            arr["y"][i] = classes.index(r["label"])
        meta = pd.DataFrame(rows)
        meta["phash"] = [str(h) for _r, h in dec]
        split, group, npairs = group_split(meta.label.tolist(), meta.phash.tolist(), CFG["seed"])
        meta["split"], meta["dup_group"] = split, group
        for lab, s in split_override.items():
            meta.loc[meta.label == lab, "split"] = s
        slab_finish(root, arr, meta, info | {"sig": sig, "classes": classes, "near_duplicate_pairs": npairs})
        return slab_open(name, sig)

    def build_pests():
        sig = {"v": 1, "px": CFG["e_px"], "max": CFG["e_max"], "seed": CFG["seed"]}
        ds = slab_open("rice_pests", sig)
        if ds is not None:
            return ds
        z = zipfile.ZipFile(fetch_file(PEST_URL, DATA_DIR / "raw" / "rice_pest_zenodo.zip"))
        names = sorted(n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
        labels = [n.split("/")[-2] for n in names]
        keep = cap_per_class(labels, CFG["e_max"], CFG["seed"])
        rows = [{"file": names[k], "label": labels[k], "source": "Rice Pest Dataset"} for k in keep]
        info = {"title": "Rice pests (close-up photos)", "task": "cls", "layers": {"rgb": True, "thermal": False, "lidar": False},
                "source": "Rice Pest Dataset (Quach et al. 2024, Data in Brief 52, 110046; FPT University, Can Tho): photos "
                          "gathered from ImageNet, COCO, IP102 and the web, Zenodo 8418217",
                "url": "https://zenodo.org/records/8418217", "license": "CC BY 4.0",
                "view": "close-up photos of the insects from the web (not field or drone views)"}
        return store("rice_pests", [z.read(names[k]) for k in keep], rows, sorted(set(labels)), {}, sig, info)

    def build_iirr():
        sig = {"v": 1, "px": CFG["e_px"], "max": CFG["e_max"], "seed": CFG["seed"]}
        ds = slab_open("iirr_field", sig)
        if ds is not None:
            return ds
        import py7zr
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        blobs, rows = [], []
        # Paddy Doctor field photos: healthy ('normal'), blast, brown spot, bacterial leaf blight
        pdc = {8: "healthy", 3: "blast", 4: "brown_spot", 0: "bacterial_leaf_blight"}
        pfs = [pq.ParquetFile(hf_hub_download("Project-AgML/paddy_disease_classification", f"data/train-{k:05d}-of-00002.parquet",
                                              repo_type="dataset", cache_dir=DATA_DIR / "hf")) for k in range(2)]
        lab = np.concatenate([p.read(columns=["label"]).column("label").to_numpy() for p in pfs])
        sel = np.flatnonzero(np.isin(lab, list(pdc)))
        want, gi = set(sel[cap_per_class(lab[sel], CFG["e_max"], CFG["seed"])].tolist()), 0
        for pf in pfs:
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g, columns=["image", "label"])
                ks = [k for k in range(t.num_rows) if gi + k in want]
                gi += t.num_rows
                for r in (t.take(ks).to_pylist() if ks else []):
                    blobs.append(r["image"]["bytes"])
                    rows.append({"source": "Paddy Doctor", "label": pdc[r["label"]], "lcc": np.nan, "file": r["image"].get("path")})
        # PaddyNet leaf colour chart (the N method in the team's nutrient notes): original photos only; the augmented
        # copies are left out because copies of a test photo in training would leak. LCC 2-3 = nitrogen deficient.
        t = pq.read_table(hf_hub_download("Project-AgML/PaddyNet_LCC_classification", "data/train-00000-of-00001.parquet",
                                          repo_type="dataset", cache_dir=DATA_DIR / "hf")).to_pylist()
        lcc = [r for r in t if r["image_source"] == "Original img"]
        keep = cap_per_class([r["label"] for r in lcc], CFG["e_max"], CFG["seed"])
        for k in keep:
            level = int(lcc[k]["label"]) + 2
            blobs.append(lcc[k]["image"]["bytes"])
            rows.append({"source": "PaddyNet LCC", "label": "n_deficiency" if level <= 3 else "healthy", "lcc": level,
                         "file": lcc[k]["image"].get("path")})
        # False smut (Mendeley): only 44 photos, so it is the few-shot class (never trained on)
        out = DATA_DIR / "raw" / "false_smut"
        if not out.exists():
            with py7zr.SevenZipFile(fetch_file(SMUT_URL, DATA_DIR / "raw" / "false_smut_mendeley.7z"), "r") as a:
                a.extractall(path=out)
        for p in sorted(out.rglob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                blobs.append(p.read_bytes())
                rows.append({"source": "Mendeley false smut", "label": "false_smut", "lcc": np.nan, "file": p.name})
        info = {"title": "ICAR-IIRR priorities: field photos", "task": "cls",
                "layers": {"rgb": True, "thermal": False, "lidar": False},
                "source": "Paddy Doctor (healthy, blast, brown spot, BLB) + PaddyNet leaf colour chart (Siddique et al. 2023, "
                          "original photos) + RICE FALSE SMUT (Sethy et al. 2020, Mendeley gpsft4c2zy)",
                "url": "https://huggingface.co/datasets/Project-AgML/PaddyNet_LCC_classification ; "
                       "https://data.mendeley.com/datasets/gpsft4c2zy", "license": "CC BY 4.0 (PaddyNet, false smut); Paddy Doctor per its card",
                "view": "ground photos of plants and leaves"}
        return store("iirr_field", blobs, rows, E_CLASSES + ["false_smut"], {"false_smut": "novel"}, sig, info)

    SRC_PESTS, SRC_IIRR = None, None
    if "E" in CFG["parts"]:
        try:
            SRC_PESTS = build_pests()
        except Exception:
            traceback.print_exc()
        try:
            SRC_IIRR = build_iirr()
        except Exception:
            traceback.print_exc()
    mo.md(f"**Source 5 · rice pests:** {len(SRC_PESTS['y']) if SRC_PESTS else 'not built'} slabs · **Source 6 · ICAR-IIRR "
          f"field photos** (healthy, N deficiency, blast, brown spot, BLB, false smut): {len(SRC_IIRR['y']) if SRC_IIRR else 'not built'} slabs.")
    return E_CLASSES, SRC_IIRR, SRC_PESTS


@app.cell
def _(ADIR, SRC_BLAST, SRC_IIRR, SRC_ODISHA, SRC_PADDY, SRC_PESTS, SRC_VINE, SRC_WEEDY, hamming_pairs, mo, np, pd):
    # ================================ 2 · dataset checks ================================
    def check_source(key, ds):
        out, meta, info = [], ds["meta"], ds["info"]

        def add(check, ok, detail, level="FAIL"):
            out.append({"source": key, "check": check, "result": "PASS" if ok else level, "detail": detail})
        n = len(ds["y"])
        add("slab has all three layers", all(k in ds for k in ("rgb", "thermal", "lidar", "present")),
            f"rgb {tuple(ds['rgb'].shape[1:])}, thermal {tuple(ds['thermal'].shape[1:])}, lidar {tuple(ds['lidar'].shape[1:])}")
        pres = np.asarray(ds["present"]).mean(0)
        want = [info["layers"][k] for k in ("rgb", "thermal", "lidar")]
        add("present flags match the source", all((p == 1.0) if w else (p == 0.0) for p, w in zip(pres, want)),
            "RGB {:.0%} · thermal {:.0%} · LiDAR {:.0%} of slabs".format(*pres))
        sub = np.linspace(0, n - 1, min(n, 2000)).astype(int)
        fin = np.isfinite(np.asarray(ds["thermal"][sub], np.float32)).all() and np.isfinite(np.asarray(ds["lidar"][sub], np.float32)).all()
        add("thermal / LiDAR values finite", bool(fin), f"checked {len(sub)} slabs")
        std = np.asarray(ds["rgb"][sub]).reshape(len(sub), -1).std(1)
        add("RGB not blank", (std > 2).mean() > 0.99, f"{(std <= 2).sum()} near-constant RGB layers", "WARN")
        if info["task"] == "cls":
            y = np.asarray(ds["y"])
            add("labels in range", bool(((y >= 0) & (y < len(info["classes"]))).all()),
                ", ".join(f"{c} {int((y == k).sum())}" for k, c in enumerate(info["classes"])))
        if "mask" in ds:
            vals = np.unique(np.asarray(ds["mask"][sub[:200]]))
            add("mask values are 0/1", set(vals.tolist()) <= {0, 1}, f"values {vals.tolist()}; weedy fraction mean "
                f"{meta.weedy_frac.mean():.1%}, tiles without weedy rice {(meta.weedy_frac == 0).sum()}")
        if "split" in meta and not info.get("external_test"):
            add("splits present", meta.split.nunique() >= 2, ", ".join(f"{k} {v}" for k, v in meta.split.value_counts().items()))
        if "phash" in meta and "split" in meta and not info.get("external_test"):
            pairs = hamming_pairs([int(h) for h in meta.phash], thr=4)
            sp = meta.split.to_numpy()
            cross = sum(1 for a, b in pairs if sp[a] != sp[b])
            own = "dup_group" in meta                      # our split: must be clean; authors' split: report only
            add("no near-duplicate photo across splits", cross == 0,
                f"{len(pairs)} near-duplicate pairs, {cross} across splits" + ("" if own else " (authors' split kept)"),
                "FAIL" if own else "WARN")
        if {"lat", "lon"} <= set(meta.columns):
            ok = meta.lat.between(8.5, 11.5).all() and meta.lon.between(104.0, 107.5).all() and meta.alt_m.between(5, 60).all()
            add("GPS inside the Mekong Delta, altitude 5-60 m", bool(ok),
                f"lat {meta.lat.min():.4f}-{meta.lat.max():.4f}, lon {meta.lon.min():.4f}-{meta.lon.max():.4f}, "
                f"alt {meta.alt_m.min():.1f}-{meta.alt_m.max():.1f} m")
            tr, te = meta[meta.split == "train"], meta[meta.split == "test"]
            if len(tr) and len(te):
                dx = (te.lon.to_numpy()[:, None] - tr.lon.to_numpy()[None]) * 111320 * np.cos(np.radians(te.lat.mean()))
                dy = (te.lat.to_numpy()[:, None] - tr.lat.to_numpy()[None]) * 110540
                near = (np.hypot(dx, dy).min(1) < 15).sum()
                add("test tiles away from training tiles", near == 0, f"{near} of {len(te)} test tiles have a training tile "
                    "centre within 15 m (overlapping ground: test scores may be optimistic)", "WARN")
        if info["layers"]["lidar"]:
            chm = np.asarray(ds["lidar"][sub, 0], np.float32)
            add("canopy height plausible", 0 <= chm.min() and chm.max() < 40,
                f"canopy height {chm.min():.2f}-{chm.max():.2f} m, median {np.median(chm):.2f} m")
        return out

    _srcs = {"1 blast RGB+T": SRC_BLAST, "2 weedy drone": SRC_WEEDY, "3 Paddy Doctor": SRC_PADDY, "4 drone LiDAR": SRC_VINE,
             "5 rice pests": SRC_PESTS, "6 IIRR field photos": SRC_IIRR, "7 Odisha leaves (test only)": SRC_ODISHA}
    CHECKS = pd.DataFrame([r for k, d in _srcs.items() if d is not None for r in check_source(k, d)],
                          columns=["source", "check", "result", "detail"])
    CHECKS.to_csv(ADIR / "dataset_checks.csv", index=False)
    _cards = pd.DataFrame([{"source": k, "slabs": len(d["y"]) if d else 0, "title": d["info"]["title"] if d else "FAILED",
                            "layers filled": ", ".join(l for l, v in d["info"]["layers"].items() if v) if d else "",
                            "view": d["info"].get("view", "") if d else "", "licence": d["info"].get("license", "") if d else "",
                            "url": d["info"].get("url", "") if d else ""} for k, d in _srcs.items()])
    _cards.to_csv(ADIR / "data_card.csv", index=False)
    _bad = CHECKS[CHECKS.result == "FAIL"]
    mo.vstack([mo.md("## 2 · The data: what is in each source, and checks"), mo.ui.table(_cards, selection=None),
               mo.md(f"**{(CHECKS.result == 'PASS').sum()} checks pass, {(CHECKS.result == 'WARN').sum()} warnings, "
                     f"{len(_bad)} failures.**" + (" Failures must be fixed before trusting the results." if len(_bad) else "")),
               mo.ui.table(CHECKS, selection=None, page_size=30)])
    return (CHECKS,)


@app.cell
def _(np, plt):
    # ================================ chart style (reference palette, validated for colour-blind separation) ======
    INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
    FAMILY = {"traditional": SERIES[0], "proposed": SERIES[1], "ablation": SERIES[2]}
    SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
                "#1c5cab", "#184f95", "#104281", "#0d366b"]

    def style(ax, grid="x"):
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8)
        if grid:
            ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.title.set_color(INK)
        ax.xaxis.label.set_color(INK2)
        ax.yaxis.label.set_color(INK2)

    def bar_panel(ax, labels, means, errs, fams, xlabel, title, xlim=(0, 1.0)):
        from matplotlib.patches import Patch
        yy = np.arange(len(labels))[::-1]
        errs = [e if (e == e and e > 0) else 0.0 for e in errs]
        ax.barh(yy, means, height=0.62, color=[FAMILY[f] for f in fams],
                xerr=errs if any(errs) else None, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        for y0, m, e in zip(yy, means, errs):
            ax.text(min(m + e + 0.012, xlim[1] - 0.01), y0, f"{m:.3f}", va="center", ha="left", fontsize=7, color=INK2)
        ax.set_yticks(yy, labels, fontsize=8)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        style(ax)
        seen = [f for f in FAMILY if f in fams]
        ax.legend(handles=[Patch(color=FAMILY[f], label=f) for f in seen], fontsize=7, frameon=False, ncol=len(seen),
                  loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    return FAMILY, GRID, INK, INK2, MUTED, SEQ_BLUE, SERIES, SURF, bar_panel, style


@app.cell
def _(ADIR, INK2, MUTED, SEQ_BLUE, SERIES, SRC_BLAST, SRC_IIRR, SRC_PADDY, SRC_PESTS, SRC_VINE, SRC_WEEDY, SURF, get_slab,
      mo, np, plt, style):
    # ================================ slab viewer: every layer of real slabs from each source ================================
    def pick(ds, key):
        meta = ds["meta"]
        if key == "blast":
            return [int(meta.index[meta.label == c][0]) for c in ("DL1", "DL3") if (meta.label == c).any()]
        if key == "weedy":
            return list(meta.sort_values("weedy_frac").index[[len(meta) // 2, -1]])
        if key == "paddy":
            return [int(meta.index[meta.label == c][0]) for c in ("blast", "hispa") if (meta.label == c).any()]
        if key == "pests":
            return [int(meta.index[meta.label == c][0]) for c in ("brown plant hopper",) if (meta.label == c).any()]
        if key == "iirr":
            return [int(meta.index[meta.label == c][0]) for c in ("n_deficiency", "false_smut") if (meta.label == c).any()]
        return [int(meta.chm_p95_m.idxmax()), int(meta.chm_p95_m.idxmin())]

    def show_slabs():
        from matplotlib.colors import LinearSegmentedColormap
        blues = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
        items = [(t, k, d, i) for t, k, d in [("rice blast plot", "blast", SRC_BLAST), ("weedy-rice drone tile", "weedy", SRC_WEEDY),
                                              ("Paddy Doctor photo", "paddy", SRC_PADDY), ("drone LiDAR tile", "vine", SRC_VINE),
                                              ("rice pest photo", "pests", SRC_PESTS), ("IIRR-priority photo", "iirr", SRC_IIRR)]
                 if d is not None for i in pick(d, k)]
        if not items:
            return mo.md("no sources built in this run")
        fig, ax = plt.subplots(len(items), 4, figsize=(9.5, 2.25 * len(items)), squeeze=False)
        fig.patch.set_facecolor(SURF)
        for r, (title, key, ds, i) in enumerate(items):
            s = get_slab(ds, i)
            ax[r, 0].imshow(s["rgb"].transpose(1, 2, 0))
            ax[r, 0].set_ylabel(f"{title}\n#{i}", fontsize=7, color=INK2)
            for c, (lay, ch, cmap, unit) in enumerate([("thermal", 1, "Oranges", "index"), ("lidar", 0, blues, "m")], start=1):
                a = ax[r, c]
                if s["present"][1 if lay == "thermal" else 2]:
                    im = a.imshow(s[lay][ch], cmap=cmap)
                    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
                    cb.ax.tick_params(labelsize=6, colors=INK2)
                    cb.set_label(unit, fontsize=6, color=INK2)
                else:
                    a.imshow(np.full((8, 8), 0.93), cmap="gray", vmin=0, vmax=1)
                    a.text(3.5, 3.5, f"no {lay}\nin this source", ha="center", va="center", fontsize=7, color=MUTED)
            lab = ax[r, 3]
            if s["mask"] is not None:
                lab.imshow(s["rgb"].transpose(1, 2, 0))
                ov = np.zeros(s["mask"].shape + (4,))
                ov[s["mask"] > 0] = (0.92, 0.41, 0.2, 0.55)
                lab.imshow(ov)
                lab.set_xlabel(f"weedy rice (orange) {s['mask'].mean():.0%} of tile", fontsize=7, color=INK2)
            else:
                lab.imshow(np.full((8, 8), 0.97), cmap="gray", vmin=0, vmax=1)
                lcc = s["meta"].get("lcc", float("nan"))
                txt = {"blast": lambda: f"blast grade\n{s['meta']['label']}",
                       "paddy": lambda: s["meta"]["label"].replace("_", " "),
                       "pests": lambda: s["meta"]["label"],
                       "iirr": lambda: s["meta"]["label"].replace("_", " ") + (f"\nleaf colour chart {int(lcc)}" if lcc == lcc else ""),
                       "vine": lambda: "no labels\n(structure only)"}[key]()
                lab.text(3.5, 3.5, txt, ha="center", va="center", fontsize=8, color=INK2)
            for a in ax[r]:
                a.set_xticks([])
                a.set_yticks([])
        for c, t in enumerate(["RGB layer", "thermal layer (thermal index)", "LiDAR layer (canopy height)", "label"]):
            ax[0, c].set_title(t, fontsize=8, color=INK2)
        fig.tight_layout()
        fig.savefig(ADIR / "slabs_preview.png", dpi=130)
        return fig

    def tile_map():
        """Where the weedy-rice tiles are: one panel per flight, metres east/north of the flight's centre. A static
        figure: inline Leaflet maps are heavy and fail on molab, so interactive maps are written to files instead."""
        if SRC_WEEDY is None:
            return mo.md("")
        meta = SRC_WEEDY["meta"]
        dates = sorted(meta.date.astype(str).unique())
        fig, ax = plt.subplots(1, len(dates), figsize=(3.2 * len(dates), 3.2), squeeze=False)
        fig.patch.set_facecolor(SURF)
        colors = {"train": SERIES[0], "val": SERIES[1], "test": SERIES[2]}
        for a, d in zip(ax[0], dates):
            g = meta[meta.date.astype(str) == d]
            e = (g.lon - g.lon.mean()) * 111320 * np.cos(np.radians(g.lat.mean()))
            n_ = (g.lat - g.lat.mean()) * 110574
            for sp_, c in colors.items():
                k = (g.split == sp_).to_numpy()
                a.scatter(e[k], n_[k], s=6, color=c, label=sp_)
            a.set_aspect("equal")
            a.set_title(f"{d} · {len(g)} tiles", fontsize=8, loc="left")
            a.set_xlabel("m east", fontsize=7)
            style(a, grid="both")
        ax[0, 0].set_ylabel("m north", fontsize=7)
        ax[0, 0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        return fig

    mo.vstack([mo.md("### What a slab looks like\nEach row is one real slab; empty layers are shown as such, never faked. "
                     "Below: the weedy-rice drone tiles of each flight (centres; blue train, orange val, aqua test)."),
               show_slabs(), tile_map()])
    return


@app.cell
def _(ADIR, CFG, mo, np, pd):
    # ================================ the team's own tables (02_Project_Documentation) inside the pipeline ============
    # Primary vulnerability windows in days after transplanting, from pestdetails_dat_6feb26.docx (a ~120-day crop).
    DOC_WINDOWS = {
        "blast": [(0, 20), (65, 80)],                 # leaf blast in the seedling stage, neck blast at booting-heading
        "brown_spot": [(0, 120)],                     # all stages
        "bacterial_leaf_blight": [(45, 65)],
        "sheath_blight": [(45, 65)],
        "false_smut": [(80, 100)],
        "bacterial_panicle_blight": [(65, 95)],
        "tungro": [(14, 21)],
        "hispa": [(5, 35)],
        "dead_heart": [(21, 45)],                     # stem borer, vegetative
        "brown plant hopper": [(0, 120)],             # all stages, most abundant in the reproductive phase
        "small brown plant hopper": [(0, 120)],
        "yellow rice borer": [(21, 45), (65, 90)],    # dead heart, then white ear head
        "asiatic rice borer": [(21, 45), (65, 90)],
        "rice gall midge": [(21, 45)],
        "rice leaf roller": [(21, 80)],               # leaf folder
        "rice leafhopper": [(21, 80)],
        "weedy_rice": [(5, 45)],                      # weeds: critical weed-free period 30-45 DAT
    }
    # Expected plant height in the Kharif season (Nitrogen and Water stress report, table 5): the reference the LiDAR
    # layer uses to flag stunting (N deficiency, tungro, water stress).
    DOC_HEIGHT_CM = {30: (25.29, 57.06), 60: (67.90, 108.0), 90: (91.31, 149.6), 120: (91.7, 183.6)}
    DOC_STAGES = [("seedling", 0, 20), ("tillering", 21, 45), ("max tillering-booting", 45, 65),
                  ("booting-heading", 65, 80), ("flowering-grain filling", 80, 100), ("maturity", 100, 120)]

    def stage_prior(probs, classes, dat, floor=None):
        """Down-weight classes outside their documented window at this DAT (weight `floor`), then renormalise.
        Classes without a documented window (healthy, N deficiency, ...) keep weight 1."""
        floor = CFG["stage_prior_floor"] if floor is None else floor
        w = np.array([1.0 if c not in DOC_WINDOWS or any(a <= dat <= b for a, b in DOC_WINDOWS[c]) else floor for c in classes])
        p = np.asarray(probs, dtype=float) * w
        return p / p.sum(-1, keepdims=True)

    def stunting_flag(height_m, dat):
        """True where the LiDAR canopy height is below the documented lower bound for this DAT (interpolated)."""
        days = sorted(DOC_HEIGHT_CM)
        return np.asarray(height_m) < np.interp(dat, days, [DOC_HEIGHT_CM[d][0] for d in days]) / 100.0

    _win = pd.DataFrame([{"problem": c} | {s: ("✓" if any(max(a, s0) <= min(b, s1) for a, b in w) else "")
                                           for s, s0, s1 in DOC_STAGES} for c, w in DOC_WINDOWS.items()])
    _win.to_csv(ADIR / "doc_vulnerability_windows.csv", index=False)
    _ex = stage_prior([0.45, 0.40, 0.15], ["false_smut", "brown_spot", "healthy"], dat=40)
    mo.vstack([mo.md("### The team's documents inside the pipeline\n"
                     "From `02_Project_Documentation`: the pest and disease **vulnerability windows** (pest details, 6 Feb 2026) "
                     "and the **expected plant height** by stage (Nitrogen and Water stress report). The windows become a stage "
                     f"prior: at a known flight date, a problem outside its window keeps only {CFG['stage_prior_floor']:.0%} of "
                     "its weight. Example at 40 DAT: a photo scored false smut 0.45 / brown spot 0.40 becomes false smut "
                     f"{_ex[0]:.2f} / brown spot {_ex[1]:.2f}, because false smut appears at 80-100 DAT. Both tables go into the "
                     "exported model config for the Jetson. **Not tested on data here:** no public photo set records crop age."),
               mo.ui.table(_win, selection=None, page_size=20),
               mo.md("Expected height (cm): " + "; ".join(f"{d} DAT {lo:.0f}-{hi:.0f}" for d, (lo, hi) in DOC_HEIGHT_CM.items()))])
    return DOC_HEIGHT_CM, DOC_STAGES, DOC_WINDOWS, stage_prior, stunting_flag


@app.cell
def _(AMP, CFG, DEVICE, F, copy, math, nn, np, time, timm, torch):
    # ================================ models, batching, training and metrics ================================
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def autocast():
        return torch.autocast("cuda", dtype=AMP) if AMP is not None else torch.autocast("cpu", enabled=False)

    def _blk(i, o, s):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class SmallEnc(nn.Module):
        """Light CNN, 4 feature maps. stem_stride=4 for full-resolution RGB; 1 for the 1/4-resolution thermal/LiDAR layers."""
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
        """Pretrained timm backbone (the visual encoder), feature maps at strides 4, 8, 16, 32."""
        def __init__(self, name, in_chans=3, pretrained=True):
            super().__init__()
            red = timm.create_model(name, pretrained=False, features_only=True).feature_info.reduction()
            idx = tuple(i for i, r in enumerate(red) if r in (4, 8, 16, 32))
            self.m = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=idx, in_chans=in_chans)
            self.channels = self.m.feature_info.channels()

        def forward(self, x):
            return self.m(x)

    class SlabNet(nn.Module):
        """P1 SCOUT-Fusion on a slab: one encoder per layer (RGB: pretrained visual encoder; thermal, LiDAR: small CNNs),
        gated fusion at 4 scales (a layer with present = 0 gets exactly zero weight), heads for classes or pixels.
        Ablation switches: fusion='sum' (plain average of present layers), early=True (one encoder over stacked
        channels, as T4), freeze=True (visual encoder not trained)."""
        def __init__(self, n_out, task="cls", encoder="convnext_tiny.dinov3_lvd1689m", fusion="gated", early=False,
                     dims=(64, 96, 128, 192), emb_dim=128, pretrained=True, freeze=False):
            super().__init__()
            self.task, self.fusion, self.early = task, fusion, early
            cin = 7 if early else 3
            self.enc = nn.ModuleDict({"rgb": SmallEnc(cin, stem_stride=4) if encoder == "tiny" else TimmEnc(encoder, cin, pretrained)})
            if not early:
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
            if task == "seg":
                self.lat = nn.ModuleList([nn.Conv2d(dims[l], dims[0], 1) for l in range(4)])
                self.smooth = nn.Sequential(nn.Conv2d(dims[0], dims[0], 3, 1, 1, bias=False), nn.BatchNorm2d(dims[0]),
                                            nn.ReLU(inplace=True))
                self.head = nn.Conv2d(dims[0], n_out, 1)
                self.emb = nn.Conv2d(dims[2], emb_dim, 1)
            else:                                           # fused multi-scale features + global RGB context path
                width = dims[3] + dims[2] + self.enc["rgb"].channels[3]
                self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, n_out))
                self.emb = nn.Linear(width, emb_dim)

        def forward(self, rgb, thermal, lidar, present):
            flag = {"rgb": present[:, 0], "thermal": present[:, 1], "lidar": present[:, 2]}
            if self.early:
                up = [F.interpolate(x * flag[k].view(-1, 1, 1, 1), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
                      for k, x in (("thermal", thermal), ("lidar", lidar))]
                feats = {"rgb": self.enc["rgb"](torch.cat([rgb] + up, 1))}
            else:
                src = {"rgb": rgb, "thermal": thermal, "lidar": lidar}
                feats = {m: self.enc[m](src[m]) for m in self.layers}
            fused, gates = [], []
            for l in range(4):
                ref = feats["rgb"][l].shape[-2:]
                ps, gl, ws = [], [], []
                for m in self.layers:
                    f = feats[m][l]
                    if f.shape[-2:] != ref:
                        f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
                    w = (flag[m] if not self.early else torch.ones_like(flag["rgb"])).view(-1, 1, 1, 1)
                    p = self.proj[l][m](f) * w
                    ps.append(p)
                    ws.append(w)
                    gl.append(self.gate[l][m](p) + torch.log(w.clamp_min(1e-4)))
                if len(ps) == 1:
                    y, g = ps[0], None
                elif self.fusion == "gated":
                    g = torch.softmax(torch.cat(gl, 1), 1)
                    y = sum(g[:, k:k + 1] * ps[k] for k in range(len(ps)))
                else:                                           # ablation: plain average of the present layers
                    g = None
                    y = sum(ps) / torch.cat(ws, 1).sum(1, keepdim=True).clamp_min(1.0)
                fused.append(y)
                gates.append(g)
            if self.task == "seg":
                p = self.lat[3](fused[3])
                for l in (2, 1, 0):
                    p = F.interpolate(p, size=fused[l].shape[-2:], mode="bilinear", align_corners=False) + self.lat[l](fused[l])
                logits = F.interpolate(self.head(self.smooth(p)), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
                return {"logits": logits, "emb": F.normalize(self.emb(fused[2]), dim=1), "gates": gates}
            pooled = torch.cat([fused[3].mean((2, 3)), fused[2].mean((2, 3)), feats["rgb"][3].mean((2, 3))], 1)
            return {"logits": self.head(pooled), "emb": F.normalize(self.emb(pooled), dim=1), "gates": gates}

    class TimmCls(nn.Module):
        """Traditional CNN classifier. layers=('rgb',) is T1; ('rgb', 'thermal') stacks the thermal layer as extra input
        channels (T4 early fusion; a missing layer can only arrive as zeros)."""
        def __init__(self, name, n_out, layers=("rgb",), pretrained=True):
            super().__init__()
            self.layers = layers
            self.m = timm.create_model(name, pretrained=pretrained, num_classes=n_out, in_chans=3 + 2 * (len(layers) - 1))

        def forward(self, rgb, thermal, lidar, present):
            src = {"thermal": (thermal, 1), "lidar": (lidar, 2)}
            xs = [rgb] + [F.interpolate(src[k][0] * present[:, src[k][1]].view(-1, 1, 1, 1), size=rgb.shape[-2:],
                                        mode="bilinear", align_corners=False) for k in self.layers if k != "rgb"]
            pooled = self.m.forward_head(self.m.forward_features(torch.cat(xs, 1)), pre_logits=True)
            return {"logits": self.m.get_classifier()(pooled), "emb": F.normalize(pooled.float(), dim=1)}

    class ThermalCls(nn.Module):
        """Traditional thermal-only CNN (the thermal layer alone)."""
        def __init__(self, n_out):
            super().__init__()
            self.enc = SmallEnc(2, chs=(32, 64, 96, 128))
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128 + 96, n_out))

        def forward(self, rgb, thermal, lidar, present):
            f = self.enc(thermal)
            pooled = torch.cat([f[3].mean((2, 3)), f[2].mean((2, 3))], 1)
            return {"logits": self.head(pooled), "emb": F.normalize(pooled, dim=1)}

    def batch(ds, idx, aug=None, drop=0.0, rng=None, crop=None):
        """Slabs -> tensors on the device. aug: None | 'aerial' (flips, 90-degree turns, light colour jitter) |
        'ground' (flips, colour jitter); drop: sensor dropout (a present thermal/LiDAR layer is switched off);
        crop: random square crop (segmentation)."""
        idx = np.asarray(idx)
        rgb = torch.from_numpy(np.ascontiguousarray(ds["rgb"][idx]))
        th = torch.from_numpy(np.ascontiguousarray(ds["thermal"][idx]).astype(np.float32))
        li = torch.from_numpy(np.ascontiguousarray(ds["lidar"][idx]).astype(np.float32))
        pr = torch.from_numpy(np.ascontiguousarray(ds["present"][idx]).astype(np.float32))
        y = torch.from_numpy(np.asarray(ds["y"])[idx].astype(np.int64))
        mk = torch.from_numpy(np.ascontiguousarray(ds["mask"][idx]).astype(np.int64)) if "mask" in ds else None
        if crop:
            H, W = rgb.shape[-2:]
            ys = rng.integers(0, (H - crop) // 4 + 1, len(idx)) * 4
            xs = rng.integers(0, (W - crop) // 4 + 1, len(idx)) * 4
            cut = lambda t, k, s: t[k, ..., ys[k] // s:(ys[k] + crop) // s, xs[k] // s:(xs[k] + crop) // s]
            rgb = torch.stack([cut(rgb, k, 1) for k in range(len(idx))])
            th = torch.stack([cut(th, k, 4) for k in range(len(idx))])
            li = torch.stack([cut(li, k, 4) for k in range(len(idx))])
            mk = torch.stack([cut(mk, k, 1) for k in range(len(idx))])
        rgb = rgb.to(DEVICE, non_blocking=True).float().div_(255)
        th, li, pr, y = (t.to(DEVICE, non_blocking=True) for t in (th, li, pr, y))
        mk = mk.to(DEVICE, non_blocking=True) if mk is not None else None
        if aug:
            for k in range(len(idx)):
                ops = []
                if rng.random() < 0.5:
                    ops.append(lambda t: t.flip(-1))
                if rng.random() < 0.5:
                    ops.append(lambda t: t.flip(-2))
                if aug == "aerial" and rgb.shape[-1] == rgb.shape[-2]:
                    r = int(rng.integers(0, 4))
                    ops.append(lambda t, r=r: torch.rot90(t, r, dims=(-2, -1)))
                for op in ops:
                    rgb[k], th[k], li[k] = op(rgb[k]), op(th[k]), op(li[k])
                    if mk is not None:
                        mk[k] = op(mk[k])
            b_ = torch.empty(len(idx), 1, 1, 1, device=DEVICE).uniform_(0.85, 1.15)
            c_ = torch.empty(len(idx), 1, 1, 1, device=DEVICE).uniform_(0.85, 1.15)
            m_ = rgb.mean((1, 2, 3), keepdim=True)
            rgb = (((rgb - m_) * c_ + m_) * b_).clamp_(0, 1)
        if drop:
            pr[:, 1:] = pr[:, 1:] * (torch.rand(len(idx), 2, device=DEVICE) > drop).float()
        return {"rgb": (rgb - MEAN) / STD, "thermal": th, "lidar": li, "present": pr, "y": y, "mask": mk}

    def is_pretrained_param(name):
        """Pretrained backbone weights: the visual encoder of SlabNet, or a timm classifier without its new head."""
        return name.startswith("enc.rgb.m.") or (name.startswith("m.") and "classifier" not in name)

    def param_groups(model, lr, enc_mult=0.1):
        """SlabNet's pretrained foundation encoder trains at 0.1 x lr (standard for fine-tuning foundation models; a
        higher rate knocked it off course on small data); the timm CNN baselines keep one learning rate for all layers.
        Part P's recovery fine-tuning after pruning uses enc_mult=1 (one low rate for the whole network)."""
        pre = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("enc.rgb.m.")]
        rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("enc.rgb.m.")]
        return ([{"params": pre, "lr": lr * enc_mult}] if pre else []) + [{"params": rest, "lr": lr}]

    def warm_backbone(model, epochs):
        """Linear-probe-then-fine-tune: the pretrained backbone stays frozen for the first ~10% of epochs so the new
        head learns before it can disturb the pretrained features (~15% of epochs). Returns (backbone params, warm-up epochs)."""
        backbone = [p for n, p in model.named_parameters() if p.requires_grad and is_pretrained_param(n)]
        return backbone, (max(1, round(0.15 * epochs)) if (backbone and epochs >= 3) else 0)

    def proto_loss(emb, y, scale=10.0):
        """Episodic prototype (ProtoNet) loss inside the batch: the meta-learning signal behind the few-shot head."""
        classes = [c for c in y.unique().tolist() if (y == c).sum() >= 2]
        if len(classes) < 2:
            return emb.sum() * 0
        protos, qv, qy = [], [], []
        for j, c in enumerate(classes):
            ids = (y == c).nonzero().flatten()
            ids = ids[torch.randperm(len(ids), device=ids.device)]
            h = len(ids) // 2
            protos.append(F.normalize(emb[ids[:h]].mean(0), dim=0))
            qv.append(emb[ids[h:]])
            qy += [j] * (len(ids) - h)
        logits = scale * torch.cat(qv) @ torch.stack(protos).T
        return F.cross_entropy(logits, torch.tensor(qy, device=emb.device))

    def cls_metrics(y, pred, n):
        from sklearn.metrics import accuracy_score, f1_score, recall_score
        return {"accuracy": float(accuracy_score(y, pred)),
                "macro_f1": float(f1_score(y, pred, labels=list(range(n)), average="macro", zero_division=0)),
                "recall": recall_score(y, pred, labels=list(range(n)), average=None, zero_division=0).round(4).tolist(),
                "f1": f1_score(y, pred, labels=list(range(n)), average=None, zero_division=0).round(4).tolist()}

    def bootstrap_ci(y, pred, n_boot=1000, seed=0):
        rng = np.random.default_rng(seed)
        hit = (np.asarray(y) == np.asarray(pred)).astype(np.float32)
        bs = hit[rng.integers(0, len(hit), (n_boot, len(hit)))].mean(1)
        return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    @torch.no_grad()
    def eval_cls(model, ds, idx, n, present_mask=None, bs=128):
        model.eval()
        probs = []
        for i in range(0, len(idx), bs):
            b = batch(ds, idx[i:i + bs])
            pr = b["present"] if present_mask is None else b["present"] * torch.tensor(present_mask, device=DEVICE, dtype=torch.float32)
            with autocast():
                out = model(b["rgb"], b["thermal"], b["lidar"], pr)
            probs.append(out["logits"].float().softmax(1).cpu().numpy())
        p = np.concatenate(probs)
        return {"probs": p, "pred": p.argmax(1)} | cls_metrics(np.asarray(ds["y"])[idx], p.argmax(1), n)

    FIT_LOG = []          # one row per training run: the fit check and what was done about it (part G reports it)
    REMEDY = {"regularised": "MixUp/CutMix + weight EMA + weight decay x2", "longer": "1.5x the epochs"}

    class Ema:
        """Moving average of the weights, as in COCO detector training (YOLO, DETR): the averaged copy is the one that is
        validated and kept. The decay ramps up over the first steps so a short run is not stuck with its start."""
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

    def mix_batch(b, rng, seg=False):
        """MixUp or CutMix (the augmentations of ImageNet and COCO training recipes) on half the batches. CutMix pastes a
        box from another sample of the batch into every layer (and, for segmentation, its mask: copy-paste); MixUp blends
        two samples. Returns the batch and (second labels, weight of the first) for the loss, or None."""
        B = len(b["rgb"])
        if B < 2 or rng.random() < 0.5:
            return b, None
        perm = torch.from_numpy(rng.permutation(B)).to(b["rgb"].device)
        out = dict(b)
        if not seg and rng.random() < 0.5:
            lam = float(rng.beta(0.4, 0.4))
            for k in ("rgb", "thermal", "lidar"):
                out[k] = lam * b[k] + (1 - lam) * b[k][perm]
            return out, (b["y"][perm], lam)
        H, W = b["rgb"].shape[-2:]
        cut = math.sqrt(1 - float(rng.beta(1.0, 1.0)))
        h, w = int(H * cut) // 4 * 4, int(W * cut) // 4 * 4             # on the 4-pixel grid of the thermal / LiDAR layers
        y0, x0 = int(rng.integers(0, (H - h) // 4 + 1)) * 4, int(rng.integers(0, (W - w) // 4 + 1)) * 4
        for k, f_ in (("rgb", 1), ("thermal", 4), ("lidar", 4)):
            t = b[k].clone()
            sl = (Ellipsis, slice(y0 // f_, (y0 + h) // f_), slice(x0 // f_, (x0 + w) // f_))
            t[sl] = b[k][perm][sl]
            out[k] = t
        if seg:
            mk = b["mask"].clone()
            mk[:, y0:y0 + h, x0:x0 + w] = b["mask"][perm][:, y0:y0 + h, x0:x0 + w]
            out["mask"] = mk
            return out, None
        return out, (b["y"][perm], 1 - h * w / (H * W))

    def fit_check(hist, kind):
        """Over- or underfitting, read off the learning curves at the epoch that was kept: train score (clean training
        images, no augmentation) against validation score. Overfitting: train above validation by more than
        CFG['overfit_gap'], at the kept epoch or, if validation peaked in the first half of the run, at the last epoch (an
        early peak followed by the curves parting). Underfitting: the model does not fit even its training images (train below CFG['underfit_cls']
        for macro-F1 or CFG['underfit_seg'] for IoU). No validation set: the last epoch's train score only."""
        h = [x for x in hist if x.get("val_score") is not None]
        if not h:
            t = hist[-1]["train_score"] if hist else float("nan")
            return {"verdict": "no validation set (part G compares train and test)", "train": t, "val": float("nan"),
                    "gap": float("nan"), "best epoch": len(hist), "epochs run": len(hist)}
        b = max(h, key=lambda x: x["val_score"])
        gap = b["train_score"] - b["val_score"]
        late = h[-1]["train_score"] - h[-1]["val_score"]            # the curves after the kept epoch
        early_peak = b["epoch"] <= 0.5 * h[-1]["epoch"] and late > CFG["overfit_gap"]
        floor = CFG["underfit_seg" if kind == "seg" else "underfit_cls"]
        verdict = ("overfitting" if gap > CFG["overfit_gap"] or early_peak else
                   "underfitting" if b["train_score"] < floor else "good fit")
        return {"verdict": verdict, "train": b["train_score"], "val": b["val_score"], "gap": gap, "best epoch": b["epoch"],
                "epochs run": h[-1]["epoch"]}

    def guard(model, fit0, best0, hist0, init, retrain, name, task, log):
        """After a base run: if the fit check failed, retrain once from the same starting weights with the remedy and keep
        whichever validates better. Writes one row to FIT_LOG either way."""
        row = {"model": name or type(model).__name__, "task": task, "verdict": fit0["verdict"], "train": fit0["train"],
               "val": fit0["val"], "gap": fit0["gap"], "best epoch": fit0["best epoch"], "epochs run": fit0["epochs run"],
               "remedy": "", "val after remedy": float("nan"), "verdict after remedy": "", "kept": "first run"}
        if init is not None and fit0["verdict"] in ("overfitting", "underfitting"):
            fix = "regularised" if fit0["verdict"] == "overfitting" else "longer"
            log(f"  fit check: {fit0['verdict']} (train {fit0['train']:.3f}, val {fit0['val']:.3f}); retraining once with "
                f"{REMEDY[fix]}")
            first = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(init)
            model = retrain(model, fix)
            keep = model.fit_best > best0
            row.update({"remedy": REMEDY[fix], "val after remedy": model.fit_best, "verdict after remedy": model.fit["verdict"],
                        "kept": "remedy" if keep else "first run"})
            log(f"  remedy: val {best0:.3f} -> {model.fit_best:.3f} ({model.fit['verdict']}); kept the "
                f"{'remedy' if keep else 'first run'}")
            if not keep:
                model.load_state_dict(first)
                model.fit, model.fit_best, model.history = fit0, best0, hist0
        FIT_LOG.append(row | {"history": model.history})
        return model

    def train_cls(model, ds, tr, va, n, epochs, batch_size, lr, seed, aug, drop=0.0, proto_w=0.0, select="val", log=print,
                  name="", recipe="base"):
        """recipe 'base' (checked by the fit guard), 'regularised' (MixUp/CutMix + weight EMA + weight decay 0.1: the
        remedy for overfitting) or 'longer' (1.5x epochs: the remedy for underfitting). Every epoch logs the training loss,
        the macro-F1 on up to 512 clean training images and, with a validation set, validation loss and macro-F1; the
        best validation epoch is kept and training stops after `patience` epochs without a gain."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model.to(DEVICE)
        has_val = select == "val" and va is not None and len(va) > 0
        init = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if CFG["fit_guard"] and recipe == "base" and has_val else None)
        epochs = int(round(1.5 * epochs)) if recipe == "longer" else epochs
        bs = max(2, min(batch_size, len(tr)))
        per_epoch = max(1, len(tr) // bs)
        groups = param_groups(model, lr)
        opt = torch.optim.AdamW(groups, weight_decay=0.1 if recipe == "regularised" else 0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * per_epoch,
                                                    pct_start=0.2)
        cnt = np.bincount(np.asarray(ds["y"])[tr], minlength=n).astype(np.float64)
        cw = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32, device=DEVICE)
        cw = cw / cw.mean()
        backbone, warm = warm_backbone(model, epochs)
        ema = Ema(model) if recipe == "regularised" else None
        tr_chk = np.sort(np.random.default_rng(seed + 1).permutation(tr)[:512])
        patience = CFG["patience"] or max(4, epochs // 3)
        yv = np.asarray(ds["y"])[va] if has_val else None
        best, best_state, hist, t0, since = -1.0, None, [], time.time(), 0
        for ep in range(epochs):
            for p in backbone:
                p.requires_grad_(ep >= warm)
            model.train()
            perm = rng.permutation(tr)
            tot = 0.0
            for k in range(per_epoch):
                b = batch(ds, perm[k * bs:(k + 1) * bs], aug, drop, rng)
                b, mixed = mix_batch(b, rng) if ema is not None else (b, None)
                with autocast():
                    out = model(b["rgb"], b["thermal"], b["lidar"], b["present"])
                    lg = out["logits"].float()
                    loss = F.cross_entropy(lg, b["y"], weight=cw, label_smoothing=0.1)
                    if mixed is not None:
                        loss = mixed[1] * loss + (1 - mixed[1]) * F.cross_entropy(lg, mixed[0], weight=cw, label_smoothing=0.1)
                    elif proto_w:
                        loss = loss + proto_w * proto_loss(out["emb"].float(), b["y"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # same for every model
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
                tot += loss.item()
            judge = ema.m if ema is not None else model
            ev = eval_cls(judge, ds, va, n) if has_val else None
            score = ev["macro_f1"] if ev else None
            vloss = float(-np.log(np.clip(ev["probs"][np.arange(len(va)), yv], 1e-7, 1)).mean()) if ev else None
            hist.append({"epoch": ep + 1, "train_loss": tot / per_epoch, "val_macro_f1": score, "val_loss": vloss,
                         "train_score": eval_cls(judge, ds, tr_chk, n)["macro_f1"], "val_score": score, "recipe": recipe,
                         "seconds": round(time.time() - t0, 1)})
            if score is not None:
                log(f"  epoch {ep + 1}/{epochs} loss {tot / per_epoch:.3f} train macro-F1 {hist[-1]['train_score']:.3f} "
                    f"val macro-F1 {score:.3f} val loss {vloss:.3f} ({time.time() - t0:.0f}s)")
                if score > best:
                    best, best_state, since = score, {k: v.detach().cpu().clone() for k, v in judge.state_dict().items()}, 0
                else:
                    since += 1
                    if since >= patience and warm + 2 <= ep + 1 < epochs:
                        log(f"  early stop: no validation gain for {patience} epochs")
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        elif ema is not None:
            model.load_state_dict(ema.m.state_dict())
        model.history, model.fit, model.fit_best = hist, fit_check(hist, "cls"), best
        if recipe == "base":
            model = guard(model, model.fit, best, hist, init,
                          lambda m, fix: train_cls(m, ds, tr, va, n, epochs, batch_size, lr, seed, aug, drop, proto_w, select,
                                                   log, name, fix), name, "classification", log)
        return model.eval()

    def dice_loss(logits, target):
        p = logits.float().softmax(1)[:, 1]
        t = (target == 1).float()
        return 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)

    @torch.no_grad()
    def eval_seg(model, ds, idx, keep=False, bs=4):
        """Full tiles (padded to a multiple of 32). Returns IoU / F1 / accuracy for class 1 and per-tile numbers."""
        import torch.nn.functional as tf
        model.eval()
        tp = fp = fn = tn = 0
        per, preds, probs = [], {}, {}
        for i0 in range(0, len(idx), bs):
            ii = idx[i0:i0 + bs]
            b = batch(ds, ii)
            H, W = b["rgb"].shape[-2:]
            ph, pw = (-H) % 32, (-W) % 32
            rgb = tf.pad(b["rgb"], (0, pw, 0, ph), mode="reflect")
            th = tf.pad(b["thermal"], (0, pw // 4, 0, ph // 4))
            li = tf.pad(b["lidar"], (0, pw // 4, 0, ph // 4))
            with autocast():
                out = model(rgb, th, li, b["present"])
            prob = out["logits"].float().softmax(1)[:, 1, :H, :W]
            pred = prob > 0.5
            t = b["mask"] == 1
            for k, i in enumerate(ii):
                a, bb, c = int((pred[k] & t[k]).sum()), int((pred[k] & ~t[k]).sum()), int((~pred[k] & t[k]).sum())
                per.append({"i": int(i), "tp": a, "fp": bb, "fn": c, "true_frac": float(t[k].float().mean()),
                            "pred_frac": float(pred[k].float().mean())})
                if keep:
                    preds[int(i)] = pred[k].cpu().numpy()
                    probs[int(i)] = prob[k].cpu().numpy().astype(np.float16)
            tp += int((pred & t).sum())
            fp += int((pred & ~t).sum())
            fn += int((~pred & t).sum())
            tn += int((~pred & ~t).sum())
        return {"iou": tp / max(tp + fp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                "acc": (tp + tn) / max(tp + tn + fp + fn, 1), "per_tile": per, "pred": preds, "prob": probs}

    def train_seg(model, ds, tr, va, epochs, batch_size, lr, seed, crop, log=print, warmup=True, enc_mult=0.1, name="",
                  recipe="base"):
        """recipe 'base' (checked by the fit guard), 'regularised' (CutMix copy-paste of tile boxes with their masks +
        weight EMA + weight decay 1e-2), 'longer' (1.5x epochs) or 'plain' (no guard, no early stop: part P's fixed
        fine-tuning budgets). Every epoch logs the IoU on up to 16 clean training tiles next to the validation IoU."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model.to(DEVICE)
        init = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if CFG["fit_guard"] and recipe == "base" and len(va) else None)
        epochs = int(round(1.5 * epochs)) if recipe == "longer" else epochs
        bs = max(2, min(batch_size, len(tr)))
        per_epoch = max(1, (2 * len(tr)) // bs)                 # two random crops per tile per epoch
        groups = param_groups(model, lr, enc_mult)
        opt = torch.optim.AdamW(groups, weight_decay=1e-2 if recipe == "regularised" else 1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * per_epoch,
                                                    pct_start=0.2)
        pos = float(np.mean(ds["meta"].weedy_frac.to_numpy()[tr]))
        cw = torch.tensor([1.0, min(4.0, ((1 - pos) / max(pos, 1e-3)) ** 0.5)], device=DEVICE)
        backbone, warm = warm_backbone(model, epochs) if warmup else ([], 0)
        ema = Ema(model) if recipe == "regularised" else None
        tr_chk = np.sort(np.random.default_rng(seed + 1).permutation(tr)[:16])
        patience = 10 ** 9 if recipe == "plain" else (CFG["patience"] or max(4, epochs // 3))
        best, best_state, hist, t0, since = -1.0, None, [], time.time(), 0
        for ep in range(epochs):
            for p in backbone:
                p.requires_grad_(ep >= warm)
            model.train()
            order = np.concatenate([rng.permutation(tr), rng.permutation(tr)])
            tot = 0.0
            for k in range(per_epoch):
                b = batch(ds, order[k * bs:(k + 1) * bs], "aerial", 0.0, rng, crop)
                b = mix_batch(b, rng, seg=True)[0] if ema is not None else b
                with autocast():
                    out = model(b["rgb"], b["thermal"], b["lidar"], b["present"])
                    lg = out["logits"].float()
                    loss = F.cross_entropy(lg, b["mask"], weight=cw) + dice_loss(lg, b["mask"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # same for every model
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
                tot += loss.item()
            judge = ema.m if ema is not None else model
            iou = eval_seg(judge, ds, va)["iou"] if len(va) else float("nan")
            tri = eval_seg(judge, ds, tr_chk)["iou"] if recipe != "plain" else None
            hist.append({"epoch": ep + 1, "train_loss": tot / per_epoch, "val_iou": iou, "train_score": tri,
                         "val_score": iou if len(va) else None, "recipe": recipe, "seconds": round(time.time() - t0, 1)})
            log(f"  epoch {ep + 1}/{epochs} loss {tot / per_epoch:.3f} " + (f"train IoU {tri:.3f} " if tri is not None else "")
                + f"val IoU {iou:.3f} ({time.time() - t0:.0f}s)")
            if iou > best or best_state is None:
                best, best_state, since = iou, {k: v.detach().cpu().clone() for k, v in judge.state_dict().items()}, 0
            else:
                since += 1
                if since >= patience and warm + 2 <= ep + 1 < epochs:
                    log(f"  early stop: no validation gain for {patience} epochs")
                    break
        model.load_state_dict(best_state)
        model.history, model.fit_best = hist, best
        model.fit = fit_check(hist, "seg") if recipe != "plain" else {"verdict": "not checked (fixed budget)"}
        if recipe == "base":
            model = guard(model, model.fit, best, hist, init,
                          lambda m, fix: train_seg(m, ds, tr, va, epochs, batch_size, lr, seed, crop, log, warmup, enc_mult,
                                                   name, fix), name, "segmentation", log)
        return model.eval()

    @torch.no_grad()
    def latency_ms(model, ds, i=0, runs=20, present=None):
        """Batch-1 forward time on the device (network only)."""
        model.eval()
        b = batch(ds, [i])
        pr = b["present"] if present is None else torch.tensor([present], device=DEVICE, dtype=torch.float32)

        def run():
            with autocast():
                model(b["rgb"], b["thermal"], b["lidar"], pr)
        for _w in range(3):
            run()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _r in range(runs):
            run()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / runs * 1000

    def n_params(m):
        return sum(p.numel() for p in m.parameters()) / 1e6

    def free(*models):
        for m in models:
            del m
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return (FIT_LOG, SlabNet, SmallEnc, ThermalCls, TimmCls, autocast, batch, bootstrap_ci, cls_metrics, dice_loss, eval_cls,
            eval_seg, free, latency_ms, n_params, train_cls, train_seg)


@app.cell
def _(ADIR, CFG, FAMILY, INK2, SRC_BLAST, SURF, SlabNet, ThermalCls, TimmCls, bar_panel, cls_metrics, eval_cls, free,
      latency_ms, mo, n_params, np, pd, plt, style, time, traceback, train_cls):
    # ================================ A · real drone RGB + thermal: traditional vs proposed, ablations ================
    def run_a():
        ds = SRC_BLAST
        meta, classes = ds["meta"], ds["info"]["classes"]
        n = len(classes)
        tr, te = np.flatnonzero(meta.split == "train"), np.flatnonzero(meta.split == "test")
        enc = CFG["encoder"]
        effb0 = "efficientnet_b0.ra_in1k"
        # Kept: the methods that changed the answer in the 30 Sep molab run (5 seeds). Removed because they moved
        # macro-F1 by less than the seed-to-seed spread (0.038): no gate 0.897, no sensor dropout 0.895, no prototype
        # loss 0.887, ImageNet instead of DINOv3 0.879 (P1 0.892). Removed after the 6 Oct run: the frozen encoder (0.825 on
        # 30 Sep, 0.832 on 6 Oct; fine-tuning clearly matters, nothing more to learn from rerunning it).
        V = [("T1 CNN · EfficientNet-B0", "traditional", "RGB", lambda: TimmCls(effb0, n), {}),
             ("T-thermal · small CNN", "traditional", "thermal", lambda: ThermalCls(n), {}),
             ("T4 early fusion · EfficientNet-B0", "traditional", "RGB+thermal", lambda: TimmCls(effb0, n, ("rgb", "thermal")), {}),
             ("P1 SCOUT-Fusion", "proposed", "RGB+thermal", lambda: SlabNet(n, "cls", enc), dict(drop=0.3, proto_w=0.2))]
        V = [v for v in V if not CFG["a_only"] or any(v[0].startswith(p) for p in CFG["a_only"])]
        rows, logs, probs, cost = [], [], {}, {}
        for seed in range(CFG["a_seeds"]):
            for name, fam, sens, make, kw in V:
                t0 = time.time()
                m = train_cls(make(), ds, tr, None, n, CFG["a_epochs"], CFG["a_batch"], CFG["a_lr"], CFG["seed"] + seed,
                              "aerial", select="last", name=f"A · {name} · seed {seed}", **kw)
                ev = eval_cls(m, ds, te, n)
                probs[(name, seed)] = ev["probs"]
                base = {"model": name, "family": fam, "sensors": sens, "seed": seed, "train_s": round(time.time() - t0, 1)}
                rows.append(base | {"condition": "all sensors"} | {k: ev[k] for k in ("accuracy", "macro_f1", "recall")})
                if name.startswith(("T4", "P1")):
                    ev0 = eval_cls(m, ds, te, n, present_mask=(1, 0, 1))
                    rows.append(base | {"condition": "thermal missing"} | {k: ev0[k] for k in ("accuracy", "macro_f1", "recall")})
                logs += [{"model": name, "seed": seed} | h for h in m.history]
                if seed == 0:
                    cost[name] = {"params_M": n_params(m), "ms_per_plot": latency_ms(m, ds, int(te[0]))}
                print(f"A seed {seed} · {name}: test acc {ev['accuracy']:.3f}, macro-F1 {ev['macro_f1']:.3f}")
                free(m)
            k1, k2 = ("T1 CNN · EfficientNet-B0", seed), ("T-thermal · small CNN", seed)
            if k1 in probs and k2 in probs:                    # classic late fusion: average the two CNNs' probabilities
                evl = cls_metrics(np.asarray(ds["y"])[te], (0.5 * (probs[k1] + probs[k2])).argmax(1), n)
                rows.append({"model": "T-late fusion · average of T1 + T-thermal", "family": "traditional",
                             "sensors": "RGB+thermal", "seed": seed, "train_s": 0, "condition": "all sensors"}
                            | {k: evl[k] for k in ("accuracy", "macro_f1", "recall")})
        R = pd.DataFrame(rows)
        R["recall_" + classes[-1]] = R.recall.map(lambda r: r[-1])
        agg = (R.groupby(["model", "family", "sensors", "condition"], sort=False)
                .agg(accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"), macro_f1=("macro_f1", "mean"),
                     macro_f1_sd=("macro_f1", "std"), **{f"recall_{classes[-1]}": (f"recall_{classes[-1]}", "mean")},
                     seeds=("seed", "nunique")).reset_index())
        agg["params_M"] = agg.model.map(lambda k: cost.get(k, {}).get("params_M", np.nan))
        agg["ms_per_plot"] = agg.model.map(lambda k: cost.get(k, {}).get("ms_per_plot", np.nan))
        R.drop(columns=["recall"]).to_csv(ADIR / "A_blast_rgbt_all_runs.csv", index=False)
        agg.to_csv(ADIR / "A_blast_rgbt_summary.csv", index=False)
        pd.DataFrame(logs).to_csv(ADIR / "A_training_log.csv", index=False)
        main = agg[agg.condition == "all sensors"]
        order = {"traditional": 0, "proposed": 1, "ablation": 2}
        main = main.sort_values(["family"], key=lambda s: s.map(order), kind="stable")
        rob = agg[agg.model.str.startswith(("T4", "P1 SCOUT"))]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
        fig.patch.set_facecolor(SURF)
        seeds = CFG["a_seeds"]
        bar_panel(ax[0], main.model.tolist(), main.macro_f1.tolist(), main.macro_f1_sd.fillna(0).tolist(), main.family.tolist(),
                  f"macro-F1 on the authors' test plots (mean ± sd, {seeds} seed{'s' if seeds != 1 else ''})",
                  "A · traditional vs proposed")
        from matplotlib.patches import Patch
        models = [("T4 early fusion · EfficientNet-B0", "traditional"), ("P1 SCOUT-Fusion", "proposed")]
        xx = np.arange(len(models))
        for j, (cond, hatch, alpha) in enumerate([("all sensors", None, 1.0), ("thermal missing", "////", 0.45)]):
            for x_, (m_, fam) in zip(xx, models):
                v = float(rob[(rob.model == m_) & (rob.condition == cond)].macro_f1.mean())
                xb = x_ + (j - 0.5) * 0.36
                ax[1].bar(xb, v, width=0.34, color=FAMILY[fam], alpha=alpha, hatch=hatch, edgecolor=FAMILY[fam], lw=0)
                ax[1].text(xb, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color=INK2)
        ax[1].set_xticks(xx, ["T4 early fusion", "P1 SCOUT-Fusion"], fontsize=8)
        ax[1].set_ylim(0, 1.05)
        ax[1].set_ylabel("macro-F1", fontsize=8)
        ax[1].set_title("thermal camera off at test time", fontsize=9, loc="left")
        ax[1].legend(handles=[Patch(facecolor="#898781", label="all sensors"),
                              Patch(facecolor="#898781", alpha=0.45, hatch="////", label="thermal off")],
                     fontsize=7, frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
        style(ax[1], grid="y")
        fig.tight_layout()
        fig.savefig(ADIR / "A_blast_rgbt.png", dpi=150)
        return {"runs": R, "summary": agg, "fig": fig, "n": {"train": len(tr), "test": len(te)}}

    try:
        EXP_A = run_a() if (SRC_BLAST is not None and "A" in CFG["parts"]) else None
    except Exception:
        traceback.print_exc()
        EXP_A = None
    if EXP_A:
        _s = EXP_A["summary"]
        _out = mo.vstack([mo.md(f"## A · Real drone RGB + thermal: rice blast grade ({EXP_A['n']['train']} training plots, "
                                f"{EXP_A['n']['test']} test plots, authors' split)"),
                          EXP_A["fig"], mo.ui.table(_s.round(3), selection=None, page_size=20),
                          mo.md("Macro-F1 weighs the three grades equally (DL3 is rare: 52 of 530 plots). "
                                "*Thermal missing* switches the thermal layer off for the same trained model: T4 gets zeros, "
                                "P1 turns the branch off.")])
    else:
        _out = mo.md("## A · skipped (source 1 missing or the run failed; see the log above)")
    _out
    return (EXP_A,)


@app.cell
def _(ADIR, CFG, DEVICE, INK, INK2, PD_CLASSES, SEQ_BLUE, SRC_PADDY, SURF, SlabNet, TimmCls, autocast, bar_panel, batch,
      bootstrap_ci, cls_metrics, eval_cls, free, latency_ms, mo, n_params, np, pd, plt, time, timm, torch, traceback,
      train_cls):
    # ================================ B · Paddy Doctor: traditional vs proposed on 8 diseases, ablations ============
    def run_b():
        ds0 = SRC_PADDY
        meta = ds0["meta"]
        base = [c for c in PD_CLASSES if c not in CFG["b_novel"]]
        lut = np.full(len(PD_CLASSES), -1)
        for k, c in enumerate(base):
            lut[PD_CLASSES.index(c)] = k
        y8 = lut[np.asarray(ds0["y"])]
        ds8 = dict(ds0, y=y8)                                 # same slabs, 8-class labels (novel diseases = -1)
        is_base = y8 >= 0
        sp = meta.split.to_numpy()
        tr, va, te = (np.flatnonzero(is_base & (sp == s)) for s in ("train", "val", "test"))
        n = len(base)
        enc = CFG["encoder"]
        # Kept: the classic CNN and P1. YOLO26-cls was removed after the 6 Oct run (0.974 against EfficientNet's 0.975, and
        # 0.270 against 0.266 on the Odisha photos: the same model twice). Removed after the 30 Sep molab run because they changed
        # nothing or repeated another part: no prototype loss 0.967, ImageNet encoder 0.958 (P1 0.972), the frozen
        # encoder and the frozen linear probe (part A already shows a frozen encoder falls short), the 10-class rerun.
        V = [("T1 CNN · EfficientNet-B0", "traditional", lambda: TimmCls("efficientnet_b0.ra_in1k", n), {}),
             ("P1 SCOUT-Fusion", "proposed", lambda: SlabNet(n, "cls", enc), dict(proto_w=0.2))]
        V = [v for v in V if not CFG["b_only"] or any(v[0].startswith(p) for p in CFG["b_only"])]
        rng = np.random.default_rng(CFG["seed"])
        tr_sub = np.sort(rng.permutation(tr)[:2000])         # training photos, to measure the train-vs-test gap
        rows, logs, keep, preds = [], [], {}, {}
        for name, fam, make, kw in V:
            print(f"B · training {name}")
            t0 = time.time()
            m = train_cls(make(), ds8, tr, va, n, CFG["b_epochs"], CFG["b_batch"], CFG["b_lr"], CFG["seed"], "ground",
                          name=f"B · {name}", **kw)
            ev = eval_cls(m, ds8, te, n)
            ev_tr = eval_cls(m, ds8, tr_sub, n)
            lo, hi = bootstrap_ci(y8[te], ev["pred"])
            rows.append({"model": name, "family": fam, "accuracy": ev["accuracy"], "acc_ci_low": lo, "acc_ci_high": hi,
                         "macro_f1": ev["macro_f1"], "train accuracy": ev_tr["accuracy"],
                         "best val macro-F1": max((h["val_macro_f1"] or 0) for h in m.history),
                         "params_M": n_params(m), "ms_per_photo": latency_ms(m, ds8, int(te[0])),
                         "train_s": round(time.time() - t0, 1)} | {f"F1 {c}": f for c, f in zip(base, ev["f1"])})
            preds[name] = ev["pred"]
            logs += [{"model": name} | h for h in m.history]
            keep[name] = m.cpu()
        R = pd.DataFrame(rows)
        R.to_csv(ADIR / "B_paddy_doctor_8class.csv", index=False)
        pd.DataFrame(logs).to_csv(ADIR / "B_training_log.csv", index=False)
        cm = np.zeros((n, n), np.int64)
        np.add.at(cm, (y8[te], preds.get("P1 SCOUT-Fusion", preds[next(iter(preds))])), 1)
        pd.DataFrame(cm, index=base, columns=base).to_csv(ADIR / "B_confusion_P1.csv")
        return {"table": R, "cm": cm, "base": base, "split": {"train": len(tr), "val": len(va), "test": len(te)},
                "models": keep, "preds": preds, "idx": {"train": tr, "val": va, "test": te}, "y8": y8, "ds8": ds8}

    try:
        EXP_B = run_b() if (SRC_PADDY is not None and "B" in CFG["parts"]) else None
    except Exception:
        traceback.print_exc()
        EXP_B = None

    def b_figure():
        from matplotlib.colors import LinearSegmentedColormap
        R = EXP_B["table"].copy()
        order = {"traditional": 0, "proposed": 1, "ablation": 2}
        R = R.sort_values("family", key=lambda s: s.map(order), kind="stable")
        err = ((R.acc_ci_high - R.acc_ci_low) / 2).tolist()
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
        fig.patch.set_facecolor(SURF)
        lo = max(0.0, float(R.accuracy.min()) - 0.1)
        bar_panel(ax[0], R.model.tolist(), R.accuracy.tolist(), err, R.family.tolist(),
                  "accuracy on held-out photos (95% bootstrap interval)", "B · 8 diseases, traditional vs proposed", (lo, 1.0))
        cm = EXP_B["cm"].astype(float)
        rec = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax[1].imshow(rec, cmap=LinearSegmentedColormap.from_list("seq", SEQ_BLUE), vmin=0, vmax=1)
        for i in range(len(rec)):
            for j in range(len(rec)):
                if cm[i, j]:
                    ax[1].text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6.5, color="white" if rec[i, j] > 0.6 else INK)
        names = [c.replace("_", " ").replace("bacterial", "bact.") for c in EXP_B["base"]]
        ax[1].set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7, color=INK2)
        ax[1].set_yticks(range(len(names)), names, fontsize=7, color=INK2)
        ax[1].set_xlabel("predicted", fontsize=8, color=INK2)
        ax[1].set_ylabel("true", fontsize=8, color=INK2)
        ax[1].set_title("P1 confusion matrix (counts; shade = recall)", fontsize=9, loc="left", color=INK)
        fig.tight_layout()
        fig.savefig(ADIR / "B_paddy_doctor.png", dpi=150)
        return fig

    if EXP_B:
        _out = mo.vstack([mo.md(f"## B · Paddy Doctor field photos: 8 diseases (train {EXP_B['split']['train']}, val "
                                f"{EXP_B['split']['val']}, test {EXP_B['split']['test']}; near-duplicates never split)"),
                          b_figure(), mo.ui.table(EXP_B["table"].round(4), selection=None),
                          mo.md(f"The 8-class models never see {', '.join(CFG['b_novel'])}: those two are the few-shot test "
                                "below. *Train accuracy* is measured on 2,000 training photos; part G explains what the "
                                "high scores mean.")])
    else:
        _out = mo.md("## B · skipped (source 3 missing or the run failed; see the log above)")
    _out
    return (EXP_B,)


@app.cell
def _(ADIR, CFG, DEVICE, EXP_B, F, INK2, PD_CLASSES, SERIES, SMOKE, SURF, autocast, batch, free, mo, np, pd, plt,
      style, timm, torch, traceback):
    # ================================ B · few-shot: add 2 unseen diseases from K photos, no retraining ================
    @torch.no_grad()
    def embed(kind, obj, ds, idx):
        out = []
        if kind == "frozen":
            m = timm.create_model(obj, pretrained=True, num_classes=0).to(DEVICE).eval()
            cfg = getattr(m, "pretrained_cfg", None) or {}
            mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=DEVICE).view(1, 3, 1, 1)
            std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=DEVICE).view(1, 3, 1, 1)
            im_mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
            im_std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
        else:
            m = obj.to(DEVICE).eval()
        for i in range(0, len(idx), 128):
            b = batch(ds, idx[i:i + 128])
            with autocast():
                if kind == "frozen":
                    f = m((b["rgb"] * im_std + im_mean - mean) / std)
                else:
                    f = m(b["rgb"], b["thermal"], b["lidar"], b["present"])["emb"]
            out.append(F.normalize(f.float(), dim=1).cpu().numpy())
        if kind == "frozen":
            free(m)
        else:
            obj.cpu()
        return np.concatenate(out)

    def episodes(bv, by, nv, ny, tv, ty, k, n_ep, seed=0):
        """Generalised few-shot: prototypes of the known diseases (training photos) + prototypes of the 2 new ones from
        K photos; queries = 15 new-disease photos per class + 60 known-disease test photos, all against all prototypes."""
        rng = np.random.default_rng(seed)
        protos = {c: bv[by == c].mean(0) for c in np.unique(by)}
        acc_n, acc_b = [], []
        for _e in range(n_ep):
            P = dict(protos)
            qv, qy = [], []
            for c in np.unique(ny):
                ids = rng.permutation(np.flatnonzero(ny == c))
                P[c] = nv[ids[:k]].mean(0)
                qv.append(nv[ids[k:k + 15]])
                qy += [c] * len(ids[k:k + 15])
            keys = np.array(sorted(P))
            M = np.stack([P[c] / np.linalg.norm(P[c]) for c in keys])
            acc_n.append(np.mean(keys[(np.concatenate(qv) @ M.T).argmax(1)] == np.array(qy)))
            bi = rng.choice(len(ty), min(60, len(ty)), replace=False)
            acc_b.append(np.mean(keys[(tv[bi] @ M.T).argmax(1)] == ty[bi]))
        a_n, a_b = np.array(acc_n), np.array(acc_b)
        hm = 2 * a_n.mean() * a_b.mean() / max(a_n.mean() + a_b.mean(), 1e-9)
        return a_n.mean(), 1.96 * a_n.std() / np.sqrt(n_ep), a_b.mean(), hm

    def run_fewshot():
        ds, y8 = EXP_B["ds8"], EXP_B["y8"]
        tr, te = EXP_B["idx"]["train"], EXP_B["idx"]["test"]
        # ds["y"] holds the 8-class labels (the new diseases are -1), so the new diseases are found by name. Up to the
        # 6 Oct run this used the 10-class numbers on the 8-class labels and picked blast + normal photos instead (both
        # trained on), which gave the false 0.99. Keys start at 100 so a new prototype never replaces a known one.
        names = ds["meta"].label.to_numpy()
        nov = np.flatnonzero(np.isin(names, CFG["b_novel"]))
        ny = np.array([100 + CFG["b_novel"].index(c) for c in names[nov]])
        assert len(np.unique(ny)) == len(CFG["b_novel"]) and not np.isin(nov, np.concatenate([tr, te])).any()
        # Kept: the frozen foundation encoder (DINOv3 ConvNeXt-T) and the two trained models. Removed after the 30 Sep
        # run: frozen EfficientNet, DINOv3 ViT-S and the satellite ViT-L (all 0.21-0.28, the same story as ConvNeXt-T)
        # and P1 without the prototype loss (0.989 vs 0.992).
        feats = [("DINOv3 ConvNeXt-T (frozen)", "frozen", "convnext_tiny.dinov3_lvd1689m")]
        mods = EXP_B["models"]
        feats += [(f"{k} (trained on 8 diseases)", "model", mods[k]) for k in ("T1 CNN · EfficientNet-B0", "P1 SCOUT-Fusion")
                  if k in mods]
        rows = []
        for label, kind, obj in feats:
            try:
                bv, tv, nv = embed(kind, obj, ds, tr), embed(kind, obj, ds, te), embed(kind, obj, ds, nov)
            except Exception as e:                            # e.g. a failed download: skip this row, keep going
                print(f"few-shot: skipped {label}: {e!r}"[:300])
                continue
            for k in CFG["shots"]:
                an, ci, ab, hm = episodes(bv, y8[tr], nv, ny, tv, y8[te], k, CFG["episodes"])
                rows.append({"features": label, "trained on rice": kind == "model", "K": k, "new-disease accuracy": an,
                             "± 95% CI": ci, "known-disease accuracy": ab, "harmonic mean": hm})
            print(f"few-shot · {label} done")
        FS = pd.DataFrame(rows)
        FS.to_csv(ADIR / "B_fewshot.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 3.8))
        fig.patch.set_facecolor(SURF)
        for j, (lab, g) in enumerate(FS.groupby("features", sort=False)):
            ax.plot(g.K, g["new-disease accuracy"], marker="o", ms=6, lw=2, color=SERIES[j % len(SERIES)], label=lab)
        ax.set_xticks(CFG["shots"])
        ax.set_xlabel("photos of each new disease (K)", fontsize=8)
        ax.set_ylabel("accuracy on the 2 new diseases", fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.set_title("B · few-shot: adding " + " and ".join(c.replace("_", " ") for c in CFG["b_novel"]), fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
        style(ax, grid="y")
        fig.tight_layout()
        fig.savefig(ADIR / "B_fewshot.png", dpi=150)
        return {"table": FS, "fig": fig, "n_novel": len(nov)}

    try:
        FEWSHOT_B = run_fewshot() if (EXP_B and "F" in CFG["parts"]) else None
    except Exception:
        traceback.print_exc()
        FEWSHOT_B = None
    (mo.vstack([mo.md(f"### B · few-shot: {FEWSHOT_B['n_novel']} photos of 2 diseases the models never saw"), FEWSHOT_B["fig"],
                mo.ui.table(FEWSHOT_B["table"].round(3), selection=None, page_size=30),
                mo.md("Known-disease accuracy is measured against the same enlarged set of prototypes, so the harmonic mean "
                      "shows whether adding the new diseases hurts the old ones. Frozen rows never saw a rice photo.")])
     if FEWSHOT_B else mo.md("Few-shot skipped (see the log above)."))
    return (FEWSHOT_B,)


@app.cell
def _(ADIR, CFG, FAMILY, GRID, INK2, OUT_DIR, SRC_WEEDY, SURF, SlabNet, ThreadPoolExecutor, eval_seg, free, json,
      latency_ms, math, mo, n_params, ndi, np, pd, plt, style, time, traceback, train_seg):
    # ================================ C · pipeline on real drone tiles: segment -> outline -> GPS map ================
    def local_en(meta):
        """GPS -> metres east / north of the mean position (flat-earth; fine over a few km)."""
        lat0 = float(meta.lat.mean())
        return ((meta.lon.to_numpy() - float(meta.lon.mean())) * 111320 * math.cos(math.radians(lat0)),
                (meta.lat.to_numpy() - lat0) * 110574)

    def frame_features(ds, idx):
        import cv2

        def one(i):
            g = cv2.cvtColor(np.ascontiguousarray(np.asarray(ds["rgb"][i]).transpose(1, 2, 0)), cv2.COLOR_RGB2GRAY)
            kp, des = cv2.ORB_create(nfeatures=4000, fastThreshold=10).detectAndCompute(g, None)
            return i, (np.float32([k.pt for k in kp]), des)
        with ThreadPoolExecutor(8) as pool:
            return dict(pool.map(one, idx))

    def match_frames(fa, fb):
        """Similarity transform taking points of frame a to frame b (ORB + RANSAC), or None. Repeating rows of rice
        produce false matches, so only scale ~1 (same altitude) and rotation ~0 or ~180 deg (same or reversed line)
        are kept."""
        import cv2
        (pa, da), (pb, db) = fa, fb
        if da is None or db is None or len(pa) < 50 or len(pb) < 50:
            return None
        good = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
                if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        if len(good) < 30:
            return None
        M, inl = cv2.estimateAffinePartial2D(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]],
                                             method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=5000, confidence=0.999)
        if M is None:
            return None
        s_, rot = math.hypot(M[0, 0], M[1, 0]), math.degrees(math.atan2(M[1, 0], M[0, 0]))
        if int(inl.sum()) < 40 or not 0.94 <= s_ <= 1.06 or 10 < abs(rot) < 170:
            return None
        return M, int(inl.sum())

    def estimate_poses(ds):
        """Heading of every frame and ground scale of every flight, from overlapping frames (the release has neither).
        Where frame B's centre lands inside frame A, compared with the GPS step from A to B, gives A's heading (image up,
        clockwise from north) and metres per pixel. Frames without a good match take the heading of the nearest frame
        number of the same flight line; failing that they stay north-up and are flagged."""
        import cmath
        import cv2
        meta = ds["meta"]
        H, W = ds["rgb"].shape[-2:]
        E, N = local_en(meta)
        dates, alt = meta.date.astype(str).to_numpy(), meta.alt_m.to_numpy()
        frame = pd.to_numeric(meta.file.astype(str).str.extract(r"_(\d{4})_lat_")[0], errors="coerce").to_numpy()
        cand = set()
        for d in np.unique(dates):
            ii = np.flatnonzero(dates == d)
            for a_ in ii:
                dist = np.hypot(E[ii] - E[a_], N[ii] - N[a_])
                near = [b_ for b_, dd in zip(ii[np.argsort(dist)], np.sort(dist)) if 2.5 <= dd <= CFG["c_pose_max_m"]]
                cand |= {(min(a_, b_), max(a_, b_)) for b_ in near[:CFG["c_pose_neighbours"]]}
        feats = frame_features(ds, sorted({i for pr in cand for i in pr}))
        with ThreadPoolExecutor(8) as pool:
            res = list(pool.map(lambda pr: (pr, match_frames(feats[pr[0]], feats[pr[1]])), sorted(cand)))
        est, pairs = {}, []
        for (a_, b_), r in res:
            if r is None:
                continue
            M, ni = r
            for i, j, T in ((a_, b_, M), (b_, a_, cv2.invertAffineTransform(M))):
                c = cv2.invertAffineTransform(T) @ np.array([W / 2, H / 2, 1.0])     # frame j's centre inside frame i
                w = complex(c[0] - W / 2, -(c[1] - H / 2))
                dd = complex(E[j] - E[i], N[j] - N[i])
                if abs(w) < 1:
                    continue
                psi = (cmath.phase(w) - cmath.phase(dd)) % (2 * math.pi)
                est.setdefault(i, []).append((j, psi))
                pairs.append({"i": i, "j": j, "M": T, "inliers": ni, "psi": psi, "date": dates[i],
                              "m_per_px_per_m": abs(dd) / abs(w) / ((alt[i] + alt[j]) / 2)})
        P = pd.DataFrame(pairs, columns=["i", "j", "M", "inliers", "psi", "date", "m_per_px_per_m"])
        k_old = 2 * math.tan(math.radians(CFG["c_hfov"] / 2)) / W              # the earlier lens assumption
        k = {d: (float(P[P.date == d].m_per_px_per_m.median()) if (P.date == d).sum() >= 4 else k_old)
             for d in np.unique(dates)}
        psi = np.full(len(meta), np.nan)
        src = np.array(["north-up (no overlapping match)"] * len(meta), dtype=object)
        for i, v in est.items():
            psi[i] = cmath.phase(sum(cmath.exp(1j * t) for _j, t in v)) % (2 * math.pi)
            src[i] = "image matching"
        for d in np.unique(dates):
            ii = np.flatnonzero(dates == d)
            have = ii[~np.isnan(psi[ii]) & ~np.isnan(frame[ii])]
            for i in ii[np.isnan(psi[ii])]:
                if len(have) and not np.isnan(frame[i]):
                    j = have[np.argmin(np.abs(frame[have] - frame[i]))]
                    if abs(frame[j] - frame[i]) <= 3:
                        psi[i], src[i] = psi[j], "neighbouring frame"
        return {"psi": psi, "source": src, "k": k, "k_old": k_old, "pairs": P, "est": est, "E": E, "N": N}

    def geotag_consistency(ds, poses):
        """The same ground point seen in two overlapping frames should get the same coordinates. Distance between its two
        geotags, with the old assumptions (north-up, 61.2 deg lens) and with the measured heading and scale. Each frame's
        heading comes from its other neighbours (the pair being scored is left out). Ground scale two ways: fitted on the
        same flight (training: the scored pair helped to fit it) and fitted on the other flights only (test: as for a new
        flight, where the scale is known from earlier flights before the drone takes off)."""
        import cmath
        meta, P = ds["meta"], poses["pairs"]
        H, W = ds["rgb"].shape[-2:]
        E, N, alt = poses["E"], poses["N"], meta.alt_m.to_numpy()
        gx, gy = np.meshgrid(np.linspace(0.08 * W, 0.92 * W, 6), np.linspace(0.08 * H, 0.92 * H, 5))
        pts = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]
        k_other = {d: (float(P[P.date != d].m_per_px_per_m.median()) if (P.date != d).sum() >= 4 else poses["k_old"])
                   for d in poses["k"]}

        def head(i, skip):
            v = [cmath.exp(1j * t) for j, t in poses["est"].get(i, []) if j != skip]
            return cmath.phase(sum(v)) if v else None

        def en(i, u, v, psi, gsd):
            z = gsd * cmath.exp(-1j * psi) * complex(u - W / 2, -(v - H / 2))
            return E[i] + z.real, N[i] + z.imag
        rows = []
        for r in P[P.i < P.j].itertuples():
            pb = pts @ r.M.T
            ok = (pb[:, 0] >= 0) & (pb[:, 0] < W) & (pb[:, 1] >= 0) & (pb[:, 1] < H)
            hi, hj = head(r.i, r.j), head(r.j, r.i)
            dj = str(meta.date.iloc[r.j])
            ki, kj = poses["k"][r.date], poses["k"][dj]
            for (u, v), (ub, vb) in zip(pts[ok, :2], pb[ok]):
                old = math.dist(en(r.i, u, v, 0.0, poses["k_old"] * alt[r.i]),
                                en(r.j, ub, vb, 0.0, poses["k_old"] * alt[r.j]))
                both = hi is not None and hj is not None
                new = math.dist(en(r.i, u, v, hi, ki * alt[r.i]), en(r.j, ub, vb, hj, kj * alt[r.j])) if both else np.nan
                test = (math.dist(en(r.i, u, v, hi, k_other[r.date] * alt[r.i]), en(r.j, ub, vb, hj, k_other[dj] * alt[r.j]))
                        if both else np.nan)
                rows.append({"date": r.date, "old_m": old, "new_m": new, "test_m": test})
        return pd.DataFrame(rows, columns=["date", "old_m", "new_m", "test_m"])

    def sat_tiles(lat_min, lat_max, lon_min, lon_max, max_tiles=4, zoom_max=19):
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

    def to_merc(lon, lat):
        R0 = 6378137.0
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        return R0 * np.radians(lon), R0 * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))

    def satellite_map(feats, tiles_, W, H, all_ll):
        """Where the tags land, over satellite imagery: the whole survey with the test tiles (first panel), then each
        flight's test tiles (white footprints) and the weedy-rice patches P1 found (orange). tiles_: one dict per test
        tile with date, lat, lon (frame centre), psi (heading) and gsd. all_ll: (lon, lat) of every frame."""
        import cmath
        T = pd.DataFrame(tiles_)

        def corners(r):
            z = [r.gsd * cmath.exp(-1j * r.psi) * complex(u - W / 2, -(v - H / 2)) for u, v in [(0, 0), (W, 0), (W, H), (0, H), (0, 0)]]
            c = math.cos(math.radians(r.lat))
            return [r.lon + q.real / (111320 * c) for q in z], [r.lat + q.imag / 110574 for q in z]
        dates = sorted(T.date.astype(str).unique())
        fig, ax = plt.subplots(1, len(dates) + 1, figsize=(4.4 * (len(dates) + 1), 4.6), squeeze=False)
        panels = [("the survey", None, 40.0)] + [(d, d, 8.0) for d in dates]
        for a_, (title, d, pad) in zip(ax[0], panels):
            sub = T if d is None else T[T.date.astype(str) == d]
            if d is None:
                lo, la = np.asarray(all_ll[0]), np.asarray(all_ll[1])
            else:                                                   # frame on the footprints, not the centres
                cc = [corners(r) for r in sub.itertuples()]
                lo, la = np.concatenate([q[0] for q in cc]), np.concatenate([q[1] for q in cc])
            c = math.cos(math.radians(float(np.mean(la))))
            dlat, dlon = pad / 110574, pad / (111320 * c)
            t = sat_tiles(la.min() - dlat, la.max() + dlat, lo.min() - dlon, lo.max() + dlon)
            credit, ink = "no internet: no background", "#444441"
            if t is not None:
                (img, ext, credit), ink = t, "white"
                a_.imshow(img, extent=ext, interpolation="bilinear")
            if d is None:
                x, y = to_merc(*all_ll)
                a_.scatter(x, y, s=2, color=ink, alpha=0.6, lw=0, label="every frame (GPS)")
                x, y = to_merc(T.lon, T.lat)
                a_.scatter(x, y, s=6, color="#1baf7a", lw=0, label="test tiles")
                a_.legend(fontsize=6.5, loc="lower left", framealpha=0.85)
            else:
                for r in sub.itertuples():
                    x, y = to_merc(*corners(r))
                    a_.plot(x, y, color=ink, lw=0.6, alpha=0.8)
                for f_ in feats:
                    if str(f_["properties"]["date"]) == d:
                        x, y = to_merc(*np.array(f_["geometry"]["coordinates"][0]).T)
                        a_.fill(x, y, color=FAMILY["proposed"], alpha=0.7, lw=0)
            x, y = to_merc(lo, la)
            p = pad / c
            a_.set_xlim(x.min() - p, x.max() + p)
            a_.set_ylim(y.min() - p, y.max() + p)
            x0_, x1_ = a_.get_xlim()
            y0_, y1_ = a_.get_ylim()
            bar = 10 ** math.floor(math.log10(max((x1_ - x0_) * c / 3, 1)))      # a round scale bar, ground metres
            a_.plot([x0_ + 0.05 * (x1_ - x0_), x0_ + 0.05 * (x1_ - x0_) + bar / c], [y0_ + 0.93 * (y1_ - y0_)] * 2, color=ink, lw=3)
            a_.text(x0_ + 0.05 * (x1_ - x0_), y0_ + 0.90 * (y1_ - y0_), f"{bar:.0f} m", color=ink, fontsize=8, va="top", weight="bold")
            a_.set_xticks([])
            a_.set_yticks([])
            a_.set_aspect("equal")
            a_.set_title(f"{title} · {credit}", fontsize=7, loc="left")
        fig.suptitle(f"C · where the weedy-rice tags land ({float(np.mean(all_ll[1])):.4f} N, {float(np.mean(all_ll[0])):.4f} E); "
                     "test tiles in white, P1's patches in orange; north up", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(ADIR / "C_geotag_satellite.png", dpi=150)
        return fig

    def geotag(pred, prob, r, W, H, psi, gsd, how):
        """Patches of one tile -> polygons in lat/lon, rotated by the frame's heading psi (image up, clockwise from north)
        and scaled by gsd (metres per pixel), both measured from overlapping frames."""
        import cmath
        import rasterio.features as rfeat
        from pyproj import CRS, Transformer
        from shapely.geometry import shape
        tr = Transformer.from_crs(CRS.from_proj4(f"+proj=aeqd +lat_0={r.lat} +lon_0={r.lon} +datum=WGS84 +units=m +no_defs"),
                                  "EPSG:4326", always_xy=True)
        rot = gsd * cmath.exp(-1j * psi)

        def to_lonlat(xs, ys):
            z = rot * ((np.asarray(xs, float) - W / 2) - 1j * (np.asarray(ys, float) - H / 2))
            return tr.transform(np.real(z), np.imag(z))
        lab, nlab = ndi.label(pred)
        conf = ndi.mean(prob.astype(np.float32), lab, np.arange(1, nlab + 1)) if nlab else []
        feats = []
        for geom, val in rfeat.shapes(lab.astype(np.int32), mask=lab > 0):
            poly = shape(geom).simplify(1.0)
            area = poly.area * gsd * gsd
            if area < CFG["c_min_m2"] or poly.is_empty:
                continue
            rings = []
            for ring in [poly.exterior, *poly.interiors]:
                xs, ys = np.array(ring.coords).T
                lon, lat = to_lonlat(xs, ys)
                rings.append([[float(a_), float(b_)] for a_, b_ in zip(lon, lat)])
            clon, clat = to_lonlat(poly.centroid.x, poly.centroid.y)
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": rings},
                          "properties": {"problem": "weedy_rice", "tile": r.file, "date": r.date, "area_m2": round(area, 2),
                                         "confidence": round(float(conf[int(val) - 1]), 3), "lat": round(float(clat), 7),
                                         "lon": round(float(clon), 7), "heading_deg": round(math.degrees(psi), 1),
                                         "heading_from": how, "gsd_cm": round(100 * gsd, 2)}})
        return feats

    def patch_map(feats, meta, te, poses, W, H):
        """Static map of the geotagged patches: one panel per flight, metres east / north, north up. The interactive
        version over satellite imagery is geotags/weedy_rice_map.html (open it on a PC)."""
        import cmath
        dates = sorted(set(meta.date.astype(str).to_numpy()[te]))
        fig, ax = plt.subplots(1, len(dates), figsize=(3.7 * len(dates), 3.8), squeeze=False)
        fig.patch.set_facecolor(SURF)
        lat0, lon0 = float(meta.lat.mean()), float(meta.lon.mean())
        for a_, d in zip(ax[0], dates):
            ii = [int(i) for i in te if str(meta.date.iloc[int(i)]) == d]
            e0, n0 = float(np.mean(poses["E"][ii])), float(np.mean(poses["N"][ii]))      # each flight centred on itself
            for i in ii:
                psi = 0.0 if np.isnan(poses["psi"][i]) else poses["psi"][i]
                z = [poses["k"][d] * meta.alt_m.iloc[i] * cmath.exp(-1j * psi) * complex(u - W / 2, -(v - H / 2))
                     for u, v in [(0, 0), (W, 0), (W, H), (0, H), (0, 0)]]
                a_.plot([poses["E"][i] - e0 + q.real for q in z], [poses["N"][i] - n0 + q.imag for q in z], color=GRID, lw=0.7)
            for f_ in feats:
                if str(f_["properties"]["date"]) == d:
                    lon, lat = np.array(f_["geometry"]["coordinates"][0]).T
                    a_.fill((lon - lon0) * 111320 * math.cos(math.radians(lat0)) - e0, (lat - lat0) * 110574 - n0,
                            color=FAMILY["proposed"], alpha=0.65, lw=0)
            a_.set_aspect("equal")
            a_.set_title(d, fontsize=8, loc="left")
            a_.set_xlabel("m east", fontsize=7)
            style(a_, grid="both")
        ax[0, 0].set_ylabel("m north", fontsize=7)
        fig.suptitle("C · weedy-rice patches found by P1 on the test tiles (orange) inside each tile's footprint (grey)",
                     fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(ADIR / "C_patch_map.png", dpi=150)
        return fig

    def run_c():
        ds = SRC_WEEDY
        meta = ds["meta"]
        sp = meta.split.to_numpy()
        tr, va, te = (np.flatnonzero(sp == s) for s in ("train", "val", "test"))
        H, W = ds["rgb"].shape[-2:]
        variants = [("T3 CNN segmentation · ResNet-34 (ImageNet)", "traditional", CFG["encoder_classic_seg"]),
                    ("P1 SCOUT-Fusion (segmentation)", "proposed", CFG["encoder"])]
        rows, logs, models = [], [], {}
        for name, fam, enc in variants:
            print(f"C · training {name}")
            t0 = time.time()
            m = train_seg(SlabNet(2, "seg", enc), ds, tr, va, CFG["c_epochs"], CFG["c_batch"], CFG["c_lr"], CFG["seed"], CFG["c_crop"],
                          name=f"C · {name}")
            ev = eval_seg(m, ds, te, keep=True)
            per = pd.DataFrame(ev["per_tile"])
            per["date"] = meta.date.to_numpy()[per.i]
            _s = per.groupby("date")[["tp", "fp", "fn"]].sum()
            by_date = _s.tp / (_s.tp + _s.fp + _s.fn).clip(lower=1)
            rows.append({"model": name, "family": fam, "IoU weedy rice": ev["iou"], "F1 (Dice)": ev["f1"], "pixel accuracy": ev["acc"],
                         "params_M": n_params(m), "ms_per_tile": latency_ms(m, ds, int(te[0])), "train_s": round(time.time() - t0, 1)}
                        | {f"IoU {d}": v for d, v in by_date.items()})
            logs += [{"model": name} | h for h in m.history]
            models[name] = (m, ev)
        # stricter test: a flight date the models never saw (the authors' split mixes tiles of the same flights)
        dates = meta.date.astype(str).to_numpy()
        last = sorted(set(dates))[-1]
        tr_s, va_s = np.flatnonzero((dates != last) & (sp == "train")), np.flatnonzero((dates != last) & (sp == "val"))
        te_s = np.flatnonzero(dates == last)
        season = []
        if len(tr_s) >= 4 and len(va_s) and len(te_s):
            for name, fam, enc in variants:
                print(f"C · new-season test · training {name}")
                m2 = train_seg(SlabNet(2, "seg", enc), ds, tr_s, va_s, CFG["c_epochs"], CFG["c_batch"], CFG["c_lr"],
                               CFG["seed"], CFG["c_crop"], name=f"C new date · {name}")
                ev2 = eval_seg(m2, ds, te_s)
                season.append({"model": name, "family": fam, "trained on": f"{len(tr_s)} tiles flown before {last}",
                               "tested on": f"{len(te_s)} tiles flown on {last}", "IoU weedy rice": ev2["iou"],
                               "F1 (Dice)": ev2["f1"], "pixel accuracy": ev2["acc"]})
                logs += [{"model": name + " · new season"} | h for h in m2.history]
                free(m2)
        S = pd.DataFrame(season)
        S.to_csv(ADIR / "C_new_season_test.csv", index=False)
        R = pd.DataFrame(rows)
        R.to_csv(ADIR / "C_weedy_segmentation.csv", index=False)
        pd.DataFrame(logs).to_csv(ADIR / "C_training_log.csv", index=False)
        # where each tile looks: heading and ground scale measured from overlapping frames (all splits: geometry only)
        t0 = time.time()
        poses = estimate_poses(ds)
        cons = geotag_consistency(ds, poses)
        dates_all = meta.date.astype(str).to_numpy()
        geo_rows = []
        for d in sorted(set(dates_all)):
            srcs = pd.Series(poses["source"][dates_all == d]).value_counts()
            k_ = poses["k"][d]
            geo_rows.append({"flight": d, "tiles": int((dates_all == d).sum()),
                             "heading from image matching": int(srcs.get("image matching", 0)),
                             "heading from neighbouring frame": int(srcs.get("neighbouring frame", 0)),
                             "north-up fallback": int(srcs.get("north-up (no overlapping match)", 0)),
                             "matched pairs": int((poses["pairs"].date == d).sum() // 2),
                             "ground scale cm/px at 20 m": 100 * k_ * 20,
                             "lens field of view implied (deg)": math.degrees(2 * math.atan(k_ * W / 2))})
        G = pd.DataFrame(geo_rows)
        G.to_csv(ADIR / "C_flight_geometry.csv", index=False)
        acc = []
        for d, g in [("all flights", cons)] + list(cons.groupby("date")):
            ok = g.new_m.notna()
            acc.append({"flights": d, "ground points compared": len(g),
                        "old (north-up, 61.2 deg lens): median m": g.old_m.median(), "old: p90 m": g.old_m.quantile(0.9),
                        "measured heading + scale: median m": g.new_m[ok].median() if ok.any() else np.nan,
                        "measured: p90 m": g.new_m[ok].quantile(0.9) if ok.any() else np.nan,
                        "test, scale from the other flights: median m": g.test_m[ok].median() if ok.any() else np.nan,
                        "test: p90 m": g.test_m[ok].quantile(0.9) if ok.any() else np.nan,
                        "points with both headings": int(ok.sum())})
        GA = pd.DataFrame(acc)
        GA.to_csv(ADIR / "C_geotag_accuracy.csv", index=False)
        print(f"C · frame geometry from {len(poses['pairs']) // 2} matched frame pairs in {time.time() - t0:.0f} s")
        # geotag the test tiles with the proposed model
        pm, pev = models["P1 SCOUT-Fusion (segmentation)"]
        feats, area_rows, t_tag = [], [], []
        for i in te:
            i = int(i)
            r = meta.iloc[i]
            psi = 0.0 if np.isnan(poses["psi"][i]) else float(poses["psi"][i])
            gsd = poses["k"][str(r.date)] * r.alt_m
            t0 = time.perf_counter()
            f = geotag(pev["pred"][i], pev["prob"][i], r, W, H, psi, gsd, poses["source"][i])
            t_tag.append(time.perf_counter() - t0)
            feats += f
            area_rows.append({"tile": r.file, "date": r.date, "alt_m": r.alt_m, "gsd_cm": gsd * 100,
                              "heading_deg": math.degrees(psi), "heading_from": poses["source"][i], "patches": len(f),
                              "predicted_m2": float(pev["pred"][i].sum()) * gsd * gsd,
                              "true_m2": float(np.asarray(ds["mask"][i]).sum()) * gsd * gsd})
        gdir = OUT_DIR / "geotags"
        fc = {"type": "FeatureCollection", "features": feats}
        (gdir / "weedy_rice_test_tiles.geojson").write_text(json.dumps(fc))
        props = pd.DataFrame([f_["properties"] for f_ in feats])
        props.to_csv(gdir / "weedy_rice_patches.csv", index=False)
        areas = pd.DataFrame(area_rows)
        areas.to_csv(ADIR / "C_area_per_tile.csv", index=False)
        try:
            import simplekml
            kml = simplekml.Kml()
            for f_ in feats:
                p = f_["properties"]
                pol = kml.newpolygon(name=f"weedy rice {p['area_m2']} m2", outerboundaryis=[tuple(c) for c in f_["geometry"]["coordinates"][0]])
                pol.description = f"{p['tile']} ({p['date']}), confidence {p['confidence']}"
            kml.save(str(gdir / "weedy_rice_test_tiles.kml"))
        except ImportError:
            pass
        try:                                   # interactive map over satellite imagery, written to a file only
            import folium
            fmap = folium.Map(location=[float(meta.lat.iloc[te].mean()), float(meta.lon.iloc[te].mean())], zoom_start=17,
                              max_zoom=22, tiles=None)
            folium.TileLayer(tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", attr="Esri, Maxar, Earthstar Geographics", name="satellite", max_zoom=22, max_native_zoom=19).add_to(fmap)
            folium.TileLayer(tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", attr="CARTO, OpenStreetMap contributors", name="map", max_zoom=22, max_native_zoom=19).add_to(fmap)
            folium.LayerControl().add_to(fmap)
            for i in te:
                r = meta.iloc[int(i)]
                folium.CircleMarker([r.lat, r.lon], radius=2, color="#898781", tooltip=f"tile centre {r.file}").add_to(fmap)
            if feats:
                folium.GeoJson(fc, style_function=lambda _f: {"color": FAMILY["proposed"], "weight": 1, "fillOpacity": 0.5},
                               tooltip=folium.GeoJsonTooltip(fields=["area_m2", "confidence", "date", "heading_deg"])).add_to(fmap)
            fmap.save(str(gdir / "weedy_rice_map.html"))
        except ImportError:
            pass
        map_fig = patch_map(feats, meta, te, poses, W, H)
        try:
            sat_fig = satellite_map(feats, [{"date": str(meta.date.iloc[int(i)]), "lat": float(meta.lat.iloc[int(i)]),
                                             "lon": float(meta.lon.iloc[int(i)]),
                                             "psi": 0.0 if np.isnan(poses["psi"][int(i)]) else float(poses["psi"][int(i)]),
                                             "gsd": poses["k"][str(meta.date.iloc[int(i)])] * float(meta.alt_m.iloc[int(i)])}
                                            for i in te], W, H, (meta.lon.to_numpy(), meta.lat.to_numpy()))
        except Exception:
            traceback.print_exc()
            sat_fig = None
        # figure: per-date IoU for both models + predicted vs true area per tile
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        fig.patch.set_facecolor(SURF)
        dates = sorted(c[4:] for c in R.columns if c.startswith("IoU 20"))
        xx = np.arange(len(dates))
        for j, (_k, rr) in enumerate(R.iterrows()):
            vals = [rr.get(f"IoU {d}", np.nan) for d in dates]
            ax[0].bar(xx + (j - 0.5) * 0.36, vals, width=0.34, color=FAMILY[rr.family], label=rr.model)
        ax[0].set_xticks(xx, dates, fontsize=8)
        ax[0].set_ylim(0, 1)
        ax[0].set_ylabel("IoU, weedy rice", fontsize=8)
        ax[0].set_title("C · test tiles by flight date", fontsize=9, loc="left")
        ax[0].legend(fontsize=7, frameon=False)
        style(ax[0], grid="y")
        lim = max(1.0, float(areas[["predicted_m2", "true_m2"]].max().max()) * 1.05)
        ax[1].plot([0, lim], [0, lim], color="#c3c2b7", lw=1)
        ax[1].scatter(areas.true_m2, areas.predicted_m2, s=18, color=FAMILY["proposed"], edgecolor="white", lw=0.5)
        ax[1].set_xlim(0, lim)
        ax[1].set_ylim(0, lim)
        ax[1].set_xlabel("true weedy-rice area per tile (m²)", fontsize=8)
        ax[1].set_ylabel("P1 predicted area (m²)", fontsize=8)
        ax[1].set_title("area per test tile (P1)", fontsize=9, loc="left")
        style(ax[1], grid="both")
        fig.tight_layout()
        fig.savefig(ADIR / "C_weedy_rice.png", dpi=150)
        mae = float((areas.predicted_m2 - areas.true_m2).abs().mean()) if len(areas) else float("nan")
        for name in list(models):
            if name != "P1 SCOUT-Fusion (segmentation)":
                free(models[name][0])
        gsd_tr = meta.alt_m.to_numpy()[tr] * 2 * math.tan(math.radians(CFG["c_hfov"] / 2)) / W * 100
        return {"table": R, "season": S, "fig": fig, "map_fig": map_fig, "sat_fig": sat_fig, "geometry": G, "geo_acc": GA,
                "patches": len(feats), "area_mae_m2": mae,
                "tag_ms": 1000 * float(np.mean(t_tag)) if t_tag else float("nan"), "model": pm,
                "split": {"train": len(tr), "val": len(va), "test": len(te)}, "areas": areas,
                "gsd_cm_train": float(np.median(gsd_tr))}

    try:
        PIPE_C = run_c() if (SRC_WEEDY is not None and "C" in CFG["parts"]) else None
    except Exception:
        traceback.print_exc()
        PIPE_C = None
    if PIPE_C:
        _ms = float(PIPE_C["table"].iloc[-1]["ms_per_tile"])
        _out = mo.vstack([mo.md(f"## C · The pipeline on real drone tiles: weedy rice (train {PIPE_C['split']['train']}, "
                                f"val {PIPE_C['split']['val']}, test {PIPE_C['split']['test']} tiles, authors' split)"),
                          PIPE_C["fig"], mo.ui.table(PIPE_C["table"].round(3), selection=None),
                          mo.md("**Stricter test, a flight date never seen in training** (the authors' split mixes tiles of "
                                "the same flights, see the data checks):"),
                          mo.ui.table(PIPE_C["season"].round(3), selection=None) if len(PIPE_C["season"])
                          else mo.md("not enough tiles for the new-season test in this run"),
                          mo.md(f"P1 maps **{PIPE_C['patches']} weedy-rice patches** on the test tiles; mean area error per tile "
                                f"**{PIPE_C['area_mae_m2']:.1f} m²**. Speed: {_ms:.0f} ms for the network on one tile plus "
                                f"{PIPE_C['tag_ms']:.0f} ms for outlines and lat/lon. Files: `geotags/weedy_rice_test_tiles.geojson`, "
                                "`.kml`, `weedy_rice_patches.csv`, and `weedy_rice_map.html` (interactive, over satellite "
                                "imagery: open it on a PC)."),
                          mo.md("**Where each tile looks.** The release has no heading and no camera model, so both are "
                                "measured: overlapping frames of the same flight are matched, and where one frame's centre "
                                "lands in the other, compared with the GPS step, gives the heading and metres per pixel. "
                                "The drone flies back-and-forth lines, so the heading flips by 180° between lines."),
                          mo.ui.table(PIPE_C["geometry"].round(2), selection=None),
                          mo.md("**Geotag check, train / test.** The same ground point seen in two overlapping frames should "
                                "get the same coordinates; the table gives the distance between its two geotags. Headings "
                                "always leave the scored pair out. *Measured* fits the ground scale on the same flight "
                                "(training); *test* fits it on the other flights only, as for a new flight. This measures "
                                "consistency; absolute accuracy also depends on the drone's GPS (about 1-2 m without RTK)."),
                          mo.ui.table(PIPE_C["geo_acc"].round(2), selection=None),
                          mo.md("**Where the tags land** (also `analysis/C_geotag_satellite.png`):"),
                          PIPE_C["sat_fig"] if PIPE_C.get("sat_fig") is not None else mo.md("satellite picture failed (see the log)"),
                          PIPE_C["map_fig"]])
    else:
        _out = mo.md("## C · skipped (source 2 missing or the run failed; see the log above)")
    _out
    return (PIPE_C,)


@app.cell
def _(ADIR, CFG, DEVICE, F, FAMILY, GRID, INK2, PIPE_C, SRC_WEEDY, SURF, autocast, bar_panel, batch, copy, dice_loss,
      eval_seg, free, latency_ms, mo, n_params, nn, np, pd, plt, style, time, torch, traceback, train_seg):
    # ================================ P · edge compression with the team's PMP-DACIS (arXiv 2601.02353) ============
    def mlp_blocks(model):
        """Every ConvNeXt block MLP of the visual encoder, in depth order; their hidden units are what gets pruned."""
        return [(n, m) for n, m in model.enc["rgb"].named_modules()
                if all(hasattr(m, a) for a in ("fc1", "act", "fc2")) and isinstance(m.fc1, (nn.Linear, nn.Conv2d))
                and not list(getattr(m, "norm", nn.Identity()).parameters())]

    def unit_cost(m):
        """Weights held by one hidden unit: its fc1 row and bias, and its fc2 column."""
        return m.fc1.weight.shape[1] + 1 + m.fc2.weight.shape[0]

    def unit_grad(m):
        """Frobenius norm of the loss gradient on each hidden unit's weights (the G term, eq. 3)."""
        g = (m.fc1.weight.grad.float().flatten(1).pow(2).sum(1)
             + m.fc2.weight.grad.float().transpose(0, 1).flatten(1).pow(2).sum(1))
        if m.fc1.bias is not None and m.fc1.bias.grad is not None:
            g = g + m.fc1.bias.grad.float().pow(2)
        return g.sqrt()

    def seg_loss(model, b, cw):
        lg = model(b["rgb"], b["thermal"], b["lidar"], b["present"])["logits"].float()
        return F.cross_entropy(lg, b["mask"], weight=cw) + dice_loss(lg, b["mask"])

    def fisher(pos, neg):
        """Fisher discriminant ratio per unit (eq. 6), between-class over within-class scatter. The two classes are the
        weedy-rice pixels and the other pixels of each calibration tile (mean activation per tile and class)."""
        mu = torch.cat([pos, neg]).mean(0)
        num = len(pos) * (pos.mean(0) - mu) ** 2 + len(neg) * (neg.mean(0) - mu) ** 2
        den = ((pos - pos.mean(0)) ** 2).sum(0) + ((neg - neg.mean(0)) ** 2).sum(0)
        return num / den.clamp_min(1e-8)

    def to_unit(t):
        return t / t.max().clamp_min(1e-12)

    def dacis(model, ds, idx, cw, rng, meta=None):
        """DACIS per hidden unit (eq. 2): 0.3 G + 0.2 V + 0.5 D, each term scaled to [0, 1] within its block. With
        meta-gradients (stage 3, eq. 18): DACIS x (1 + gamma x G_meta scaled to [0, 1] within its block)."""
        blocks = mlp_blocks(model)
        acts = {}
        hooks = [m.act.register_forward_hook(lambda _m, _i, o, n=n: acts.__setitem__(n, o)) for n, m in blocks]
        G = {n: 0.0 for n, _m in blocks}
        gap, pos, neg = ({n: [] for n, _m in blocks} for _k in range(3))
        model.eval()                                        # batch-norm statistics stay as trained; gradients still flow
        try:
            for _b in range(CFG["p_calib_batches"]):
                ids = rng.choice(idx, CFG["p_calib_bs"], replace=len(idx) < CFG["p_calib_bs"])
                b = batch(ds, ids, None, 0.0, rng, CFG["c_crop"])
                model.zero_grad(set_to_none=True)
                with autocast():
                    loss = seg_loss(model, b, cw)
                loss.backward()
                with torch.no_grad():
                    for n, m in blocks:
                        a = acts[n].float()
                        if isinstance(m.fc1, nn.Linear):
                            a = a.permute(0, 3, 1, 2)       # channels-last MLP -> [batch, units, h, w]
                        frac = F.interpolate(b["mask"][:, None].float(), size=a.shape[-2:], mode="area")
                        gap[n].append(a.mean((2, 3)))       # V term: global average pooled activation
                        for w, store in ((frac, pos[n]), (1 - frac, neg[n])):
                            s = w.sum((2, 3))
                            ok = s[:, 0] > 0.05 * w[0, 0].numel()      # the class covers at least 5% of the tile
                            if ok.any():
                                store.append(((a * w).sum((2, 3)) / s.clamp_min(1e-6))[ok])
                        G[n] = G[n] + unit_grad(m)
        finally:
            for h in hooks:
                h.remove()
            model.zero_grad(set_to_none=True)
        lam, out = CFG["p_lambda"], {}
        for n, _m in blocks:
            v = torch.cat(gap[n]).var(0)
            d = fisher(torch.cat(pos[n]), torch.cat(neg[n])) if (pos[n] and neg[n]) else torch.zeros_like(v)
            s = lam[0] * to_unit(G[n] / CFG["p_calib_batches"]) + lam[1] * to_unit(v) + lam[2] * to_unit(d)
            out[n] = s * (1 + CFG["p_gamma"] * to_unit(meta[n])) if meta is not None else s
        return out

    def keep_counts(h0, cost, target):
        """Hidden units kept per block so that `target` of the MLP weights is removed. Deeper blocks lose more: eq. 12's
        ratio grows as 1 + alpha x depth (its task-complexity factor is one number for one task, so it only scales the
        base ratio, which is solved here from the target). Kept counts are multiples of 8 (tensor cores)."""
        depth = (np.arange(len(h0)) + 1) / len(h0)
        w = np.asarray(h0, float) * np.asarray(cost, float)
        lo, hi = 0.0, 2.0
        for _i in range(60):
            mid = (lo + hi) / 2
            r = np.minimum(mid * (1 + CFG["p_alpha"] * depth), 0.9)
            lo, hi = (mid, hi) if (w * r).sum() / w.sum() < target else (lo, mid)
        r = np.minimum(hi * (1 + CFG["p_alpha"] * depth), 0.9)
        return [int(min(h, max(8, round(h * (1 - rr) / 8) * 8))) for h, rr in zip(h0, r)]

    def prune(model, scores, keep):
        """Removes the lowest-scoring hidden units for real (fc1 loses rows, fc2 loses columns): a smaller dense model,
        so TensorRT on the Jetson runs it faster with ordinary kernels."""
        for (n, m), k in zip(mlp_blocks(model), keep):
            f1, f2 = m.fc1, m.fc2
            if k >= f1.weight.shape[0]:
                continue
            idx = torch.topk(scores[n].to(f1.weight.device), k).indices.sort().values
            lin = isinstance(f1, nn.Linear)
            n1 = (nn.Linear(f1.weight.shape[1], k, bias=f1.bias is not None) if lin
                  else nn.Conv2d(f1.weight.shape[1], k, 1, bias=f1.bias is not None))
            n2 = (nn.Linear(k, f2.weight.shape[0], bias=f2.bias is not None) if lin
                  else nn.Conv2d(k, f2.weight.shape[0], 1, bias=f2.bias is not None))
            n1, n2 = n1.to(f1.weight.device, f1.weight.dtype), n2.to(f2.weight.device, f2.weight.dtype)
            with torch.no_grad():
                n1.weight.copy_(f1.weight[idx])
                n2.weight.copy_(f2.weight[:, idx])
                if f1.bias is not None:
                    n1.bias.copy_(f1.bias[idx])
                if f2.bias is not None:
                    n2.bias.copy_(f2.bias)
            m.fc1, m.fc2 = n1, n2
        return model

    def l1_scores(model):
        """Classic structured magnitude score, the L1 norm of each unit's weights (the paper's magnitude baseline)."""
        return {n: (m.fc1.weight.detach().abs().flatten(1).sum(1)
                    + m.fc2.weight.detach().abs().transpose(0, 1).flatten(1).sum(1)) for n, m in mlp_blocks(model)}

    def rand_scores(model, seed):
        g = torch.Generator().manual_seed(seed)
        return {n: torch.rand(m.fc1.weight.shape[0], generator=g) for n, m in mlp_blocks(model)}

    def meta_stage(model, ds, tr, cw, rng):
        """Stage 2, first-order MAML (eqs. 16-17). A task is one flight date: adapt on k tiles of that date with one SGD
        step (alpha), then the loss on k other tiles of the same date updates the model (Adam, beta). Returns the
        meta-gradient norm accumulated per hidden unit (G_meta) and the query losses."""
        dates = ds["meta"].date.astype(str).to_numpy()
        k = CFG["p_kshot"]
        pools = [tr[dates[tr] == d] for d in sorted(set(dates[tr]))]
        pools = [p for p in pools if len(p) >= 2 * k] or [tr]  # too few tiles per date (smoke): random tile groups
        fast = copy.deepcopy(model)
        fblocks = dict(mlp_blocks(fast))
        gmeta = {n: torch.zeros(m.fc1.weight.shape[0], device=DEVICE) for n, m in mlp_blocks(model)}
        params, fparams = list(model.parameters()), list(fast.parameters())
        pre = {id(p) for n, p in model.named_parameters() if n.startswith("enc.rgb.m.")}
        opt = torch.optim.Adam([{"params": [p for p in params if id(p) in pre], "lr": CFG["p_outer_lr"] * 0.1},
                                {"params": [p for p in params if id(p) not in pre], "lr": CFG["p_outer_lr"]}])
        fast.train()
        losses = []
        for _it in range(CFG["p_meta_iters"]):
            acc = [torch.zeros_like(p) for p in params]
            for _t in range(CFG["p_meta_tasks"]):
                pool = pools[rng.integers(len(pools))]
                ids = rng.choice(pool, 2 * k, replace=len(pool) < 2 * k)
                fast.load_state_dict(model.state_dict())
                b = batch(ds, ids[:k], "aerial", 0.0, rng, CFG["c_crop"])
                with autocast():
                    ls = seg_loss(fast, b, cw)
                grads = torch.autograd.grad(ls, fparams, allow_unused=True)
                gn = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None)))
                step = CFG["p_inner_lr"] * min(1.0, 1.0 / (gn + 1e-6))      # same gradient clipping (norm 1) as training
                with torch.no_grad():
                    for p, g in zip(fparams, grads):
                        if g is not None:
                            p.sub_(g.to(p.dtype), alpha=step)
                b = batch(ds, ids[k:], "aerial", 0.0, rng, CFG["c_crop"])
                fast.zero_grad(set_to_none=True)
                with autocast():
                    lq = seg_loss(fast, b, cw)
                lq.backward()
                with torch.no_grad():
                    for a_, p in zip(acc, fparams):
                        if p.grad is not None:
                            a_.add_(p.grad, alpha=1 / CFG["p_meta_tasks"])
                    for n, m in fblocks.items():
                        gmeta[n] += unit_grad(m)
                losses.append(lq.item())
            for p, a_ in zip(params, acc):
                p.grad = a_
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        free(fast)
        return gmeta, losses

    def boot_iou(a, b=None, n=2000, seed=0):
        """95% interval over test tiles for the IoU (b=None) or for the IoU difference a - b on the same resampled tiles.
        a, b: per-tile [tp, fp, fn]."""
        ids = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
        iou = lambda x: (lambda s: s[:, 0] / np.maximum(s.sum(1), 1))(x[ids].sum(1))
        v = iou(a) if b is None else iou(a) - iou(b)
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    def tile_inputs(dev):
        c = CFG["c_crop"]
        return (torch.randn(1, 3, c, c, device=dev), torch.zeros(1, 2, c // 4, c // 4, device=dev),
                torch.zeros(1, 2, c // 4, c // 4, device=dev), torch.tensor([[1.0, 0.0, 0.0]], device=dev))

    def gflops(m):
        from torch.utils.flop_counter import FlopCounterMode
        m.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(*tile_inputs(DEVICE))
        return fc.get_total_flops() / 1e9

    def cpu_ms(m, runs=5):
        """One tile on the CPU in fp32, a rough stand-in for a small edge processor (relative numbers only)."""
        mc = copy.deepcopy(m).float().cpu().eval()
        x = tile_inputs("cpu")
        with torch.no_grad():
            mc(*x)
            t0 = time.perf_counter()
            for _r in range(runs):
                mc(*x)
        dt = (time.perf_counter() - t0) / runs * 1000
        del mc
        return dt

    def run_p():
        base = PIPE_C["model"]
        if not mlp_blocks(base):
            return {"skipped": f"the visual encoder `{CFG['encoder']}` has no ConvNeXt MLP blocks to prune"}
        ds = SRC_WEEDY
        meta = ds["meta"]
        sp = meta.split.to_numpy()
        tr, va, te = (np.flatnonzero(sp == s) for s in ("train", "val", "test"))
        rng = np.random.default_rng(CFG["seed"])
        pos = float(np.mean(meta.weedy_frac.to_numpy()[tr]))
        cw = torch.tensor([1.0, min(4.0, ((1 - pos) / max(pos, 1e-3)) ** 0.5)], device=DEVICE)
        blocks0 = mlp_blocks(base)
        h0, cost = [m.fc1.weight.shape[0] for _n, m in blocks0], [unit_cost(m) for _n, m in blocks0]
        keep1, keep2 = keep_counts(h0, cost, CFG["p_target1"]), keep_counts(h0, cost, CFG["p_target"])
        mlp0 = sum(h * c for h, c in zip(h0, cost))
        # plain fine-tuning epochs worth the same number of tile crops as the meta-learning stage (iso-compute)
        extra = round(CFG["p_meta_iters"] * CFG["p_meta_tasks"] * 2 * CFG["p_kshot"] / max(2 * len(tr), 1))
        ft = lambda m, ep: train_seg(m, ds, tr, va, ep, CFG["c_batch"], CFG["p_ft_lr"], CFG["seed"], CFG["c_crop"],
                                     warmup=False, enc_mult=1.0, recipe="plain")
        rows, logs, counts = [], [], {}

        def record(name, short, fam, how, m, t0):
            ev = eval_seg(m, ds, te)
            counts[short] = pd.DataFrame(ev["per_tile"])[["tp", "fp", "fn"]].to_numpy(float)
            lo, hi = boot_iou(counts[short])
            kept = sum(mm.fc1.weight.shape[0] * unit_cost(mm) for _n, mm in mlp_blocks(m))
            rows.append({"model": name, "short": short, "family": fam, "how": how, "IoU weedy rice": ev["iou"],
                         "iou_ci_low": lo, "iou_ci_high": hi, "F1 (Dice)": ev["f1"], "params_M": n_params(m),
                         "encoder MLP weights removed": 1 - kept / mlp0, "GFLOPs per 384 tile": gflops(m),
                         "GPU ms per tile": latency_ms(m, ds, int(te[0])), "CPU ms per 384 tile": cpu_ms(m),
                         "minutes": round((time.time() - t0) / 60, 1)})
            logs.extend({"model": short} | h for h in getattr(m, "history", []))
            print(f"P · {short}: IoU {ev['iou']:.3f}, {n_params(m):.1f} M parameters")

        record("P1 unpruned (reference, from part C)", "unpruned", "proposed", "part C model", base, time.time())
        t0 = time.time()
        s0 = dacis(base, ds, tr, cw, rng)                   # stage 1 scores on the trained model
        l1 = l1_scores(base)
        units = [{"block": n, "hidden units": h, "kept after stage 1": k1, "kept at the end": k2,
                  "same units as L1 would keep (%)": 100 * len(set(torch.topk(s0[n], k2).indices.tolist())
                                                            & set(torch.topk(l1[n].to(s0[n].device), k2).indices.tolist())) / k2}
                 for (n, _m), h, k1, k2 in zip(blocks0, h0, keep1, keep2)]
        # PMP-DACIS, the paper's three stages
        m = ft(prune(copy.deepcopy(base), s0, keep1), CFG["p_ft1"])
        hist = m.history
        gmeta, meta_loss = meta_stage(m, ds, tr, cw, rng)
        m = ft(prune(m, dacis(m, ds, tr, cw, rng, meta=gmeta), keep2), CFG["p_ft2"])
        m.history = hist + m.history
        record("PMP-DACIS: prune 40%, meta-learn, prune to 70% (the paper's 3 stages)", "PMP-DACIS", "proposed",
               "3 stages", m, t0)
        pmp = m
        # Kept: PMP-DACIS, the standard L1-magnitude baseline and random units (a floor). Removed after the 30 Sep run:
        # DACIS in two steps without meta-learning (0.785) and in one step (0.790); both matched PMP-DACIS (0.784).
        for name, short, fam, how, sc in (
                ("L1-magnitude in one step to 70%", "L1-magnitude", "traditional", "the paper's magnitude baseline", lambda: l1),
                ("random units in one step to 70%", "random", "traditional", "no importance score",
                 lambda: rand_scores(base, CFG["seed"]))):
            t0 = time.time()
            m = ft(prune(copy.deepcopy(base), sc(), keep2), CFG["p_ft1"] + CFG["p_ft2"] + extra)
            record(name, short, fam, how, m, t0)
            free(m)
        R = pd.DataFrame(rows)
        iou = R.set_index("short")["IoU weedy rice"]
        D = pd.DataFrame([{"PMP-DACIS minus": k, "IoU difference": iou["PMP-DACIS"] - iou[k],
                           "95% low": boot_iou(counts["PMP-DACIS"], counts[k])[0],
                           "95% high": boot_iou(counts["PMP-DACIS"], counts[k])[1]} for k in counts if k != "PMP-DACIS"])
        U = pd.DataFrame(units)
        R.to_csv(ADIR / "P_pruning.csv", index=False)
        D.to_csv(ADIR / "P_pmp_vs_others.csv", index=False)
        U.to_csv(ADIR / "P_units_kept.csv", index=False)
        pd.DataFrame(logs).to_csv(ADIR / "P_training_log.csv", index=False)
        pd.DataFrame({"episode": np.arange(1, len(meta_loss) + 1), "query_loss": meta_loss}).to_csv(ADIR / "P_meta_loss.csv", index=False)
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
        fig.patch.set_facecolor(SURF)
        bar_panel(ax[0], R.short.tolist(), R["IoU weedy rice"].tolist(), ((R.iou_ci_high - R.iou_ci_low) / 2).tolist(),
                  R.family.tolist(), f"IoU, weedy rice, test tiles; pruned models: {CFG['p_target']:.0%} of the encoder's "
                  "MLP weights removed (bars: 95% interval)", "P · which units to remove")
        ref, pp = R.iloc[0], R.set_index("short").loc["PMP-DACIS"]
        mets = [("parameters (M)", "params_M"), ("GFLOPs per tile", "GFLOPs per 384 tile"),
                ("CPU ms per tile", "CPU ms per 384 tile"), ("GPU ms per tile", "GPU ms per tile")]
        yy = np.arange(len(mets))[::-1]
        ax[1].barh(yy, [100] * len(mets), height=0.62, color=GRID)
        ax[1].barh(yy, [100 * pp[c] / ref[c] for _l, c in mets], height=0.62, color=FAMILY["proposed"])
        for y0, (_l, c) in zip(yy, mets):
            ax[1].text(102, y0, f"{ref[c]:.1f} → {pp[c]:.1f}", va="center", fontsize=7, color=INK2)
        ax[1].set_yticks(yy, [l for l, _c in mets], fontsize=8)
        ax[1].set_xlim(0, 135)
        ax[1].set_xlabel("PMP-DACIS model as % of the unpruned one (grey = 100%)", fontsize=8)
        ax[1].set_title("what the pruning saves", fontsize=9, loc="left")
        style(ax[1])
        fig.tight_layout()
        fig.savefig(ADIR / "P_pruning.png", dpi=150)
        return {"table": R, "diffs": D, "units": U, "fig": fig, "model": pmp, "extra_epochs": extra,
                "removed": float(R.set_index("short").loc["PMP-DACIS", "encoder MLP weights removed"])}

    try:
        _res = run_p() if (PIPE_C and SRC_WEEDY is not None and "P" in CFG["parts"]) else None
    except Exception:
        traceback.print_exc()
        _res = None
    PRUNE_P = _res if (_res and "skipped" not in _res) else None
    if PRUNE_P:
        _t = PRUNE_P["table"]
        _ref, _pmp = _t.iloc[0], _t.set_index("short").loc["PMP-DACIS"]
        _out = mo.vstack([
            mo.md(f"## P · Edge compression with the team's PMP-DACIS (arXiv 2601.02353)\n"
                  f"The part C model (the one exported for the Jetson) with **{PRUNE_P['removed']:.0%} of its visual "
                  f"encoder's MLP weights removed**: {_ref.params_M:.1f} → {_pmp.params_M:.1f} M parameters, "
                  f"{_ref['GFLOPs per 384 tile']:.1f} → {_pmp['GFLOPs per 384 tile']:.1f} GFLOPs per tile. Every pruned "
                  f"model has the same size and the same fine-tuning budget ({CFG['p_ft1']} + {CFG['p_ft2']} epochs, plus "
                  f"{PRUNE_P['extra_epochs']} epochs' worth of tiles that PMP spends on meta-learning), so the differences "
                  "come from which units were removed.\n\n"
                  "- **DACIS** = 0.3 G + 0.2 V + 0.5 D: gradient norm, activation variance, and the Fisher ratio of "
                  "weedy-rice against other pixels. Deeper blocks are pruned harder, and the units are removed for real, "
                  "giving a smaller dense model.\n"
                  "- **Stage 2** is first-order MAML where one task is one flight date: adapt on a few tiles, test on "
                  "other tiles of the same date. The paper's tasks were N-way K-shot disease classes.\n"
                  "- Compared at the same size and budget with magnitude (L1) and random pruning. Run 2 also tested "
                  "each stage on its own, as the LAF-YOLOv10 paper advises: DACIS in one step (0.790) and without "
                  "meta-learning (0.785) matched PMP-DACIS (0.784), so those two variants were dropped."),
            PRUNE_P["fig"], mo.ui.table(PRUNE_P["table"].drop(columns=["short"]).round(3), selection=None),
            mo.md("**Paired check on the same test tiles** (bootstrap over tiles; an interval that includes 0 means no "
                  "clear difference):"),
            mo.ui.table(PRUNE_P["diffs"].round(3), selection=None),
            mo.accordion({"Units kept per block": mo.ui.table(PRUNE_P["units"].round(1), selection=None)})])
    else:
        _out = mo.md("## P · skipped" + (f": {_res['skipped']}" if _res else " (part C missing or the run failed; see the log)"))
    _out
    return (PRUNE_P,)


@app.cell
def _(ADIR, CFG, DEVICE, E_CLASSES, INK, INK2, SEQ_BLUE, SRC_IIRR, SRC_PESTS, SURF, SlabNet, TimmCls, autocast, bar_panel,
      batch, bootstrap_ci, cls_metrics, embed, episodes, eval_cls, free, mo, np, pd, plt, time, timm, torch, traceback,
      train_cls):
    # ================================ E · ICAR-IIRR priorities: BPH and other pests, biotic vs abiotic, false smut ====
    @torch.no_grad()
    def frozen_feats(ds, idx, name="convnext_tiny.dinov3_lvd1689m"):
        m = timm.create_model(name, pretrained=True, num_classes=0).to(DEVICE).eval()
        out = []
        for i in range(0, len(idx), 128):
            with autocast():
                out.append(m(batch(ds, idx[i:i + 128])["rgb"]).float().cpu().numpy())
        free(m)
        return np.concatenate(out)

    def compare(ds, n, task):
        """Traditional CNN and P1 on one task (same slabs, same split). The frozen linear probe was removed after the 30 Sep
        run (0.802 on E1, 0.872 on E2: below P1, and the same story as part A's frozen encoder)."""
        sp, y = ds["meta"].split.to_numpy(), np.asarray(ds["y"])
        tr, va, te = (np.flatnonzero((sp == s) & (y >= 0)) for s in ("train", "val", "test"))
        tr_sub = np.sort(np.random.default_rng(CFG["seed"]).permutation(tr)[:2000])
        rows, models, preds = [], {}, {}
        for name, fam, make, kw in [("T1 CNN · EfficientNet-B0", "traditional", lambda: TimmCls("efficientnet_b0.ra_in1k", n), {}),
                                    ("P1 SCOUT-Fusion", "proposed", lambda: SlabNet(n, "cls", CFG["encoder"]), dict(proto_w=0.2))]:
            print(f"E · {task} · training {name}")
            t0 = time.time()
            m = train_cls(make(), ds, tr, va, n, CFG["e_epochs"], CFG["e_batch"], CFG["e_lr"], CFG["seed"], "ground",
                          name=f"{task.split(' ·')[0]} · {name}", **kw)
            ev = eval_cls(m, ds, te, n)
            lo, hi = bootstrap_ci(y[te], ev["pred"])
            rows.append({"task": task, "model": name, "family": fam, "accuracy": ev["accuracy"], "acc_ci_low": lo,
                         "acc_ci_high": hi, "macro_f1": ev["macro_f1"], "train accuracy": eval_cls(m, ds, tr_sub, n)["accuracy"],
                         "train_s": round(time.time() - t0, 1), "f1": ev["f1"]})
            models[name], preds[name] = m.cpu(), ev["pred"]
        return rows, models, preds, {"train": tr, "val": va, "test": te}

    def biotic_abiotic(ds, te, pred):
        """The ICAR-IIRR question: are nutrient deficiency and disease told apart?"""
        y = np.asarray(ds["y"])[te]
        c = {k: i for i, k in enumerate(E_CLASSES)}
        dis, nd = [c["blast"], c["brown_spot"], c["bacterial_leaf_blight"]], c["n_deficiency"]
        lcc = ds["meta"].source.to_numpy()[te] == "PaddyNet LCC"
        return {"N deficiency called a disease": float(np.isin(pred[y == nd], dis).mean()) if (y == nd).any() else np.nan,
                "disease called N deficiency": float((pred[np.isin(y, dis)] == nd).mean()) if np.isin(y, dis).any() else np.nan,
                "N deficient vs healthy, same-source photos": float(((pred[lcc] == nd) == (y[lcc] == nd)).mean()) if lcc.any() else np.nan}

    def source_check(ds, idx):
        """Can the source dataset be told apart from frozen features of healthy photos alone? Near 1.0 means a class that
        comes from one source could be recognised by its source, so the same-source numbers are the reliable ones."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        h = idx[np.asarray(ds["y"])[idx] == E_CLASSES.index("healthy")]
        src = ds["meta"].source.to_numpy()[h]
        if len(set(src)) < 2 or min(pd.Series(src).value_counts()) < 5:
            return np.nan
        return float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                                     frozen_feats(ds, h), src, cv=5).mean())

    def fewshot_smut(ds, idx, models):
        nov = np.flatnonzero(ds["meta"].label.to_numpy() == "false_smut")
        y = np.asarray(ds["y"])
        tr, te = idx["train"], idx["test"]
        feats = [("DINOv3 ConvNeXt-T (frozen)", "frozen", "convnext_tiny.dinov3_lvd1689m")] + \
                [(f"{k} (trained on E2)", "model", m) for k, m in models.items()]
        rows = []
        for label, kind, obj in feats:
            bv, tv, nv = embed(kind, obj, ds, tr), embed(kind, obj, ds, te), embed(kind, obj, ds, nov)
            for k in [s for s in CFG["shots"] if s <= len(nov) - 15]:
                an, ci, ab, hm = episodes(bv, y[tr], nv, y[nov], tv, y[te], k, CFG["episodes"])
                rows.append({"features": label, "K": k, "false smut accuracy": an, "± 95% CI": ci,
                             "known-class accuracy": ab, "harmonic mean": hm})
        return pd.DataFrame(rows)

    def run_e():
        out = {"rows": [], "cm": None, "source_check": np.nan, "smut": pd.DataFrame(), "pest_classes": None}
        if SRC_PESTS is not None and "E1" in CFG["e_tasks"]:
            cls1 = SRC_PESTS["info"]["classes"]
            rows, models1, _p, _i = compare(SRC_PESTS, len(cls1), "E1 · 10 rice pests")
            for r in rows:
                r["F1 brown plant hopper"] = r["f1"][cls1.index("brown plant hopper")] if "brown plant hopper" in cls1 else np.nan
            out["rows"] += rows
            out["pest_classes"] = cls1
            free(*models1.values())
        if SRC_IIRR is not None and "E2" in CFG["e_tasks"]:
            y = np.asarray(SRC_IIRR["y"])
            ds2 = dict(SRC_IIRR, y=np.where(y == len(E_CLASSES), -1, y))     # false smut held out for the few-shot test
            rows, models2, preds2, idx2 = compare(ds2, len(E_CLASSES), "E2 · biotic vs abiotic")
            for r in rows:
                r.update(biotic_abiotic(ds2, idx2["test"], preds2[r["model"]]))
            out["rows"] += rows
            cm = np.zeros((len(E_CLASSES),) * 2, np.int64)
            np.add.at(cm, (np.asarray(ds2["y"])[idx2["test"]], preds2["P1 SCOUT-Fusion"]), 1)
            out["cm"] = cm
            out["source_check"] = source_check(ds2, np.concatenate([idx2["train"], idx2["val"], idx2["test"]]))
            out["smut"] = fewshot_smut(SRC_IIRR, idx2, models2)
            free(*models2.values())
        R = pd.DataFrame(out["rows"])
        if len(R):
            R.assign(f1=R.f1.map(lambda v: ", ".join(f"{x:.3f}" for x in v))).to_csv(ADIR / "E_iirr_priorities.csv", index=False)
        if out["cm"] is not None:
            pd.DataFrame(out["cm"], index=E_CLASSES, columns=E_CLASSES).to_csv(ADIR / "E_confusion_P1.csv")
        out["smut"].to_csv(ADIR / "E_fewshot_false_smut.csv", index=False)
        out["table"] = R.drop(columns=["f1"], errors="ignore")
        out["fig"] = e_figure(R, out["cm"])
        return out

    def e_figure(R, cm):
        from matplotlib.colors import LinearSegmentedColormap
        tasks = [t for t in ("E1 · 10 rice pests", "E2 · biotic vs abiotic") if len(R) and (R.task == t).any()]
        fig, ax = plt.subplots(1, len(tasks) + (cm is not None), figsize=(5.2 * (len(tasks) + (cm is not None)), 4.4), squeeze=False)
        ax = ax[0]
        fig.patch.set_facecolor(SURF)
        for a, task in zip(ax, tasks):
            g = R[R.task == task]
            bar_panel(a, g.model.tolist(), g.accuracy.tolist(), ((g.acc_ci_high - g.acc_ci_low) / 2).tolist(), g.family.tolist(),
                      "accuracy (95% interval)", task, (max(0.0, float(g.accuracy.min()) - 0.1), 1.0))
        if cm is not None:
            a = ax[-1]
            rec = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            a.imshow(rec, cmap=LinearSegmentedColormap.from_list("seq", SEQ_BLUE), vmin=0, vmax=1)
            for i in range(len(rec)):
                for j in range(len(rec)):
                    if cm[i, j]:
                        a.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7, color="white" if rec[i, j] > 0.6 else INK)
            names = [c.replace("_", " ").replace("bacterial leaf blight", "BLB") for c in E_CLASSES]
            a.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=7, color=INK2)
            a.set_yticks(range(len(names)), names, fontsize=7, color=INK2)
            a.set_xlabel("predicted", fontsize=8, color=INK2)
            a.set_ylabel("true", fontsize=8, color=INK2)
            a.set_title("E2 · P1 confusion (counts; shade = recall)", fontsize=9, loc="left", color=INK)
        fig.tight_layout()
        fig.savefig(ADIR / "E_iirr_priorities.png", dpi=150)
        return fig

    try:
        EXP_E = run_e() if ("E" in CFG["parts"] and (SRC_PESTS is not None or SRC_IIRR is not None)) else None
    except Exception:
        traceback.print_exc()
        EXP_E = None
    if EXP_E:
        _sc = EXP_E["source_check"]
        _out = mo.vstack([mo.md("## E · ICAR-IIRR priorities: brown spot, blast, BLB, false smut, BPH, and biotic vs abiotic\n"
                                "**E1** recognises 10 rice pests (brown planthopper among them) from one source. **E2** separates "
                                "healthy plants, nitrogen deficiency (leaf colour chart level 2-3), blast, brown spot and BLB. "
                                "**E3** adds false smut from a few photos (44 exist)."),
                          EXP_E["fig"], mo.ui.table(EXP_E["table"].round(3), selection=None),
                          mo.md(f"Source check: frozen features tell the two healthy-photo sources apart with accuracy "
                                f"**{_sc:.2f}**. " + ("That is close to perfect, so part of the gap between N deficiency (one source) "
                                                      "and the diseases (another source) could be the source itself; the same-source "
                                                      "N-deficiency number is the one to trust. " if _sc == _sc and _sc > 0.9 else "")
                                + "A real test of biotic vs abiotic needs both kinds of symptoms photographed in the same fields "
                                "(ICAR-IIRR's collection or SCOUT flights)."),
                          mo.md("**E3 · false smut added from K photos (no retraining):**"),
                          mo.ui.table(EXP_E["smut"].round(3), selection=None) if len(EXP_E["smut"]) else mo.md("not run")])
    else:
        _out = mo.md("## E · skipped (sources 5-6 missing or the run failed; see the log above)")
    _out
    return (EXP_E,)


@app.cell
def _(ADIR, CFG, DEVICE, EXP_A, EXP_B, EXP_E, FAMILY, FIT_LOG, INK2, PD_CLASSES, PIPE_C, SERIES, SRC_ODISHA, SRC_WEEDY,
      SURF, embed, eval_cls, eval_seg, mo, np, pd, plt, style, traceback):
    # ================================ G · is the accuracy real? overfitting and leakage checks ================================
    def curves():
        """Learning curves of every run with a validation set (from the fit log): train score on clean training images
        (dashed) and validation score (solid), at the run that was kept. Lines that part = overfitting; both low =
        underfitting."""
        return [(r["model"], pd.DataFrame(r["history"])) for r in FIT_LOG
                if r["history"] and r["history"][0].get("val_score") is not None]

    def fit_table():
        """One row per training run: the fit check (overfitting / underfitting / good fit) and the remedy, if any."""
        T = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in FIT_LOG])
        if len(T):
            T.to_csv(ADIR / "G_fit_check.csv", index=False)
        return T

    def gap_table():
        rows = []
        if EXP_B:
            for _i, r in EXP_B["table"].iterrows():
                rows.append({"part": "B · 8 diseases", "model": r.model, "train": r["train accuracy"],
                             "validation (best epoch)": r["best val macro-F1"], "test": r.accuracy, "measure": "accuracy"})
        if EXP_E:
            for _i, r in EXP_E["table"].iterrows():
                if "train accuracy" in r and r["train accuracy"] == r["train accuracy"]:
                    rows.append({"part": r.task, "model": r.model, "train": r["train accuracy"], "validation (best epoch)": np.nan,
                                 "test": r.accuracy, "measure": "accuracy"})
        if PIPE_C:
            ds, m = SRC_WEEDY, PIPE_C["model"].to(DEVICE)
            tr = np.flatnonzero(ds["meta"].split.to_numpy() == "train")
            tr = np.sort(np.random.default_rng(CFG["seed"]).permutation(tr)[:100])
            c = PIPE_C["table"].set_index("model").loc["P1 SCOUT-Fusion (segmentation)"]
            log = pd.read_csv(ADIR / "C_training_log.csv")
            v = log[log.model == "P1 SCOUT-Fusion (segmentation)"].val_iou.max()
            rows.append({"part": "C · weedy rice", "model": "P1 SCOUT-Fusion (segmentation)", "train": eval_seg(m, ds, tr)["iou"],
                         "validation (best epoch)": v, "test": c["IoU weedy rice"], "measure": "IoU"})
            S = PIPE_C["season"]
            if len(S):
                rows.append({"part": "C · weedy rice, new flight date", "model": "P1 SCOUT-Fusion (segmentation)",
                             "train": np.nan, "validation (best epoch)": np.nan,
                             "test": float(S.set_index("model").loc["P1 SCOUT-Fusion (segmentation)", "IoU weedy rice"]),
                             "measure": "IoU"})
        T = pd.DataFrame(rows)
        if len(T):
            T["train minus test"] = T.train - T.test
        return T

    def cross_dataset():
        """B's 8-disease models on another dataset: Odisha leaf photos (different state, camera and season) of the 4
        diseases both datasets have. Scored over those 4 classes only, next to the same score on Paddy Doctor's test."""
        base, ds8 = EXP_B["base"], EXP_B["ds8"]
        shared = [c for c in SRC_ODISHA["info"]["classes_present"] if c in base]
        cols = [base.index(c) for c in shared]
        yo = np.array([base.index(PD_CLASSES[v]) for v in np.asarray(SRC_ODISHA["y"])])
        dso = dict(SRC_ODISHA, y=yo)
        io_ = np.arange(len(yo))
        te = EXP_B["idx"]["test"]
        te4 = te[np.isin(EXP_B["y8"][te], cols)]

        def restricted(probs, y):
            pred = np.array(cols)[probs[:, cols].argmax(1)]
            return float((pred == y).mean())
        rows = []
        for name, m in EXP_B["models"].items():
            m.to(DEVICE)
            p_in = eval_cls(m, ds8, te4, len(base))["probs"]
            ev = eval_cls(m, dso, io_, len(base))
            rows.append({"model": name, "Paddy Doctor test (4 diseases)": restricted(p_in, EXP_B["y8"][te4]),
                         "Odisha photos (4 diseases)": restricted(ev["probs"], yo),
                         "Odisha photos called a disease outside the 4": float((~np.isin(ev["pred"], cols)).mean())})
            m.cpu()
        R = pd.DataFrame(rows)
        R["drop"] = R["Paddy Doctor test (4 diseases)"] - R["Odisha photos (4 diseases)"]
        return R, {"shared": shared, "odisha_photos": len(yo), "pd_test_photos": len(te4)}

    def near_copy_audit():
        """Test photos grouped by how close their nearest training photo is (cosine similarity of frozen DINOv3 features).
        If accuracy holds up in the least-similar quarter, near-copies are not what makes the score high."""
        ds8, tr, te, y8 = EXP_B["ds8"], EXP_B["idx"]["train"], EXP_B["idx"]["test"], EXP_B["y8"]
        name = "convnext_tiny.dinov3_lvd1689m"
        ftr, fte = embed("frozen", name, ds8, tr), embed("frozen", name, ds8, te)
        best = np.concatenate([(fte[i:i + 512] @ ftr.T).max(1) for i in range(0, len(fte), 512)])
        q = np.quantile(best, [0.25, 0.5, 0.75])
        bins = np.digitize(best, q)
        rows = []
        for b, lab in enumerate(["least similar 25%", "25-50%", "50-75%", "most similar 25%"]):
            k = bins == b
            r = {"test photos": lab, "n": int(k.sum()), "nearest-training similarity": f"{best[k].min():.3f}-{best[k].max():.3f}"}
            for mname, pred in EXP_B["preds"].items():
                r[mname] = float((pred[k] == y8[te][k]).mean()) if k.any() else np.nan
            rows.append(r)
        near = int((best >= CFG["g_near_cos"]).sum())
        return pd.DataFrame(rows), {"near_copies": near, "n_test": len(te), "median_similarity": float(np.median(best))}

    def g_figure(C, X):
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
        fig.patch.set_facecolor(SURF)
        for j, (mname, g) in enumerate(C):
            col = SERIES[j % len(SERIES)]
            ax[0].plot(g.epoch, g.train_score, lw=1.1, ls="--", color=col)
            ax[0].plot(g.epoch, g.val_score, lw=1.6, marker="o", ms=2.5, color=col, label=mname[:34])
        ax[0].set_xlabel("epoch", fontsize=8)
        ax[0].set_ylabel("macro-F1 or IoU (dashed: train, solid: validation)", fontsize=8)
        ax[0].set_title("G · learning curves (lines that part = overfitting; both low = underfitting)", fontsize=9, loc="left")
        ax[0].legend(fontsize=6.5, frameon=False, loc="lower right")
        style(ax[0], grid="y")
        if X is not None and len(X):
            yy = np.arange(len(X))[::-1]
            ax[1].barh(yy + 0.18, X["Paddy Doctor test (4 diseases)"], height=0.34, color="#898781", label="Paddy Doctor test")
            ax[1].barh(yy - 0.18, X["Odisha photos (4 diseases)"], height=0.34, color="#4a3aa7", label="Odisha (another dataset)")
            for y0, a_, b_ in zip(yy, X["Paddy Doctor test (4 diseases)"], X["Odisha photos (4 diseases)"]):
                ax[1].text(a_ + 0.01, y0 + 0.18, f"{a_:.2f}", va="center", fontsize=7, color=INK2)
                ax[1].text(b_ + 0.01, y0 - 0.18, f"{b_:.2f}", va="center", fontsize=7, color=INK2)
            ax[1].set_yticks(yy, X.model, fontsize=8)
            ax[1].set_xlim(0, 1.1)
            ax[1].set_xlabel("accuracy over the 4 shared diseases", fontsize=8)
            ax[1].set_title("same models, photos from another dataset", fontsize=9, loc="left")
            ax[1].legend(fontsize=7, frameon=False, loc="lower right")
            style(ax[1])
        fig.tight_layout()
        fig.savefig(ADIR / "G_generalisation.png", dpi=150)
        return fig

    def run_g():
        out = {"gap": gap_table(), "curves": curves(), "fit": fit_table(), "cross": None, "cross_info": {}, "audit": None,
               "audit_info": {}}
        if EXP_B and SRC_ODISHA is not None:
            out["cross"], out["cross_info"] = cross_dataset()
        if EXP_B:
            out["audit"], out["audit_info"] = near_copy_audit()
        out["gap"].to_csv(ADIR / "G_train_vs_test.csv", index=False)
        for key, f in (("cross", "G_cross_dataset_odisha.csv"), ("audit", "G_near_copy_audit.csv")):
            if out[key] is not None and len(out[key]):
                out[key].to_csv(ADIR / f, index=False)
        out["fig"] = g_figure(out["curves"], out["cross"])
        return out

    try:
        GEN_G = run_g() if ("G" in CFG["parts"] and (EXP_B or PIPE_C)) else None
    except Exception:
        traceback.print_exc()
        GEN_G = None
    if GEN_G:
        _ci, _ai = GEN_G["cross_info"], GEN_G["audit_info"]
        _out = mo.vstack([
            mo.md("## G · Is the accuracy real?\n"
                  "Three questions. **Overfitting?** Look at the validation scores per epoch, and the train vs test gap. "
                  "**Near-copies?** Some photos in these sets show the same plant twice; the audit scores test photos by how "
                  "close their nearest training photo is. **Does it carry over?** The Paddy Doctor models are tested on photos "
                  "from another dataset, from Odisha, of the 4 diseases both sets have; nothing is retrained."),
            GEN_G["fig"],
            mo.md("**Fit check of every training run** (train score on clean training images vs validation score at the "
                  f"kept epoch; overfitting = gap above {CFG['overfit_gap']}, underfitting = train below "
                  f"{CFG['underfit_cls']} macro-F1 or {CFG['underfit_seg']} IoU; a failing run was retrained once with "
                  "the remedy and the better validation score kept):"),
            mo.ui.table(GEN_G["fit"].round(3), selection=None, page_size=12) if len(GEN_G["fit"]) else mo.md("no runs logged"),
            mo.md("**Train vs validation vs test:**"), mo.ui.table(GEN_G["gap"].round(3), selection=None),
            mo.md(f"**Another dataset** ({_ci.get('odisha_photos', 0)} Odisha photos of {', '.join(_ci.get('shared', []))}):")
            if GEN_G["cross"] is not None else mo.md(""),
            mo.ui.table(GEN_G["cross"].round(3), selection=None) if GEN_G["cross"] is not None else mo.md(""),
            mo.md(f"**Near-copy audit** (B test photos; {_ai.get('near_copies', 0)} of {_ai.get('n_test', 0)} have a training photo "
                  f"with similarity at least {CFG['g_near_cos']}; median nearest-training similarity "
                  f"{_ai.get('median_similarity', float('nan')):.3f}):") if GEN_G["audit"] is not None else mo.md(""),
            mo.ui.table(GEN_G["audit"].round(3), selection=None) if GEN_G["audit"] is not None else mo.md("")])
    else:
        _out = mo.md("## G · skipped (needs part B or C; see the log above)")
    _out
    return (GEN_G,)


@app.cell
def _(ADIR, CFG, DEVICE, F, OUT_DIR, SRC_BLAST, SRC_VINE, SRC_WEEDY, autocast, batch, mo, nn, np, pd, time, torch,
      traceback):
    # ================================ S · full slabs: thermal and LiDAR filled in from RGB (synthetic layers) ==========
    # No public paddy set has RGB, thermal and LiDAR together, so until now every part fed P1 only the layers its source
    # has (A: RGB + thermal; D: RGB + LiDAR; B, C, E: RGB). Part S learns RGB -> thermal on the real blast plots and
    # RGB -> canopy height on the real VineLiDAR slabs, and fills both layers for every weedy-rice drone tile (saved for
    # testing the three-sensor path on the Jetson). The R² says how much of each layer a camera could stand in for.
    # Removed after the 6 Oct run: retraining P1 on the filled slabs (IoU 0.803 against 0.798 RGB-only, 0.785 with the
    # filled layers off). Predicted layers hold nothing the RGB does not, so that retrain could only ever tie. Part D
    # (canopy height from RGB, R² 0.33) asked the LiDAR question twice and was folded in here.
    class Translate(nn.Module):
        """RGB [B,3,H,W] -> 2 channels on the slab's quarter-resolution grid (the thermal / LiDAR layer shape)."""
        def __init__(self, positive=False):
            super().__init__()

            def blk(i, o, s):
                return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
            self.e1, self.e2, self.e3 = blk(3, 32, 2), blk(32, 64, 2), blk(64, 128, 2)
            self.d, self.out, self.positive = blk(192, 64, 1), nn.Conv2d(64, 2, 1), positive

        def forward(self, x):
            a = self.e2(self.e1(x))
            b = F.interpolate(self.e3(a), size=a.shape[-2:], mode="bilinear", align_corners=False)
            y = self.out(self.d(torch.cat([b, a], 1)))
            return F.softplus(y) if self.positive else y

    def fit(ds, tr, te, layer, positive):
        torch.manual_seed(CFG["seed"])
        rng = np.random.default_rng(CFG["seed"])
        net = Translate(positive).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ep in range(CFG["s_epochs"]):
            net.train()
            perm = rng.permutation(tr)
            for k in range(0, len(perm) - 1, 16):
                b = batch(ds, perm[k:k + 16], "aerial", 0.0, rng)
                with autocast():
                    loss = F.l1_loss(net(b["rgb"]).float(), b[layer])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            pred = np.concatenate([net(batch(ds, te[i:i + 16])["rgb"]).float().cpu().numpy() for i in range(0, len(te), 16)])
        true = np.asarray(ds[layer][te], np.float32)
        r2 = 1 - float(((pred[:, 0] - true[:, 0]) ** 2).sum() / max(((true[:, 0] - true[:, 0].mean()) ** 2).sum(), 1e-9))
        return net, r2, exg_r2(ds, tr, te, layer)

    def exg_r2(ds, tr, te, layer):
        """Baseline: a straight line from the excess-green index (2G - R - B, averaged over each layer cell) to the layer,
        fitted on the training slabs. R² on the held-out slabs; a constant (the training mean) scores 0 or below."""
        def xy(idx):
            x, y = [], []
            for i in idx:
                rgb = np.asarray(ds["rgb"][i], np.float32) / 255
                g = 2 * rgb[1] - rgb[0] - rgb[2]
                h, w = g.shape[0] // 4, g.shape[1] // 4
                x.append(g[:4 * h, :4 * w].reshape(h, 4, w, 4).mean((1, 3)).ravel())
                y.append(np.asarray(ds[layer][i, 0], np.float32)[:h, :w].ravel())
            return np.concatenate(x), np.concatenate(y)
        xt, yt = xy(tr)
        a, b = np.polyfit(xt, yt, 1)
        xs, ys = xy(te)
        return 1 - float(((a * xs + b - ys) ** 2).sum() / max(((ys - ys.mean()) ** 2).sum(), 1e-9))

    @torch.no_grad()
    def fill(net, ds):
        out = np.zeros((len(ds["y"]), 2, ds["rgb"].shape[2] // 4, ds["rgb"].shape[3] // 4), np.float16)
        for i in range(0, len(out), 4):
            idx = np.arange(i, min(i + 4, len(out)))
            out[idx] = net(batch(ds, idx)["rgb"]).float().cpu().numpy().astype(np.float16)
        return out

    def run_s():
        t0 = time.time()
        rows = []
        sp = SRC_BLAST["meta"].split.to_numpy()
        th_net, th_r2, th_lin = fit(SRC_BLAST, np.flatnonzero(sp == "train"), np.flatnonzero(sp == "test"), "thermal", False)
        rows.append({"layer": "thermal (relative canopy temperature index)", "learned from": "blast plots, drone RGB + thermal",
                     "R² on held-out slabs": th_r2, "R², excess-green line": th_lin})
        files = SRC_VINE["meta"].file.unique().tolist()
        vt = np.flatnonzero(SRC_VINE["meta"].file == files[0])
        vs = np.flatnonzero(SRC_VINE["meta"].file != files[0]) if len(files) > 1 else vt
        li_net, li_r2, li_lin = fit(SRC_VINE, vt, vs, "lidar", True)
        rows.append({"layer": "LiDAR (canopy height, m)", "learned from": "VineLiDAR, drone RGB + LiDAR",
                     "R² on held-out slabs": li_r2, "R², excess-green line": li_lin})
        W = SRC_WEEDY
        full = {k: W[k] for k in ("rgb", "mask", "y", "meta", "info")}
        full["thermal"], full["lidar"] = fill(th_net, W), fill(li_net, W)
        msp = W["meta"].split.to_numpy()
        T = pd.DataFrame(rows)
        T.to_csv(ADIR / "S_translators.csv", index=False)
        d = OUT_DIR / "fullslab"
        d.mkdir(exist_ok=True)
        np.savez_compressed(d / "weedy_rice_fullslab_layers.npz", thermal=full["thermal"], lidar=full["lidar"],
                            tile=W["meta"].iloc[:, 0].astype(str).to_numpy(), split=msp.astype(str))
        (d / "README.txt").write_text(
            "Synthetic thermal and LiDAR layers for the weedy-rice tiles (Nguyen et al. 2025), predicted from RGB by "
            "translators trained on the blast plots (thermal) and VineLiDAR (height). Same order as the tiles; thermal and "
            "lidar are [N,2,H/4,W/4] float16 like every slab. Not measurements: use them to test the three-sensor "
            "pipeline, never as evidence.\n", encoding="utf-8")
        del th_net, li_net
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return {"translators": T, "minutes": round((time.time() - t0) / 60, 1)}

    try:
        FULL_S = run_s() if ("S" in CFG["parts"] and None not in (SRC_BLAST, SRC_VINE, SRC_WEEDY)) else None
    except Exception:
        traceback.print_exc()
        FULL_S = None
    (mo.vstack([mo.md("## S · How much of thermal and LiDAR can the RGB camera stand in for?"),
                mo.ui.table(FULL_S["translators"].round(3), selection=None),
                mo.md("R² is the share of the layer's variation that RGB predicts on slabs the translator never saw. What "
                      "is left over is what only the real sensor measures. The filled layers for the weedy-rice tiles "
                      "are saved in `fullslab/weedy_rice_fullslab_layers.npz` (in the models zip) for testing the "
                      "three-sensor path on the Jetson; they are not measurements.")])
     if FULL_S else mo.md("S skipped (needs sources 1, 2 and 4, or see the log above)."))
    return (FULL_S,)


@app.cell
def _(ADIR, CFG, CHECKS, EXP_A, EXP_B, EXP_E, FEWSHOT_B, FULL_S, GEN_G, PIPE_C, PRUNE_P, mo, np, pd):
    # ================================ findings, generated from the numbers above ================================
    def pm(mean, sd):
        return f"{mean:.3f}" + (f" ± {sd:.3f}" if sd == sd else "")

    def part_a(out, head):
        s = EXP_A["summary"]
        a = s[s.condition == "all sensors"].set_index("model")
        trad = a[a.family == "traditional"]
        if "P1 SCOUT-Fusion" in a.index and len(trad):
            p1, bt = a.loc["P1 SCOUT-Fusion"], trad.macro_f1.idxmax()
            singles = [k for k in ("T1 CNN · EfficientNet-B0", "T-thermal · small CNN") if k in a.index]
            out.append(f"**A · real drone RGB + thermal** (macro-F1, {int(p1.seeds)} seed(s)): P1 {pm(p1.macro_f1, p1.macro_f1_sd)}; "
                       f"best traditional, {bt}: {pm(trad.loc[bt].macro_f1, trad.loc[bt].macro_f1_sd)}. Single sensor: "
                       + "; ".join(f"{k} {a.loc[k].macro_f1:.3f}" for k in singles) + ".")
            head.append({"part": "A", "measure": "macro-F1", "traditional best": trad.macro_f1.max(), "P1": p1.macro_f1})
        abl = a[a.family == "ablation"].macro_f1
        if len(abl):
            out.append("Ablations (macro-F1): " + "; ".join(f"{k} {v:.3f}" for k, v in abl.items()) + ".")
        r = s[s.model.isin(["T4 early fusion · EfficientNet-B0", "P1 SCOUT-Fusion"])].pivot_table(
            index="model", columns="condition", values="macro_f1")
        if {"all sensors", "thermal missing"} <= set(r.columns):
            out.append("Thermal camera off at test time (macro-F1): " + "; ".join(
                f"{k} {v['all sensors']:.3f} → {v['thermal missing']:.3f}" for k, v in r.iterrows()) + ".")

    def part_b(out, head):
        t = EXP_B["table"].set_index("model")
        trad = t[t.family == "traditional"].accuracy.copy()
        if "P1 SCOUT-Fusion" in t.index:
            p1 = t.loc["P1 SCOUT-Fusion"]
            out.append(f"**B · Paddy Doctor, 8 diseases** (accuracy): P1 {p1.accuracy:.3f} (95% {p1.acc_ci_low:.3f}–"
                       f"{p1.acc_ci_high:.3f}; train {p1['train accuracy']:.3f}); " + "; ".join(f"{k} {v:.3f}" for k, v in trad.items()) + ".")
            head.append({"part": "B", "measure": "accuracy, 8 diseases", "traditional best": trad.max(), "P1": p1.accuracy})
        abl = t[t.family == "ablation"].accuracy
        if len(abl):
            out.append("Ablations (accuracy): " + "; ".join(f"{k} {v:.3f}" for k, v in abl.items()) + ".")

    def part_f(out, head):
        fs = FEWSHOT_B["table"]
        k = 5 if 5 in fs.K.values else int(fs.K.max())
        kk = fs[fs.K == k].set_index("features")
        out.append(f"**Few-shot** ({k} photos per new disease; new-disease accuracy / known-disease accuracy): "
                   + "; ".join(f"{i} {r_['new-disease accuracy']:.3f} / {r_['known-disease accuracy']:.3f}" for i, r_ in kk.iterrows()) + ".")

    def part_c(out, head):
        c = PIPE_C["table"].set_index("model")
        out.append("**C · real drone tiles** (weedy-rice IoU, authors' split): " + "; ".join(
            f"{k} {v:.3f}" for k, v in c["IoU weedy rice"].items()) + f". {PIPE_C['patches']} patches geotagged; mean area "
            f"error {PIPE_C['area_mae_m2']:.1f} m² per tile.")
        S = PIPE_C["season"]
        if len(S):
            out.append("New flight date never seen in training (IoU): " + "; ".join(
                f"{r_.model} {r_['IoU weedy rice']:.3f}" for _i, r_ in S.iterrows()) + ".")
        ga = PIPE_C["geo_acc"].set_index("flights")
        if "all flights" in ga.index:
            g_ = ga.loc["all flights"]
            gm = PIPE_C["geometry"]
            new_m = g_["measured heading + scale: median m"]
            test_m = g_.get("test, scale from the other flights: median m", np.nan)
            out.append(f"Geotags: the same ground point seen in two overlapping frames lands {g_['old (north-up, 61.2 deg lens): median m']:.2f} m "
                       "apart (median) with the old north-up assumption and "
                       + (f"{new_m:.2f} m with each frame's measured heading and scale" if new_m == new_m else
                          "could not be re-checked with measured headings (too few overlapping frames in this run)")
                       + (f" ({test_m:.2f} m on the held-out test, scale fitted on the other flights)" if test_m == test_m else "")
                       + f"; {int(gm['heading from image matching'].sum())} of {int(gm.tiles.sum())} frames got their heading from "
                       f"image matching; implied lens field of view {gm['lens field of view implied (deg)'].median():.1f}° "
                       "(61.2° was assumed before).")
        if "P1 SCOUT-Fusion (segmentation)" in c.index:
            head.append({"part": "C", "measure": "IoU weedy rice", "traditional best": float(c[c.family == "traditional"]["IoU weedy rice"].max()),
                         "P1": float(c.loc["P1 SCOUT-Fusion (segmentation)"]["IoU weedy rice"])})

    def part_e(out, head):
        R = EXP_E["table"]
        for task in ("E1 · 10 rice pests", "E2 · biotic vs abiotic"):
            g = R[R.task == task].set_index("model")
            if "P1 SCOUT-Fusion" not in g.index:
                continue
            p1, trad = g.loc["P1 SCOUT-Fusion"], g[g.family == "traditional"].accuracy
            extra = ""
            if task.startswith("E1") and "F1 brown plant hopper" in g.columns:
                extra = f" Brown planthopper F1 (P1): {p1['F1 brown plant hopper']:.3f}."
            if task.startswith("E2"):
                extra = (f" P1: N deficiency called a disease {p1['N deficiency called a disease']:.1%}; disease called N deficiency "
                         f"{p1['disease called N deficiency']:.1%}; N deficient vs healthy on same-source photos "
                         f"{p1['N deficient vs healthy, same-source photos']:.3f}.")
            out.append(f"**{task}** (accuracy): P1 {p1.accuracy:.3f}; " + "; ".join(f"{k} {v:.3f}" for k, v in trad.items())
                       + "." + extra)
            head.append({"part": task.split(" ·")[0], "measure": "accuracy", "traditional best": trad.max(), "P1": p1.accuracy})
        sc = EXP_E["source_check"]
        if sc == sc:
            out.append(f"Source check (E2): frozen features tell the two healthy-photo sources apart with accuracy {sc:.2f}"
                       + ("; so the cross-source biotic/abiotic numbers may partly reflect the source, and the same-source N "
                          "number is the reliable one." if sc > 0.9 else "."))
        S = EXP_E["smut"]
        if len(S):
            k = 5 if 5 in S.K.values else int(S.K.max())
            out.append(f"**E3 · false smut added from {k} photos** (accuracy on false smut / on known classes): " + "; ".join(
                f"{r_.features} {r_['false smut accuracy']:.3f} / {r_['known-class accuracy']:.3f}" for _i, r_ in S[S.K == k].iterrows()) + ".")

    def part_p(out, head):
        R = PRUNE_P["table"].set_index("short")
        ref, p = R.loc["unpruned"], R.loc["PMP-DACIS"]
        others = [k for k in R.index if k not in ("unpruned", "PMP-DACIS")]
        d = PRUNE_P["diffs"].set_index("PMP-DACIS minus")
        out.append(f"**P · edge compression (team's PMP-DACIS)**, {PRUNE_P['removed']:.0%} of the encoder's MLP weights removed "
                   f"({ref.params_M:.1f} → {p.params_M:.1f} M parameters; {ref['GFLOPs per 384 tile']:.1f} → "
                   f"{p['GFLOPs per 384 tile']:.1f} GFLOPs and {ref['CPU ms per 384 tile']:.0f} → {p['CPU ms per 384 tile']:.0f} ms "
                   f"per tile on the CPU): IoU {p['IoU weedy rice']:.3f} against {ref['IoU weedy rice']:.3f} unpruned. Same size, "
                   "same budget: " + "; ".join(f"{k} {R.loc[k, 'IoU weedy rice']:.3f}" for k in others) + ". PMP-DACIS minus "
                   "L1-magnitude: " + (f"{d.loc['L1-magnitude', 'IoU difference']:+.3f} (95% {d.loc['L1-magnitude', '95% low']:+.3f} "
                   f"to {d.loc['L1-magnitude', '95% high']:+.3f})." if "L1-magnitude" in d.index else "n/a."))
        trad = R[R.family == "traditional"]["IoU weedy rice"]
        head.append({"part": "P", "measure": f"IoU after {PRUNE_P['removed']:.0%} MLP pruning", "traditional best": trad.max(),
                     "P1": p["IoU weedy rice"]})

    def part_g(out, head):
        X = GEN_G["cross"]
        if X is not None and len(X):
            out.append("**G · another dataset** (Paddy Doctor models on Odisha leaf photos, 4 shared diseases, no retraining): "
                       + "; ".join(f"{r_.model} {r_['Paddy Doctor test (4 diseases)']:.3f} → {r_['Odisha photos (4 diseases)']:.3f}"
                                   for _i, r_ in X.iterrows()) + ". This drop is the honest measure of how well the 97% carries "
                       "to photos from elsewhere.")
        A = GEN_G["audit"]
        if A is not None and len(A):
            low = A.iloc[0]
            out.append("Near-copy audit (B): accuracy on the 25% of test photos least similar to any training photo: "
                       + "; ".join(f"{k} {low[k]:.3f}" for k in A.columns[3:]) + ".")
        FT = GEN_G.get("fit")
        if FT is not None and len(FT):
            v = FT.verdict.str.replace(r" \(.*", "", regex=True).value_counts()
            fixed = FT[FT.remedy != ""]
            out.append("**Fit check** (" + ", ".join(f"{n} {k}" for k, n in v.items()) + f" of {len(FT)} training runs)"
                       + ("; retrained once: " + "; ".join(f"{r.model} {r.verdict} → {r.remedy}, val {r.val:.3f} → "
                                                          f"{r['val after remedy']:.3f}, kept the {r.kept}"
                                                          for _i, r in fixed.iterrows()) if len(fixed) else "") + ".")
        T = GEN_G["gap"]
        if len(T):
            out.append("Train vs test: " + "; ".join(f"{r_.part} {r_.model.split(' ·')[0]} {r_.train:.3f} → {r_.test:.3f}"
                                                     for _i, r_ in T.iterrows() if r_.train == r_.train) + ".")

    def part_s(out, head):
        T = FULL_S["translators"]
        out.append("**S · what RGB can predict of the other sensors** (R² on held-out slabs; learned translator / "
                   "excess-green line): " + "; ".join(f"{r.layer.split(' (')[0]} {r['R² on held-out slabs']:.2f} / "
                                                      f"{r['R², excess-green line']:.2f}" for _i, r in T.iterrows())
                   + ". The rest is what only a real thermal camera or LiDAR measures.")

    def findings():
        out, head = [], []
        for key, res, fn in (("A", EXP_A, part_a), ("B", EXP_B, part_b), ("few-shot", FEWSHOT_B, part_f),
                             ("C", PIPE_C, part_c), ("E", EXP_E, part_e), ("P", PRUNE_P, part_p),
                             ("G", GEN_G, part_g), ("S", FULL_S, part_s)):
            if res is None:
                continue
            try:
                fn(out, head)
            except Exception as e:                       # a summary must never stop the results zip
                out.append(f"{key}: summary failed ({e!r})")
        out.append(f"**Data checks:** {int((CHECKS.result == 'PASS').sum())} pass, {int((CHECKS.result == 'WARN').sum())} "
                   f"warnings, {int((CHECKS.result == 'FAIL').sum())} failures (table in section 2).")
        return out, pd.DataFrame(head)

    FINDINGS, HEADLINE = findings()
    HEADLINE.to_csv(ADIR / "headline.csv", index=False)
    (ADIR / "findings.md").write_text("\n".join(f"- {f}" for f in FINDINGS), encoding="utf-8")
    mo.vstack([mo.md("## Findings (generated from this run's numbers)\n" + "\n".join(f"- {f}" for f in FINDINGS)),
               mo.ui.table(HEADLINE.round(3), selection=None) if len(HEADLINE) else mo.md("")])
    return FINDINGS, HEADLINE


@app.cell
def _(CFG, DOC_HEIGHT_CM, DOC_WINDOWS, OUT_DIR, PIPE_C, PRUNE_P, copy, json, mo, np, torch, traceback):
    # ================================ export the pipeline models (slab in, weedy-rice probability out) ============
    def export(model, stem, extra):
        class _W(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, rgb, thermal, lidar, present):
                return torch.softmax(self.m(rgb, thermal, lidar, present)["logits"], 1)

        w = _W(copy.deepcopy(model).float().cpu()).eval()
        c = CFG["c_crop"]
        args = (torch.randn(1, 3, c, c), torch.zeros(1, 2, c // 4, c // 4), torch.zeros(1, 2, c // 4, c // 4),
                torch.tensor([[1.0, 0.0, 0.0]]))
        path = OUT_DIR / f"{stem}.onnx"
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
        cfg = {"inputs": {"rgb": f"[1,3,{c},{c}] RGB/255 then ImageNet mean/std", "thermal": f"[1,2,{c // 4},{c // 4}]",
                          "lidar": f"[1,2,{c // 4},{c // 4}] canopy height m, returns per m2 / 300",
                          "present": "[1,3] flags rgb, thermal, lidar"},
               "output": "probs [1,2,H,W]: other, weedy rice", "problem": "weedy_rice",
               "trained_on": "weedy-rice drone tiles (RGB layer only)", "gsd_cm_train": PIPE_C.get("gsd_cm_train"),
               "camera_hfov_deg_train": CFG["c_hfov"], "tile_px": c,
               "encoder": CFG["encoder"], "max_abs_error_vs_pytorch": float(np.abs(out - ref).max()),
               "stage_windows_dat": DOC_WINDOWS, "stage_prior_floor": CFG["stage_prior_floor"],
               "expected_height_cm_by_dat": DOC_HEIGHT_CM,
               "doc_sources": ["02_Project_Documentation/Paddy_Pest_Dat_Details_2026Feb7/pestdetails_dat_6feb26.docx",
                               "02_Project_Documentation/Nitrogen_Water_Stress/Nitrogen and Water stress report.docx"]} | extra
        (OUT_DIR / f"{stem}_config.json").write_text(json.dumps(cfg, indent=2))
        return cfg

    try:
        ONNX_INFO = export(PIPE_C["model"], "scout_real_pipeline", {}) if PIPE_C else None
    except Exception:
        traceback.print_exc()
        ONNX_INFO = None
    try:
        _t = PRUNE_P["table"].set_index("short").loc["PMP-DACIS"] if PRUNE_P else None
        ONNX_PMP = export(PRUNE_P["model"], "scout_real_pipeline_pmp", {
            "pruning": {"method": "PMP-DACIS (arXiv 2601.02353), 3 stages", "encoder_mlp_weights_removed": PRUNE_P["removed"],
                        "params_M": float(_t.params_M), "test_iou": float(_t["IoU weedy rice"])}}) if PRUNE_P else None
    except Exception:
        traceback.print_exc()
        ONNX_PMP = None
    mo.md((f"**Exported** `scout_real_pipeline.onnx` for the Jetson (slab in, probabilities out); max difference from "
           f"PyTorch {ONNX_INFO['max_abs_error_vs_pytorch']:.1e}." if ONNX_INFO else "Export skipped.")
          + (f" Pruned model: `scout_real_pipeline_pmp.onnx` (max difference {ONNX_PMP['max_abs_error_vs_pytorch']:.1e})."
             if ONNX_PMP else ""))
    return ONNX_INFO, ONNX_PMP


@app.cell
def _(ADIR, CFG, DEVICE, EXP_A, EXP_B, EXP_E, FEWSHOT_B, FINDINGS, FULL_S, GEN_G, ONNX_INFO, ONNX_PMP, OUT_DIR,
      PIPE_C, PRUNE_P, Path, T_START, json, mo, time, timm, torch, zipfile):
    # ================================ results zip + download (everything needed to analyse this run) ================
    import platform

    def write_run_info():
        info = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes_total": round((time.time() - T_START) / 60, 1),
                "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
                "python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                "marimo": mo.__version__, "visual_encoder": CFG["encoder"],
                "config": CFG, "parts_completed": {"A": EXP_A is not None, "B": EXP_B is not None,
                                                   "B_fewshot": FEWSHOT_B is not None, "C": PIPE_C is not None,
                                                   "E": EXP_E is not None,
                                                   "P": PRUNE_P is not None, "G": GEN_G is not None, "S": FULL_S is not None,
                                                   "export": ONNX_INFO is not None,
                                                   "export_pruned": ONNX_PMP is not None},
                "findings": FINDINGS}
        (ADIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    def results_zip():
        zp = OUT_DIR.parent / f"scout_results_real_{time.strftime('%Y%m%d-%H%M')}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and p.suffix not in {".pt", ".onnx", ".data", ".engine", ".npy", ".npz", ".parquet"}:
                    z.write(p, Path("scout_real_outputs") / p.relative_to(OUT_DIR))
        return zp

    def models_zip():                                      # built only when the button is clicked
        zp = OUT_DIR.parent / "scout_real_models.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(OUT_DIR.rglob("*")):
                if p.is_file() and (p.suffix in {".pt", ".onnx", ".data", ".npz"} or p.name.endswith("_config.json")):
                    z.write(p, Path("scout_real_models") / p.relative_to(OUT_DIR))
        return zp.read_bytes()

    write_run_info()
    RESULTS_ZIP = results_zip()
    mo.vstack([mo.md(f"## Download results\n`{RESULTS_ZIP.name}` ({RESULTS_ZIP.stat().st_size / 1e6:.1f} MB): every table, log, "
                     f"figure, data check and geotag file, plus `analysis/run_info.json`. Also saved at `{RESULTS_ZIP}`. "
                     "Browsers only download after a click, so press the button once; then on your PC run "
                     "`python tools/fetch_results.py` to unpack it into `08_Code_Notebooks/results/`."),
               mo.hstack([mo.download(data=RESULTS_ZIP.read_bytes(), filename=RESULTS_ZIP.name, mimetype="application/zip",
                                      label="Download results (zip)"),
                          mo.download(data=models_zip, filename="scout_real_models.zip", mimetype="application/zip",
                                      label="Download models + ONNX (zip)")], justify="start")])
    return (RESULTS_ZIP,)


if __name__ == "__main__":
    app.run()
