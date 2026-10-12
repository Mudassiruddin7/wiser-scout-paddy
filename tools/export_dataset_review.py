"""Export the slabs notebook 04 trained on into plain image folders for human review.

For every source: <out>/<source>/<split>/<label>/<n>_<id>.jpg (the RGB layer as the model saw it), plus
<n>_<id>_layers.png showing every layer of the slab (RGB | thermal | LiDAR | label mask) when the source has more than RGB,
and one contact sheet per class. A README.md lists counts, layers, licences and links.

    python tools/export_dataset_review.py --data scout_real_data --out ../09_Dataset_Review            # 60 per class
    python tools/export_dataset_review.py --data scout_real_data --out ../09_Dataset_Review --all      # everything
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

SOURCES = [("blast_rgbt", "1_rice_blast_drone_RGB_thermal"), ("weedy_uav", "2_weedy_rice_drone_tiles_GPS"),
           ("paddy_doctor", "3_paddy_doctor_field_photos"), ("vine_lidar", "4_drone_LiDAR_vineyard"),
           ("rice_pests", "5_rice_pests_incl_BPH"), ("iirr_field", "6_IIRR_priorities_N_deficiency_false_smut")]


def colorize(a, lo=None, hi=None, rgb0=(255, 245, 235), rgb1=(166, 54, 3)):
    """Single-hue ramp (light = low, dark = high) as an RGB image."""
    a = np.asarray(a, np.float32)
    lo = np.nanpercentile(a, 1) if lo is None else lo
    hi = np.nanpercentile(a, 99) if hi is None else hi
    t = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)[..., None]
    return (np.array(rgb0) * (1 - t) + np.array(rgb1) * t).astype(np.uint8)


def panel(slab_rgb, thermal, lidar, present, mask, size):
    tiles, names = [slab_rgb], ["RGB"]
    if present[1]:
        tiles.append(np.array(Image.fromarray(colorize(thermal[1])).resize(size, Image.NEAREST)))
        names.append("thermal (index)")
    if present[2]:
        tiles.append(np.array(Image.fromarray(colorize(lidar[0], 0, None, (239, 246, 255), (13, 54, 107))).resize(size, Image.NEAREST)))
        names.append("LiDAR canopy height")
    if mask is not None:
        ov = slab_rgb.copy()
        ov[mask > 0] = (0.45 * ov[mask > 0] + 0.55 * np.array([235, 104, 52])).astype(np.uint8)
        tiles.append(ov)
        names.append("label (orange)")
    w, h = size
    out = Image.new("RGB", (w * len(tiles) + 6 * (len(tiles) - 1), h + 18), (252, 252, 251))
    d = ImageDraw.Draw(out)
    for k, (t, nme) in enumerate(zip(tiles, names)):
        out.paste(Image.fromarray(t), (k * (w + 6), 18))
        d.text((k * (w + 6) + 2, 3), nme, fill=(82, 81, 78))
    return out


def contact_sheet(paths, dst, thumb=128, cols=8):
    """Up to 48 thumbnails; the cell keeps the images' aspect ratio, so wide drone tiles leave no blank rows."""
    paths = paths[:48]
    if not paths:
        return
    with Image.open(paths[0]) as im0:
        w0, h0 = im0.size
    cw, ch = (thumb, max(1, round(thumb * h0 / w0))) if w0 >= h0 else (max(1, round(thumb * w0 / h0)), thumb)
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cw, rows * ch), (252, 252, 251))
    for k, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cw, ch))
        sheet.paste(im, ((k % cols) * cw, (k // cols) * ch))
    sheet.save(dst, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="notebook 04 data folder (contains slabs/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=60, dest="per_class")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, folder in SOURCES:
        root = data / "slabs" / key
        if not (root / "info.json").exists():
            print("missing", key)
            continue
        info = json.loads((root / "info.json").read_text())
        meta = pd.read_csv(root / "meta.csv")
        arr = {p.stem: np.load(p, mmap_mode="r") for p in root.glob("*.npy")}
        classes = info.get("classes") or []
        y = np.asarray(arr["y"])
        if "label" in meta:
            labels = meta.label.astype(str).to_numpy()
        elif "mask" in arr:
            labels = np.array(["weedy_rice_tile"] * len(y))
        else:
            labels = np.array(["unlabelled"] * len(y))
        splits = meta.split.astype(str).to_numpy() if "split" in meta else np.array(["all"] * len(y))
        rng = np.random.default_rng(0)
        written = {}
        for lab in np.unique(labels):
            idx = np.flatnonzero(labels == lab)
            if not a.all:
                idx = np.sort(rng.permutation(idx)[: a.per_class])
            for i in idx:
                d = out / folder / splits[i] / lab.replace(" ", "_")
                d.mkdir(parents=True, exist_ok=True)
                ident = str(meta.iloc[i].get("id", meta.iloc[i].get("file", meta.iloc[i].get("image_id", i))))
                ident = Path(ident).stem.replace(" ", "_")[:100]          # keeps GPS in weedy-rice names
                rgb = np.asarray(arr["rgb"][i]).transpose(1, 2, 0)
                p = d / f"{i:05d}_{ident}.jpg"
                Image.fromarray(rgb).save(p, quality=92)
                written.setdefault(lab, []).append(p)
                present = np.asarray(arr["present"][i])
                mask = np.asarray(arr["mask"][i]) if "mask" in arr else None
                if present[1] or present[2] or mask is not None:
                    panel(rgb, np.asarray(arr["thermal"][i], np.float32), np.asarray(arr["lidar"][i], np.float32), present,
                          mask, (rgb.shape[1], rgb.shape[0])).save(d / f"{i:05d}_{ident}_layers.png")
        for lab, ps in written.items():
            contact_sheet(ps, out / folder / f"contact_sheet_{lab.replace(' ', '_')}.jpg")
        counts = pd.Series(labels).value_counts()
        layers = ", ".join(k for k, v in info["layers"].items() if v)
        rows.append({"folder": folder, "slabs in this store": len(y), "exported": sum(len(v) for v in written.values()),
                     "classes (count in store)": "; ".join(f"{k} {v}" for k, v in counts.items()),
                     "layers filled": layers, "licence": info.get("license", ""), "source": info.get("source", ""),
                     "url": info.get("url", "")})
        print(f"{folder}: exported {rows[-1]['exported']} of {len(y)}")
    t = pd.DataFrame(rows)
    lines = ["# Dataset review: the slabs notebook 04 trained on", "",
             "Each folder is one public source, split into train / val / test (and `novel` = never trained on) and then by label.",
             "`*_layers.png` shows every layer of the slab: RGB, thermal, LiDAR canopy height, label mask. Layers a source",
             "does not have are empty in the model input and are left out of the picture.",
             "`contact_sheet_<label>.jpg` gives 48 thumbnails per label at a glance.", ""]
    lines += ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(str(v).replace("|", "/") for v in r) + " |" for r in t.itertuples(index=False)]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t.to_csv(out / "dataset_summary.csv", index=False)


if __name__ == "__main__":
    main()
