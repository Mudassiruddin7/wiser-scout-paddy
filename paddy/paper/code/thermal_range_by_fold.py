"""Per-photo thermal min/max (from the PNG Comment) joined with the fold assignment."""
import io, re, sys, zipfile
import pandas as pd
from PIL import Image

zp, fold_csv = sys.argv[1], sys.argv[2]
rows = []
with zipfile.ZipFile(zp) as zf:
    for n in zf.namelist():
        if not n.lower().endswith(".png"):
            continue
        try:
            im = Image.open(io.BytesIO(zf.read(n)))
            com = str(im.info.get("Comment", "")).strip()
        except Exception:
            continue
        if "_" not in com:
            continue
        m = re.search(r"(\d+)\D*$", n.rsplit("/", 1)[-1].rsplit(".", 1)[0])
        try:
            lo, hi = (float(v) for v in com.split("_"))
        except ValueError:
            continue
        rows.append({"file": n, "photo": int(m.group(1)) if m else -1, "tmin": lo, "tmax": hi})
t = pd.DataFrame(rows).drop_duplicates("photo")
f = pd.read_csv(fold_csv)
te = f[f.role == "test"][["fold", "photo"]]
t = t.merge(te, on="photo", how="left")
t["span"] = t.tmax - t.tmin
print(t.groupby("fold")[["tmin", "tmax", "span"]].agg(["min", "median", "max"]).round(1).to_string())
print(t[t.fold == 5].sort_values("photo")[["photo", "tmin", "tmax"]].to_string(index=False))
