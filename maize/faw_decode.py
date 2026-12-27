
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
