"""Real images for the architecture figure: run P1 (fold 1 model) on test photo 11 and save every intermediate.

python gen_assets.py <dataset root> <P1_fold1.pt> <results/scout_iran_outputs/figures/fig_predictions.png> <out dir>
"""
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT, CKPT, PREDFIG, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
IMG = 11


def _blk(cin, cout, s):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SmallEnc(nn.Module):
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
    def __init__(self, name, in_chans=3, pretrained=False):
        super().__init__()
        red = timm.create_model(name, pretrained=False, features_only=True).feature_info.reduction()
        idx = tuple(i for i, r in enumerate(red) if r in (4, 8, 16, 32))
        self.m = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=idx, in_chans=in_chans)
        self.channels = self.m.feature_info.channels()

    def forward(self, x):
        return self.m(x)


class ScoutFusion(nn.Module):
    def __init__(self, n_out, encoder, fusion="gated", use_thermal=True, pretrained=False, dims=(64, 96, 128, 192)):
        super().__init__()
        self.fusion = fusion
        self.enc = nn.ModuleDict({"rgb": TimmEnc(encoder, 3, pretrained)})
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
            gates.append(g)
        p = self.lat[3](fused[3])
        for l in (2, 1, 0):
            p = F.interpolate(p, size=fused[l].shape[-2:], mode="bilinear", align_corners=False) + self.lat[l](fused[l])
        p = self.smooth(p)
        d = self.detail(rgb)
        p = F.interpolate(p, size=d.shape[-2:], mode="bilinear", align_corners=False)
        logits = F.interpolate(self.head(torch.cat([p, d], 1)), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        return {"logits": logits, "gates": gates, "feats": feats}


def decode_thermal(i):
    im = Image.open(ROOT / "termal" / f"termal_{i}.png")
    lo, hi = (float(v) for v in str(im.info.get("Comment", "")).strip().split("_"))
    hsv = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2HSV_FULL)
    h = hsv[..., 0].astype(np.float32)
    h = np.where(h > 213, 0, h)
    return (lo + np.clip((170.7 - h) / 170.7, 0, 1) * (hi - lo)).astype(np.float32), np.array(im.convert("RGB"))


def gt(folder, i):
    g = np.array(Image.open(ROOT / folder / f"{folder}_{i}.png").convert("RGB")).astype(np.int16)
    y = np.zeros(g.shape[:2], np.uint8)
    y[(g[..., 1] > 127) & (g[..., 0] < 128)] = 1
    y[(g[..., 0] > 127) & (g[..., 1] < 128)] = 2
    return y


COLS = np.array([[20, 20, 20], [0, 200, 0], [230, 0, 0]], np.uint8)


def save(a, name):
    Image.fromarray(a).save(OUT / name)


def heat(a, name, cmap, vmin=None, vmax=None):
    v = a.astype(np.float32)
    vmin = np.nanmin(v) if vmin is None else vmin
    vmax = np.nanmax(v) if vmax is None else vmax
    rgb = (plt.get_cmap(cmap)(np.clip((v - vmin) / max(vmax - vmin, 1e-6), 0, 1))[..., :3] * 255).astype(np.uint8)
    save(rgb, name)


ck = torch.load(CKPT, map_location="cpu", weights_only=False)
M = np.asarray(ck["homography_thermal_to_visible"])
model = ScoutFusion(3, "convnext_tiny.dinov3_lvd1689m")
model.load_state_dict(ck["state_dict"])
model.eval()

rgb = np.array(Image.open(ROOT / "visible" / f"visible_{IMG}.png").convert("RGB"))
H, W = rgb.shape[:2]
temp, th_col = decode_thermal(IMG)
warped = cv2.warpPerspective(temp, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
diff = warped - np.median(warped)
th = np.stack([diff / 3.0, (warped - 35.0) / 5.0])

save(rgb, "rgb.png")
save(th_col, "thermal_colour.png")
heat(temp, "thermal_degC.png", "inferno")
heat(diff, "thermal_diff.png", "coolwarm", -4, 4)
heat(warped, "thermal_abs.png", "inferno")
edge = cv2.Canny((warped * 10).astype(np.uint8), 20, 60) > 0
ov = rgb.copy()
ov[cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 0, 255)
save(ov, "aligned_overlay.png")
save(COLS[gt("Ground_truth_visible", IMG)], "truth.png")

mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
x = (torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255 - mean) / std
t = torch.from_numpy(th)[None].float()
ph, pw = -(-H // 32) * 32 - H, -(-W // 32) * 32 - W
x = F.pad(x, (0, pw, 0, ph), mode="reflect")
t = F.pad(t, (0, pw, 0, ph), mode="reflect")
with torch.no_grad():
    out = model(x, t, torch.ones(1, 2))
pred = out["logits"][0, :, :H, :W].argmax(0).numpy().astype(np.uint8)
save(COLS[pred], "pred_P1.png")
for l, g in enumerate(out["gates"]):
    gm = g[0, 1].numpy()
    hh, ww = -(-H // (4 * 2 ** l)), -(-W // (4 * 2 ** l))
    gm = gm[:hh, :ww]
    big = cv2.resize(gm, (W, H), interpolation=cv2.INTER_NEAREST)
    heat(big, f"gate_thermal_s{l}.png", "viridis", 0, 0.5)
    print(f"scale 1/{4 * 2 ** l}: thermal gate mean {gm.mean():.3f}, max {gm.max():.3f}")


def top_channels(f, k, name):
    f = f[0].numpy()
    hh, ww = -(-H // 4), -(-W // 4)
    f = f[:, :hh, :ww]
    var = f.reshape(len(f), -1).var(1)
    for j, c in enumerate(np.argsort(var)[::-1][:k]):
        heat(f[c], f"{name}_{j}.png", "magma")


top_channels(out["feats"]["rgb"][0], 3, "feat_rgb")
top_channels(out["feats"]["thermal"][0], 3, "feat_th")

# T2 output for photo 11, cut from the run's prediction figure (row 1, column 4)
fig = np.array(Image.open(PREDFIG).convert("RGB"))
nonwhite = ~(fig > 245).all(2)
rows = np.flatnonzero(nonwhite.mean(1) > 0.5)
row_blocks = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
r0 = row_blocks[0]
band = nonwhite[r0[0]:r0[-1] + 1]
cols = np.flatnonzero(band.mean(0) > 0.5)
col_blocks = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
print("prediction figure blocks:", len(row_blocks), "rows,", len(col_blocks), "columns in row 1")
c = col_blocks[3]
crop = fig[r0[0]:r0[-1] + 1, c[0]:c[-1] + 1]
Image.fromarray(crop).resize((W, H), Image.NEAREST).save(OUT / "pred_T2.png")
c = col_blocks[2]
Image.fromarray(fig[r0[0]:r0[-1] + 1, c[0]:c[-1] + 1]).resize((W, H), Image.NEAREST).save(OUT / "pred_T1.png")
# the stacked 5-channel input of T2 as three tiles: R, G, thermal difference
save(np.stack([rgb[..., 0]] * 3, -1), "chan_r.png")
save(np.stack([rgb[..., 1]] * 3, -1), "chan_g.png")
save(np.stack([rgb[..., 2]] * 3, -1), "chan_b.png")
pix = (pred == gt("Ground_truth_visible", IMG)).mean()
print("P1 pixel agreement on photo 11:", round(float(pix), 3))
