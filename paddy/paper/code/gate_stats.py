import sys, numpy as np, torch, cv2, torch.nn.functional as F
sys.argv_saved = list(sys.argv)
ROOT, CKPT = sys.argv[1], sys.argv[2]
# reuse the classes and helpers from gen_assets.py without running its main part
src = open("gen_assets.py", encoding="utf-8").read().split("ck = torch.load")[0]
sys.argv = ["x", ROOT, CKPT, "none", "none"]
exec(src)
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
M = np.asarray(ck["homography_thermal_to_visible"])
model = ScoutFusion(3, "convnext_tiny.dinov3_lvd1689m"); model.load_state_dict(ck["state_dict"]); model.eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
rows = []
for i in range(1, 21):
    rgb = np.array(Image.open(ROOT / "visible" / f"visible_{i}.png").convert("RGB")); H, W = rgb.shape[:2]
    temp, _ = decode_thermal(i)
    wp = cv2.warpPerspective(temp, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    th = np.stack([(wp - np.median(wp)) / 3.0, (wp - 35.0) / 5.0])
    x = (torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255 - mean) / std
    t = torch.from_numpy(th)[None].float()
    ph, pw = -(-H // 32) * 32 - H, -(-W // 32) * 32 - W
    x = F.pad(x, (0, pw, 0, ph), mode="reflect"); t = F.pad(t, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        out = model(x, t, torch.ones(1, 2))
    g = out["gates"][0][0, 1].numpy()[:-(-H // 4), :-(-W // 4)]
    y = gt("Ground_truth_visible", i)
    ys = cv2.resize(y, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    rows.append([g[ys == 0].mean(), g[ys == 1].mean(), g[ys == 2].mean() if (ys == 2).any() else np.nan])
r = np.array(rows)
print("thermal gate at 1/4, photos 1-20 (fold 1 test): water/soil %.3f, rice %.3f, weed %.3f" % tuple(np.nanmean(r, 0)))
print("photos where water gate > rice gate:", int((r[:, 0] > r[:, 1]).sum()), "of", len(r))
