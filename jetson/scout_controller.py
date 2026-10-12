"""SCOUT flight controller: decide the crop stage from the first frames, switch the sensors that help at that stage,
and run the best pipeline on what they capture.

    python3 scout_controller.py plan --images /data/live                 # stage + sensor decision, writes flight_plan.json
    python3 scout_controller.py plan --images /data/live --dat 52         # DAT known: stage from the team's DAT table
    python3 scout_controller.py run  --images /data/live --model scout_real_pipeline_fp16.engine [--layers-dir ...]

How the stage is decided, best first:
  1. notebook 06's stage model (scout_stage_rgb.onnx + scout_stage_rgb_config.json next to this file or --stage-model);
  2. --dat (days after transplanting) and the team's DAT table (02_Project_Documentation, pest details 6 Feb 2026);
  3. a colour rule on the first frames (canopy cover and yellowing), marked as a rough estimate.
Which sensors: notebook 06's sensor_plan (--sensor-plan, or inside the stage-model config), else the plan in my notes
(10_My_Notes, Figure 6). One flight is one stage, so the decision is made once per flight from the first frames.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TEAM_DAT = [("seedling", 0, 20), ("tillering", 21, 45), ("max tillering-booting", 46, 65), ("booting-heading", 66, 80),
            ("flowering-grain filling", 81, 100), ("maturity", 101, 125)]
# the plan in my notes (Figure 6): used when notebook 06 has not produced a measured one yet
DEFAULT_PLAN = {
    "nursery": {"dat": [-30, -1], "rgb": "on", "multispectral": "optional", "thermal": "off", "lidar": "off"},
    "seedling": {"dat": [0, 20], "rgb": "on", "multispectral": "on", "thermal": "off", "lidar": "off"},
    "tillering": {"dat": [21, 45], "rgb": "on", "multispectral": "on", "thermal": "optional", "lidar": "optional"},
    "max tillering-booting": {"dat": [46, 65], "rgb": "on", "multispectral": "on", "thermal": "on", "lidar": "on"},
    "booting-heading": {"dat": [66, 80], "rgb": "on", "multispectral": "on", "thermal": "on", "lidar": "on"},
    "flowering-grain filling": {"dat": [81, 100], "rgb": "on", "multispectral": "optional", "thermal": "on", "lidar": "on"},
    "maturity": {"dat": [101, 125], "rgb": "on", "multispectral": "optional", "thermal": "off", "lidar": "on"},
}
IMPACT_TO_TEAM = {"nursery": "nursery", "vegetative": "seedling", "tillering": "tillering", "booting": "max tillering-booting",
                  "heading": "booting-heading", "flowering": "flowering-grain filling", "milking": "flowering-grain filling",
                  "dough": "flowering-grain filling", "mature": "maturity", "harvest": "maturity"}
# the best method per task from our runs (results/*/ANALYSIS.md, 6 Oct 2026)
BEST = {
    "pest / disease / weedy-rice map": "P1 SCOUT-Fusion (scout_real_pipeline; pruned scout_real_pipeline_pmp for speed): "
                                       "weedy rice IoU 0.799 (new date 0.746) vs 0.711 for the classic CNN",
    "blast grade from plots": "P1 with RGB + thermal: macro-F1 0.894 vs 0.795",
    "crop vigour / nitrogen": "multispectral on: NDRE directly (no model); RGB only: the random forest from notebook 05 "
                              "(scout_tihan_rf_*.joblib), which beat the deep models (IoU 0.744 / 0.412)",
    "crop stage": "notebook 06's stage model once trained; until then DAT, or the colour rule",
}
IMG = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def frames(folder, n):
    fs = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG and not p.stem.endswith(("_thermal", "_lidar")))
    return fs[:: max(1, len(fs) // n)][:n] if fs else []


def stage_from_model(files, model, cfg):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    shape = sess.get_inputs()[0].shape                                   # [1, 3, H, W]
    H, W = int(shape[2]), int(shape[3])
    keep = 0.5
    mean, std = np.array([0.485, 0.456, 0.406])[:, None, None], np.array([0.229, 0.224, 0.225])[:, None, None]
    probs = []
    for f in files:
        im = Image.open(f).convert("RGB")
        w, h = im.size
        im = im.crop((int(w * (1 - keep) / 2), int(h * (1 - keep) / 2), int(w * (1 + keep) / 2), int(h * (1 + keep) / 2)))
        x = (np.asarray(im.resize((W, H)), np.float32).transpose(2, 0, 1) / 255 - mean) / std
        probs.append(sess.run(None, {sess.get_inputs()[0].name: x[None].astype(np.float32)})[0][0])
    p = np.mean(probs, 0)
    k = int(np.argmax(p))
    stage = cfg["stages"][k]
    return IMPACT_TO_TEAM.get(stage, stage), float(p[k]), f"stage model ({stage}, mean probability {p[k]:.2f})"


def stage_from_dat(dat):
    if dat < 0:
        return "nursery"
    return next((s for s, a, b in TEAM_DAT if a <= dat <= b), "maturity")


def stage_from_colour(files):
    """Rough: canopy cover from excess green, yellowing from the share of yellow pixels in the canopy."""
    cover, yellow = [], []
    for f in files:
        x = np.asarray(Image.open(f).convert("RGB").resize((320, 240)), np.float32) / 255
        r, g, b = x[..., 0], x[..., 1], x[..., 2]
        veg = (2 * g - r - b) > 0.05
        yel = (r > 0.45) & (g > 0.4) & (b < 0.3) & (np.abs(r - g) < 0.12)
        cover.append(veg.mean())
        yellow.append(yel.mean())
    c, y = float(np.median(cover)), float(np.median(yellow))
    if y > 0.25:
        st = "maturity" if c < 0.3 else "flowering-grain filling"
    elif c < 0.15:
        st = "seedling"
    elif c < 0.55:
        st = "tillering"
    else:
        st = "max tillering-booting"
    return st, f"colour rule: canopy cover {c:.0%}, yellow {y:.0%} (rough; cannot tell booting from heading)"


def decide(args):
    files = frames(args.images, args.check_frames)
    if not files:
        sys.exit(f"no frames in {args.images}")
    model = Path(args.stage_model) if args.stage_model else HERE / "scout_stage_rgb.onnx"
    cfg_p = model.with_name(model.stem + "_config.json")
    plan_src, plan = "my notes (Figure 6)", DEFAULT_PLAN
    stage_cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    if args.sensor_plan:
        sp = json.loads(Path(args.sensor_plan).read_text()).get("sensor_plan", {})
        plan_src = f"{args.sensor_plan} (notebook 06, measured)"
    else:
        sp = stage_cfg.get("sensor_plan", {})
        plan_src = "the stage-model config (notebook 06, measured)" if sp else plan_src
    if sp:                                                               # notebook 06 plans are keyed by IMPaCT stage
        merged = {}
        for k, v in sp.items():
            merged.setdefault(IMPACT_TO_TEAM.get(k, k), v)
        plan = {**DEFAULT_PLAN, **merged}
    if model.exists() and stage_cfg.get("stages"):
        stage, conf, how = stage_from_model(files, model, stage_cfg)
    elif args.dat is not None:
        stage, conf, how = stage_from_dat(args.dat), 1.0, f"DAT {args.dat} and the team's DAT table"
    else:
        stage, how = stage_from_colour(files)
        conf = None
    p = plan.get(stage, DEFAULT_PLAN["max tillering-booting"])
    use = {k: p.get(k, "on") != "off" for k in ("thermal", "lidar")}
    fed = "+".join(["RGB"] + [n for n, k in (("thermal", "thermal"), ("LiDAR", "lidar")) if use[k]])
    dat = args.dat if args.dat is not None else int(np.mean(p.get("dat", [50, 50])))
    out = {"stage": stage, "stage_from": how, "confidence": conf, "dat_used": dat, "sensors": {k: p.get(k, "on") for k in
           ("rgb", "multispectral", "thermal", "lidar")}, "layers_fed_to_the_model": fed, "sensor_plan_from": plan_src,
           "best_method": BEST, "frames_checked": [f.name for f in files],
           "sensor_plan": {stage: {"dat": [dat, dat], "thermal": p.get("thermal", "on"), "lidar": p.get("lidar", "on")}}}
    Path(args.out_plan).write_text(json.dumps(out, indent=2))
    print(f"[stage]   {stage}  ({how})")
    print(f"[sensors] RGB {out['sensors']['rgb']}, multispectral {out['sensors']['multispectral']}, thermal "
          f"{out['sensors']['thermal']}, LiDAR {out['sensors']['lidar']}  (plan: {plan_src})")
    print(f"[model]   fed with {fed}; plan written to {args.out_plan}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        s = sub.add_parser(name)
        s.add_argument("--images", required=True, help="the flight's frame folder (the first frames decide the stage)")
        s.add_argument("--dat", type=int, default=None, help="days after transplanting, if known")
        s.add_argument("--stage-model", default=None, dest="stage_model", help="scout_stage_rgb.onnx from notebook 06")
        s.add_argument("--sensor-plan", default=None, dest="sensor_plan", help="sensor_plan.json from notebook 06")
        s.add_argument("--check-frames", type=int, default=12, dest="check_frames")
        s.add_argument("--out-plan", default="flight_plan.json", dest="out_plan")
    sub.choices["run"].add_argument("rest", nargs=argparse.REMAINDER,
                                    help="everything else goes to scout_pipeline_infer.py run (--model, --layers-dir, --out ...)")
    a = ap.parse_args()
    plan = decide(a)
    if a.cmd == "run":
        cmd = [sys.executable, str(HERE / "scout_pipeline_infer.py"), "run", "--images", a.images, "--dat", str(plan["dat_used"]),
               "--sensor-plan", a.out_plan] + [x for x in a.rest if x != "--"]
        print("[run]", " ".join(cmd))
        sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
