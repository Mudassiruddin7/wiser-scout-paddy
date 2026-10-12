#!/usr/bin/env python3
"""SCOUT real-time slab pipeline for the Jetson Orin Nano Super (8 GB).

Frame -> slab tiles (RGB + optional thermal / LiDAR rasters) -> P1 model (TensorRT FP16 engine, or ONNX) -> problem
probability map -> stage prior from the DAT windows -> patch outlines -> lat/lon -> one GeoJSON line per patch.

  run    python3 scout_pipeline_infer.py run --model scout_real_pipeline_fp16.engine --images /data/flight01 --dat 30 \
             --out flight01                         (--watch follows a folder the camera writes to; --camera for a stream)
  bench  python3 scout_pipeline_infer.py bench --model scout_real_pipeline_fp16.engine --frames 300
  check  python3 scout_pipeline_infer.py check --model scout_real_pipeline_fp16.engine --onnx scout_real_pipeline.onnx \
             --images /data/sample                  (FP16 engine against the FP32 ONNX on the same frames)

Why memory stays flat for a whole flight:
  * the model's input/output buffers and the probability map are allocated once and reused for every tile;
  * frames pass through a 2-slot queue; live (--watch / --camera), the oldest frame is dropped when the model lags;
  * each patch goes to <out>.jsonl, flushed every frame, so no results pile up in memory;
  * a watchdog reads MemAvailable (the Jetson GPU uses the same RAM) and skips frames while it is below --min-free-mb.
Needs numpy and opencv; TensorRT (part of JetPack) for .engine files, or onnxruntime for .onnx; psutil off the Jetson.
"""
import argparse
import collections
import ctypes
import ctypes.util
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
from scout_geo import load_telemetry, pixels_to_latlon, read_pose  # noqa: E402  pose + geometry

MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ------------------------------------------------------------------ memory
def mem_mb():
    """(resident memory of this process, system MemAvailable) in MB. The Jetson GPU uses the same RAM, so MemAvailable
    is the number that must never run out."""
    try:
        with open("/proc/self/status") as f:
            rss = next(int(x.split()[1]) for x in f if x.startswith("VmRSS:")) / 1024
        with open("/proc/meminfo") as f:
            avail = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable:")) / 1024
        return rss, avail
    except OSError:                                       # Windows / macOS test machines
        import psutil
        return psutil.Process().memory_info().rss / 2**20, psutil.virtual_memory().available / 2**20


# ------------------------------------------------------------------ models (buffers allocated once)
class CudaRT:
    """The few CUDA runtime calls TensorRT needs, through ctypes: libcudart ships with JetPack, so no pycuda."""
    H2D, D2H = 1, 2

    def __init__(self):
        for name in (ctypes.util.find_library("cudart"), "libcudart.so", "/usr/local/cuda/lib64/libcudart.so"):
            if not name:
                continue
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("libcudart not found (it comes with JetPack's CUDA)")
        vp, lib = ctypes.c_void_p, self.lib
        lib.cudaMalloc.argtypes = [ctypes.POINTER(vp), ctypes.c_size_t]
        lib.cudaMemcpyAsync.argtypes = [vp, vp, ctypes.c_size_t, ctypes.c_int, vp]
        lib.cudaStreamCreate.argtypes = [ctypes.POINTER(vp)]
        lib.cudaStreamSynchronize.argtypes = [vp]
        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p

    def _ok(self, err):
        if err:
            raise RuntimeError("CUDA error: " + self.lib.cudaGetErrorString(err).decode())

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        self._ok(self.lib.cudaMalloc(ctypes.byref(p), nbytes))
        return p.value

    def stream(self):
        s = ctypes.c_void_p()
        self._ok(self.lib.cudaStreamCreate(ctypes.byref(s)))
        return s.value

    def copy(self, dst, src, nbytes, kind, stream):
        self._ok(self.lib.cudaMemcpyAsync(dst, src, nbytes, kind, stream))

    def sync(self, stream):
        self._ok(self.lib.cudaStreamSynchronize(stream))


class TrtModel:
    """TensorRT engine (built on this Jetson by build_engine.sh); every input/output buffer is allocated once."""
    def __init__(self, path):
        import tensorrt as trt
        self.cuda = CudaRT()
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"cannot load {path}; engines only run where they were built: run build_engine.sh here")
        self.ctx = self.engine.create_execution_context()
        self.stream = self.cuda.stream()
        self.inp, self.host, self.dev, self.outs = {}, {}, {}, []
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(n))
            if min(shape) < 1:
                raise RuntimeError(f"input {n} has a dynamic shape {shape}; export the model with a fixed tile size")
            self.host[n] = np.zeros(shape, trt.nptype(self.engine.get_tensor_dtype(n)))
            self.dev[n] = self.cuda.malloc(self.host[n].nbytes)
            self.ctx.set_tensor_address(n, self.dev[n])
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.inp[n] = self.host[n]
            else:
                self.outs.append(n)
        act = getattr(self.engine, "device_memory_size_v2", None) or self.engine.device_memory_size
        self.name = f"TensorRT {trt.__version__} engine ({act / 2**20:.0f} MB activation memory)"

    def run(self):
        for n, a in self.inp.items():
            self.cuda.copy(self.dev[n], a.ctypes.data, a.nbytes, CudaRT.H2D, self.stream)
        if not self.ctx.execute_async_v3(self.stream):
            raise RuntimeError("TensorRT execution failed")
        for n in self.outs:
            self.cuda.copy(self.host[n].ctypes.data, self.dev[n], self.host[n].nbytes, CudaRT.D2H, self.stream)
        self.cuda.sync(self.stream)
        return self.host[self.outs[0]]


class OrtModel:
    """ONNX model through onnxruntime (TensorRT -> CUDA -> CPU, whichever this build has); buffers allocated once."""
    def __init__(self, path, device="auto", threads=0):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        avail, prov = ort.get_available_providers(), []
        if device in ("auto", "gpu") and "TensorrtExecutionProvider" in avail:
            prov.append(("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                                       "trt_engine_cache_path": str(Path(path).parent / "trt_cache"),
                                                       "trt_max_workspace_size": 512 << 20}))
        if device in ("auto", "gpu") and "CUDAExecutionProvider" in avail:
            prov.append(("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": 1536 << 20}))
        prov.append("CPUExecutionProvider")
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=prov)
        shape = lambda t: [d if isinstance(d, int) else 1 for d in t.shape]
        self.inp = {i.name: np.zeros(shape(i), np.float32) for i in self.sess.get_inputs()}
        o = self.sess.get_outputs()[0]
        self.out = np.zeros(shape(o), np.float32)
        self.io = None
        if all(isinstance(d, int) for d in o.shape):
            self.io = self.sess.io_binding()
            self.io.bind_output(o.name, "cpu", 0, np.float32, list(self.out.shape), self.out.ctypes.data)
        self.name = f"onnxruntime {ort.__version__} on {self.sess.get_providers()[0]}"

    def run(self):
        if self.io is None:
            return self.sess.run(None, self.inp)[0]
        for n, a in self.inp.items():
            self.io.bind_cpu_input(n, a)                   # re-bound every call: binding may copy the array
        self.sess.run_with_iobinding(self.io)
        return self.out


def load_model(path, device="auto", threads=0):
    return TrtModel(path) if Path(path).suffix in (".engine", ".plan", ".trt") else OrtModel(path, device, threads)


# ------------------------------------------------------------------ frame -> probability map
class SlabPipeline:
    """Tiles a frame through the model with overlap and smooth blending. Tile buffers belong to the model; the map
    grows only when a larger frame arrives, then keeps that size."""
    def __init__(self, model, cfg, dat=None, overlap=0.25):
        self.m = model
        self.t = int(model.inp["rgb"].shape[-1])
        self.stride = max(32, int(round(self.t * (1 - overlap) / 32)) * 32)
        w = np.hanning(self.t + 2)[1:-1].astype(np.float32)
        self.win = np.outer(w, w) + 1e-3                   # tile centres count more than tile edges
        self.tmp = np.zeros((self.t, self.t), np.float32)
        self.prob = np.zeros((0, 0), np.float32)
        self.wsum = np.zeros((0, 0), np.float32)
        self.cls = cfg.get("problem", "weedy_rice")
        windows = cfg.get("stage_windows_dat", {}).get(self.cls)
        self.k = 1.0
        if dat is not None and windows and not any(a <= dat <= b for a, b in windows):
            self.k = float(cfg.get("stage_prior_floor", 0.25))    # outside its documented window: weight 0.25
        self.in_window = self.k == 1.0

    def grid(self, n):
        pos = list(range(0, n - self.t + 1, self.stride))
        return pos + [n - self.t] if pos[-1] + self.t < n else pos

    def __call__(self, rgb, thermal=None, lidar=None):
        h, w = rgb.shape[:2]
        if h < self.t or w < self.t:                       # small frame: mirror-pad up to one tile
            pad = (0, max(0, self.t - h), 0, max(0, self.t - w))
            rgb = cv2.copyMakeBorder(rgb, *pad, cv2.BORDER_REFLECT_101)
            p4 = tuple(-(-v // 4) for v in pad)
            thermal = None if thermal is None else cv2.copyMakeBorder(thermal, *p4, cv2.BORDER_REFLECT_101)
            lidar = None if lidar is None else np.stack([cv2.copyMakeBorder(c, *p4, cv2.BORDER_REFLECT_101) for c in lidar])
        H, W = rgb.shape[:2]
        if self.prob.shape[0] < H or self.prob.shape[1] < W:
            self.prob = np.zeros((max(H, self.prob.shape[0]), max(W, self.prob.shape[1])), np.float32)
            self.wsum = np.zeros_like(self.prob)
        prob, wsum = self.prob[:H, :W], self.wsum[:H, :W]
        prob.fill(0)
        wsum.fill(0)
        x_rgb, x_th, x_li, x_pr = (self.m.inp[k] for k in ("rgb", "thermal", "lidar", "present"))
        x_pr[0] = (1.0, float(thermal is not None), float(lidar is not None))
        if thermal is None:
            x_th.fill(0)
        if lidar is None:
            x_li.fill(0)
        t, q, n = self.t, self.t // 4, 0
        for y in self.grid(H):
            for x in self.grid(W):
                np.copyto(x_rgb[0], rgb[y:y + t, x:x + t].transpose(2, 0, 1), casting="unsafe")
                x_rgb *= 1 / 255.0
                x_rgb -= MEAN
                x_rgb /= STD
                if thermal is not None:                    # slab thermal: [difference from patch median, level]
                    tc = thermal[y // 4:y // 4 + q, x // 4:x // 4 + q]
                    x_th[0, 1] = tc
                    x_th[0, 0] = tc - np.median(tc)
                if lidar is not None:                      # slab LiDAR: [canopy height m, returns per m2 / 300]
                    x_li[0] = lidar[:, y // 4:y // 4 + q, x // 4:x // 4 + q]
                out = self.m.run()
                np.multiply(out[0, 1], self.win, out=self.tmp)
                prob[y:y + t, x:x + t] += self.tmp
                wsum[y:y + t, x:x + t] += self.win
                n += 1
        np.divide(prob, wsum, out=prob)
        if self.k != 1.0:                                  # stage prior: p*k / (p*k + 1 - p)
            prob *= self.k / (1 + prob * (self.k - 1))
        return prob[:h, :w], n


def patches(prob, thr, min_px):
    """Connected problem areas -> (outline in map pixels, pixel count, mean probability, bbox, mask)."""
    mask = (prob >= thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < min_px:
            continue
        sub = (lab[y:y + h, x:x + w] == k).astype(np.uint8)
        cs = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5, True)[:, 0, :].astype(np.float64)
        if len(c) < 3:
            c = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
        yield c + (x, y), area, float(cv2.mean(prob[y:y + h, x:x + w], mask=sub)[0]), (x, y, w, h), sub


def expected_low_cm(cfg, dat):
    """Lower bound of the documented plant height at this DAT (02 docs, Kharif table), inside 30-120 DAT only."""
    tab = cfg.get("expected_height_cm_by_dat") or {}
    days = sorted(int(d) for d in tab)
    if dat is None or not days or not days[0] <= dat <= days[-1]:
        return None
    return float(np.interp(dat, days, [tab[str(d)][0] for d in days]))


def camera_for(w, h, args):
    c = json.loads(Path(args.camera_json).read_text()) if args.camera_json else {}
    if "fx" not in c:
        c["fx"] = (c["focal_mm"] / c["sensor_w_mm"] * w if "focal_mm" in c
                   else (w / 2) / math.tan(math.radians(args.hfov / 2)))
    c.setdefault("fy", c["fx"])
    c.setdefault("cx", w / 2)
    c.setdefault("cy", h / 2)
    return c


def process_frame(name, rgb, thermal, lidar, pose, pipe, args, cfg):
    """One frame -> GeoJSON features. The frame is rescaled to the ground resolution the model was trained at."""
    h, w = rgb.shape[:2]
    cam = camera_for(w, h, args)
    gsd = pose["alt_agl"] / cam["fx"]                      # metres per frame pixel, nadir
    s = gsd / (args.train_gsd_cm / 100) if args.match_gsd else 1.0
    s = 1.0 if abs(s - 1) < 0.05 else s
    if s != 1.0:
        size = (max(1, round(w * s)), max(1, round(h * s)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        q = (max(1, size[0] // 4), max(1, size[1] // 4))
        thermal = None if thermal is None else cv2.resize(thermal, q, interpolation=cv2.INTER_LINEAR)
        lidar = None if lidar is None else np.stack([cv2.resize(c, q, interpolation=cv2.INTER_LINEAR) for c in lidar])
    prob, ntiles = pipe(rgb, thermal, lidar)
    gm = gsd / s                                           # metres per map pixel
    low = expected_low_cm(cfg, args.dat) if lidar is not None else None
    feats, stamp = [], time.strftime("%Y-%m-%dT%H:%M:%S")
    for poly, area, conf, (x, y, bw, bh), sub in patches(prob, args.threshold, args.min_m2 / (gm * gm)):
        lat, lon = pixels_to_latlon(poly[:, 0] / s, poly[:, 1] / s, pose, cam)
        ring = [[round(float(a), 7), round(float(b), 7)] for a, b in zip(lon, lat)]
        m = cv2.moments(sub, binaryImage=True)
        clat, clon = pixels_to_latlon((x + m["m10"] / m["m00"]) / s, (y + m["m01"] / m["m00"]) / s, pose, cam)
        props = {"problem": pipe.cls, "file": name, "time": stamp, "area_m2": round(area * gm * gm, 2),
                 "confidence": round(conf, 3), "needs_check": bool(conf < args.check_below),
                 "lat": round(float(clat), 7), "lon": round(float(clon), 7), "dat": args.dat,
                 "in_stage_window": pipe.in_window}
        if lidar is not None:                              # canopy height inside the patch from the LiDAR layer
            box = lidar[0, y // 4:(y + bh) // 4 + 1, x // 4:(x + bw) // 4 + 1]
            m4 = cv2.resize(sub, (box.shape[1], box.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if m4.any():
                hgt = float(np.median(box[m4]))
                props["canopy_height_m"] = round(hgt, 2)
                if low is not None:
                    props["below_expected_height"] = bool(hgt * 100 < low)
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
                      "properties": props})
    return feats, ntiles


# ------------------------------------------------------------------ frames in, patches out
class LatestQueue:
    """Bounded frame queue. drop=True (live): a new frame pushes out the oldest, so lag never builds up and memory
    stays at `size` frames; drop=False (a recorded folder): the reader waits instead, nothing is skipped."""
    def __init__(self, size=2, drop=True):
        self.q, self.drop, self.dropped = queue.Queue(maxsize=size), drop, 0

    def put(self, item):
        if not self.drop or item is None:
            self.q.put(item)
            return
        while True:
            try:
                self.q.put_nowait(item)
                return
            except queue.Full:
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def get(self):
        return self.q.get()


_SENSORS = {}


def sensors_in_use(args):
    """Which optional layers to feed at this flight's DAT, from notebook 06's sensor plan (--sensor-plan: sensor_plan.json
    or scout_stage_rgb_config.json). Without a plan or a DAT both are used. A layer marked 'off' is left out (its present
    flag stays 0), e.g. thermal while open water fills the frame, LiDAR while the crop is shorter than its noise."""
    if "use" in _SENSORS:
        return _SENSORS["use"]
    use, note = {"thermal": True, "lidar": True}, "no sensor plan"
    if getattr(args, "sensor_plan", None) and args.dat is not None:
        plan = json.loads(Path(args.sensor_plan).read_text(encoding="utf-8")).get("sensor_plan", {})
        hit = next(((s, p) for s, p in plan.items() if p.get("dat") and p["dat"][0] <= args.dat <= p["dat"][1]), None)
        if hit:
            s, p = hit
            use = {"thermal": p.get("thermal") != "off", "lidar": p.get("lidar") != "off"}
            note = f"DAT {args.dat} = {s}: thermal {p.get('thermal')}, LiDAR {p.get('lidar')}"
        else:
            note = f"DAT {args.dat} is outside the plan's stages: all layers used"
    print(f"[sensors] {note}")
    _SENSORS["use"] = use
    return use


def load_layers(path, args):
    """Optional co-registered layers for a frame: <stem>_thermal.npy (H/4 x W/4 index) and <stem>_lidar.npy
    (2 x H/4 x W/4: canopy height m, returns per m2 / 300) in --layers-dir."""
    if not args.layers_dir:
        return None, None
    use = sensors_in_use(args)
    th, li = Path(args.layers_dir) / f"{path.stem}_thermal.npy", Path(args.layers_dir) / f"{path.stem}_lidar.npy"
    thermal = np.load(th).astype(np.float32) if (use["thermal"] and th.exists()) else None
    lidar = np.load(li).astype(np.float32) if (use["lidar"] and li.exists()) else None
    if lidar is not None and lidar.ndim == 2:
        lidar = np.stack([lidar, np.zeros_like(lidar)])
    return thermal, lidar


def reader(args, fq, stop, defaults):
    """Producer thread: decodes frames and their pose while the model works on the previous one."""
    try:
        if args.camera is not None:
            src = int(args.camera) if args.camera.isdigit() else args.camera
            cap = cv2.VideoCapture(src, cv2.CAP_GSTREAMER if "!" in args.camera else cv2.CAP_ANY)
            k = 0
            while not stop.is_set():
                ok, bgr = cap.read()
                if not ok:
                    break
                pose = dict(defaults)
                if args.live_pose:                         # written by the autopilot bridge (MAVLink), latest fix
                    try:
                        pose.update(json.loads(Path(args.live_pose).read_text()))
                    except (OSError, ValueError):
                        pass
                fq.put((f"cam_{k:06d}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None, None, pose))
                k += 1
            cap.release()
        else:
            telemetry, seen = load_telemetry(args.telemetry), set()
            while not stop.is_set():
                now = time.time()
                new = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT and p.name not in seen
                             and not p.stem.endswith("_layers") and now - p.stat().st_mtime > 0.5)
                for p in new:
                    if stop.is_set():
                        break
                    seen.add(p.name)
                    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    thermal, lidar = load_layers(p, args)
                    fq.put((p.name, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), thermal, lidar, read_pose(p, telemetry, defaults)))
                if not args.watch:
                    break
                time.sleep(0.3)
    finally:
        fq.put(None)


class Sink:
    """Patches go straight to disk: <out>.jsonl, one line per patch, flushed every frame and fsync'd every 20 frames
    (a power cut on landing loses at most a few frames). finish() streams it into <out>.geojson."""
    def __init__(self, out, append=False):
        out = Path(out)
        out = out.with_suffix("") if out.suffix in (".geojson", ".jsonl", ".json") else out
        self.jsonl, self.geojson = Path(f"{out}.jsonl"), Path(f"{out}.geojson")
        self.jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.f, self.n, self.frames = self.jsonl.open("a" if append else "w", encoding="utf-8"), 0, 0

    def write(self, feats):
        for ft in feats:
            self.f.write(json.dumps(ft) + "\n")
        self.n += len(feats)
        self.frames += 1
        self.f.flush()
        if self.frames % 20 == 0:
            os.fsync(self.f.fileno())

    def finish(self):
        self.f.close()
        with self.geojson.open("w", encoding="utf-8") as g, self.jsonl.open(encoding="utf-8") as f:
            g.write('{"type": "FeatureCollection", "features": [\n')
            first = True
            for line in f:
                if line.strip():
                    g.write(("" if first else ",\n") + line.strip())
                    first = False
            g.write("\n]}\n")


class Stats:
    def __init__(self):
        self.ms = collections.deque(maxlen=300)            # rolling window: fixed size
        self.frames = self.tiles = self.skipped = 0
        self.t0, self.rss0, self.rss_max, self.avail_min = time.time(), None, 0.0, float("inf")

    def add(self, ms, tiles, rss, avail):
        self.ms.append(ms)
        self.frames += 1
        self.tiles += tiles
        if self.frames == 5:
            self.rss0 = rss                                # baseline after warm-up
        self.rss_max, self.avail_min = max(self.rss_max, rss), min(self.avail_min, avail)

    def line(self, rss, avail, dropped):
        a = np.array(self.ms)
        grow = f" ({rss - self.rss0:+.0f} since frame 5)" if self.rss0 else ""
        return (f"[stats] {self.frames} frames | {self.frames / max(time.time() - self.t0, 1e-6):.2f} fps | frame p50 "
                f"{np.percentile(a, 50):.0f} ms, p95 {np.percentile(a, 95):.0f} ms | {self.tiles / self.frames:.1f} tiles/frame"
                f" | dropped {dropped}, skipped for memory {self.skipped} | RSS {rss:.0f} MB{grow} | free {avail:.0f} MB")


def load_cfg(args):
    stem = Path(args.model).stem.replace("_fp16", "")     # scout_real_pipeline[_pmp]_fp16.engine -> its config
    p = Path(args.config) if args.config else Path(args.model).with_name(f"{stem}_config.json")
    if not p.exists():
        p = Path(args.model).with_name("scout_real_pipeline_config.json")
    cfg = json.loads(p.read_text()) if p.exists() else {}
    if args.train_gsd_cm is None:
        args.train_gsd_cm = float(cfg.get("gsd_cm_train", 2.4))
    return cfg


def defaults_from(args):
    return dict(lat=args.lat, lon=args.lon, alt_agl=args.alt, yaw=args.yaw, pitch=-90.0, roll=0.0)


def cmd_run(args):
    cfg = load_cfg(args)
    cv2.setNumThreads(2)
    model = load_model(args.model, args.device, args.threads)
    pipe = SlabPipeline(model, cfg, args.dat, args.overlap)
    print(f"[model] {model.name}; tile {pipe.t} px, stride {pipe.stride} px; problem '{pipe.cls}'; frames rescaled to "
          f"{args.train_gsd_cm:.2f} cm/px" + ("" if args.match_gsd else " (off)"))
    if args.dat is not None:
        print(f"[stage] DAT {args.dat}: {pipe.cls} is {'inside' if pipe.in_window else 'outside'} its documented window"
              + ("" if pipe.in_window else f"; its probability is weighted by {pipe.k}"))
    live = args.watch or args.camera is not None
    fq, stop = LatestQueue(2, drop=live), threading.Event()
    th = threading.Thread(target=reader, args=(args, fq, stop, defaults_from(args)), daemon=True)
    th.start()
    sink, st, last_warn = Sink(args.out, args.append), Stats(), 0.0
    try:
        while True:
            item = fq.get()
            if item is None:
                break
            name, rgb, thermal, lidar, pose = item
            rss, avail = mem_mb()
            if avail < args.min_free_mb:                   # never push the Jetson into the out-of-memory killer
                st.skipped += 1
                if time.time() - last_warn > 10:
                    print(f"[memory] only {avail:.0f} MB free (< {args.min_free_mb}); skipping frames until it recovers")
                    last_warn = time.time()
                continue
            t0 = time.perf_counter()
            feats, ntiles = process_frame(name, rgb, thermal, lidar, pose, pipe, args, cfg)
            sink.write(feats)
            st.add(1000 * (time.perf_counter() - t0), ntiles, rss, avail)
            if st.frames % args.log_every == 0:
                print(st.line(rss, avail, fq.dropped))
            if args.max_frames and st.frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("[stop] interrupted; closing files")
    finally:
        stop.set()
        sink.finish()
    if st.frames:
        print(st.line(*mem_mb(), fq.dropped))
    print(f"[done] {sink.n} patches from {st.frames} frames -> {sink.geojson} (+ {sink.jsonl.name})")


def bench_frames(args):
    if args.images:
        paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT and not p.stem.endswith("_layers"))
        for k in range(args.frames):
            p = paths[k % len(paths)]
            yield p.name, cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    else:
        w, h = (int(v) for v in args.size.lower().split("x"))
        rng = np.random.default_rng(0)
        base = rng.integers(40, 200, (h, w, 3), dtype=np.uint8)
        for k in range(args.frames):
            yield f"synthetic_{k:05d}", np.roll(base, k * 7, axis=1)


def cmd_bench(args):
    """Same code path as a flight (tiling, model, outlines, geotags), no files written; reports speed and whether
    memory stayed flat."""
    cfg = load_cfg(args)
    cv2.setNumThreads(2)
    model = load_model(args.model, args.device, args.threads)
    pipe = SlabPipeline(model, cfg, args.dat, args.overlap)
    print(f"[model] {model.name}; tile {pipe.t} px")
    rss_start, _ = mem_mb()
    st, npatch, tile_ms = Stats(), 0, []
    for name, rgb in bench_frames(args):
        pose = defaults_from(args)
        t0 = time.perf_counter()
        feats, ntiles = process_frame(name, rgb, None, None, pose, pipe, args, cfg)
        ms = 1000 * (time.perf_counter() - t0)
        rss, avail = mem_mb()
        st.add(ms, ntiles, rss, avail)
        tile_ms.append(ms / max(ntiles, 1))
        npatch += len(feats)
        if st.frames % args.log_every == 0:
            print(st.line(rss, avail, 0))
    rss, avail = mem_mb()
    a = np.array(st.ms)
    grow = rss - (st.rss0 or rss)
    print(f"\n[bench] {st.frames} frames, {st.tiles / st.frames:.1f} tiles per frame, {npatch} patches")
    print(f"[bench] per tile {np.median(tile_ms):.1f} ms | per frame p50 {np.percentile(a, 50):.0f} ms, p95 "
          f"{np.percentile(a, 95):.0f} ms | {1000 / np.mean(a):.2f} frames/s")
    print(f"[bench] RSS: start {rss_start:.0f} MB, after 5 frames {st.rss0 or rss:.0f} MB, end {rss:.0f} MB, max "
          f"{st.rss_max:.0f} MB | lowest MemAvailable {st.avail_min:.0f} MB")
    print(f"[bench] memory after warm-up grew {grow:+.0f} MB over {st.frames - 5} frames -> "
          + ("flat (OK)" if grow < 25 else "GROWING, check before flying"))


def cmd_check(args):
    """FP16 engine (or any model) against the FP32 ONNX on the same frames: probability difference and mask agreement."""
    cfg = load_cfg(args)
    a, b = load_model(args.model, args.device), OrtModel(args.onnx, "cpu")
    pa, pb = SlabPipeline(a, cfg), SlabPipeline(b, cfg)
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT and not p.stem.endswith("_layers"))
    diffs, ious = [], []
    for p in paths[:args.n]:
        rgb = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x = pa(rgb)[0].copy()
        y = pb(rgb)[0]
        diffs.append(float(np.abs(x - y).max()))
        u, v = x >= 0.5, y >= 0.5
        ious.append(float((u & v).sum() / max((u | v).sum(), 1)) if (u | v).any() else 1.0)
        print(f"{p.name}: max |dp| {diffs[-1]:.4f}, mask IoU vs FP32 {ious[-1]:.4f}")
    ok = np.median(ious) > 0.97
    print(f"[check] {len(diffs)} frames: worst max |dp| {max(diffs):.4f}, median mask IoU {np.median(ious):.4f} -> "
          + ("OK to fly" if ok else "differs from FP32: rebuild without --fp16 or keep LayerNorm in FP32"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help=".engine (TensorRT) or .onnx")
    common.add_argument("--config", default=None, help="scout_real_pipeline_config.json (default: next to the model)")
    common.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"], help="for .onnx models")
    common.add_argument("--threads", type=int, default=0, help="CPU threads for onnxruntime (0 = default)")
    common.add_argument("--dat", type=int, default=None, help="days after transplanting: applies the stage prior")
    common.add_argument("--overlap", type=float, default=0.25)
    common.add_argument("--threshold", type=float, default=0.5)
    common.add_argument("--min-m2", type=float, default=0.5, dest="min_m2", help="smallest patch reported")
    common.add_argument("--check-below", type=float, default=0.65, dest="check_below",
                        help="patches with mean probability below this get needs_check = true (human review)")
    common.add_argument("--train-gsd-cm", type=float, default=None, dest="train_gsd_cm",
                        help="ground resolution the model was trained at (default: from the config, else 2.4)")
    common.add_argument("--no-match-gsd", action="store_false", dest="match_gsd", help="do not rescale frames")
    common.add_argument("--hfov", type=float, default=61.2, help="camera horizontal field of view, deg")
    common.add_argument("--camera-json", default=None, dest="camera_json", help="fx, fy, cx, cy or focal_mm, sensor_w_mm")
    common.add_argument("--log-every", type=int, default=20, dest="log_every")
    for k, v in (("lat", 17.32), ("lon", 78.40), ("alt", 20.0), ("yaw", 0.0)):
        common.add_argument(f"--{k}", type=float, default=v, help=f"fallback {k} when a frame has no pose")
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--images", default=None, help="folder of frames (DJI JPEGs carry GPS + altitude + gimbal angles)")
    r.add_argument("--camera", default=None, help="camera index or GStreamer pipeline (with --live-pose)")
    r.add_argument("--live-pose", default=None, dest="live_pose", help="JSON file the autopilot bridge keeps updated")
    r.add_argument("--layers-dir", default=None, dest="layers_dir", help="<stem>_thermal.npy / <stem>_lidar.npy")
    r.add_argument("--sensor-plan", default=None, dest="sensor_plan",
                   help="notebook 06's sensor_plan.json: with --dat, leaves out thermal / LiDAR at stages marked 'off'")
    r.add_argument("--telemetry", default=None, help="CSV: file, lat, lon, alt_agl, yaw, pitch, roll")
    r.add_argument("--watch", action="store_true", help="keep following the folder (live; drops frames if behind)")
    r.add_argument("--out", default="scout_flight")
    r.add_argument("--append", action="store_true", help="add to an existing <out>.jsonl (e.g. after a restart mid-flight)")
    r.add_argument("--max-frames", type=int, default=0, dest="max_frames")
    r.add_argument("--min-free-mb", type=int, default=600, dest="min_free_mb")
    r.set_defaults(func=cmd_run)
    b = sub.add_parser("bench", parents=[common])
    b.add_argument("--images", default=None, help="frames to cycle through (default: synthetic)")
    b.add_argument("--frames", type=int, default=200)
    b.add_argument("--size", default="1920x1440", help="synthetic frame size")
    b.set_defaults(func=cmd_bench)
    c = sub.add_parser("check", parents=[common])
    c.add_argument("--onnx", required=True)
    c.add_argument("--images", required=True)
    c.add_argument("-n", type=int, default=10)
    c.set_defaults(func=cmd_check)
    args = ap.parse_args()
    if args.cmd == "run" and not (args.images or args.camera is not None):
        ap.error("run needs --images or --camera")
    args.func(args)


if __name__ == "__main__":
    main()
