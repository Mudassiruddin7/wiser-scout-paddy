# SCOUT on the Jetson Orin Nano Super (8 GB)

| File | What it runs | Model from |
|---|---|---|
| `scout_pipeline_infer.py` | **the flight runtime**: frame → slab tiles (RGB, optional thermal and LiDAR) → problem map → patch outlines → lat/lon | notebook 04 (`scout_real_pipeline.onnx`, or the pruned `scout_real_pipeline_pmp.onnx` from part P) |
| `build_engine.sh` | turns the ONNX file into a TensorRT FP16 engine on the Jetson and times it | — |
| `scout.service` | starts the runtime at boot and restarts it if it stops | — |
| `scout_geo.py` | camera pixels → lat/lon on flat ground; frame pose from EXIF / DJI XMP or a telemetry CSV | — |
| `scout_edge_infer.py` | older RGB tile classifier with few-shot prototypes (section B; superseded, archived by `tools/cleanup_wiser.py`) | notebook 01 |

## A. Slab pipeline (notebook 04 model)

### 1. Prepare the Jetson (once)
- JetPack 6.2 or newer. It brings CUDA, TensorRT and its Python bindings, and the MAXN SUPER power mode.
- `sudo apt install python3-pip python3-opencv && pip3 install numpy pillow`. No PyTorch on the drone: TensorRT alone
  runs the model, which saves the memory PyTorch would take.
- Power: `sudo nvpmodel -q` shows the current mode; pick MAXN SUPER for flights (up to 25 W) and run `sudo jetson_clocks`
  before timing anything.
- For flights, turn off the desktop: `sudo systemctl set-default multi-user.target`. It frees the memory the desktop uses.

### 2. Copy the model and build the engine on the Jetson
From the notebook 04 run, `scout_real_models/`: `scout_real_pipeline.onnx`, `scout_real_pipeline.onnx.data`,
`scout_real_pipeline_config.json` (and the `_pmp` versions if part P ran). Copy `scout_pipeline_infer.py` and
`scout_geo.py` next to them. The same runtime also runs `scout_tihan_low_vigour.onnx` from notebook 05: same inputs,
tile 160 px.
```bash
./build_engine.sh scout_real_pipeline.onnx          # -> scout_real_pipeline_fp16.engine, then times it
```
An engine only runs on the GPU and TensorRT version it was built with, so always build it on the Jetson itself.

### 3. Check, measure, fly
```bash
# 1) FP16 engine vs FP32 ONNX on the same frames (must say "OK to fly")
python3 scout_pipeline_infer.py check --model scout_real_pipeline_fp16.engine --onnx scout_real_pipeline.onnx --images sample/
# 2) speed and memory over 300 frames, with tegrastats logging in a second terminal
tegrastats --interval 1000 --logfile tegra.log &
python3 scout_pipeline_infer.py bench --model scout_real_pipeline_fp16.engine --images sample/ --frames 300
# 3) a flight folder (DJI JPEGs carry GPS, height above take-off and gimbal angles), 30 days after transplanting
python3 scout_pipeline_infer.py run --model scout_real_pipeline_fp16.engine --images /data/flight01 --dat 30 --out flight01
# live: follow the folder the camera writes to (drops the oldest frame if the model falls behind)
python3 scout_pipeline_infer.py run --model scout_real_pipeline_fp16.engine --images /data/live --watch --dat 30
# live camera stream: GStreamer pipeline + the latest GPS fix in a JSON file kept updated by the autopilot bridge
python3 scout_pipeline_infer.py run --model scout_real_pipeline_fp16.engine --live-pose /run/scout/pose.json \
    --camera "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1920,height=1080 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=1"
```
Checks before a flight:
- `bench` reports memory growth after warm-up under 25 MB.
- The lowest free memory stays above 2 GB.
- The p95 frame time is shorter than the time between frames (see 5).

Thermal and LiDAR: put `<frame>_thermal.npy` (H/4 × W/4 thermal index) and `<frame>_lidar.npy` (2 × H/4 × W/4:
canopy height in m, returns per m² / 300) co-registered with the RGB frame in `--layers-dir`. The runtime switches
those branches on for that frame. A missing layer is simply marked absent; the model was trained for that.

### 4. Memory: why it stays flat, and the budget
The runtime:
- allocates the model's input and output buffers and the probability map once, and reuses them for every tile;
- holds at most 3 frames: 2 waiting in the queue plus the one being processed. Live, the oldest frame is dropped rather than stored;
- writes every patch to `<out>.jsonl` and flushes it each frame (fsync every 20 frames), so results never pile up in memory;
- checks `MemAvailable` before each frame and skips frames while it is under `--min-free-mb` (default 600). On the
  Jetson the GPU shares this RAM, so the out-of-memory killer never gets involved.

| Item | Size | Source |
|---|---|---|
| Model weights, FP16 engine | ≈ 58 MB (29.1 M parameters × 2 bytes) | notebook 04 part C |
| Pruned model weights (part P) | see `P_pruning.csv` of the run (params_M × 2 bytes) | notebook 04 part P |
| TensorRT activation memory | printed at start-up (`activation memory`) | the engine |
| Frames in memory | ≤ 3 × 36 MB for 12 MP frames | queue size |
| Probability map | ≈ 6 MB (a frame rescaled to 2.4 cm/px) | fixed |
| Results | 0, written to disk each frame | — |
| **Measured on a PC** (onnxruntime on the CPU, FP32 weights): whole process | **322 MB steady; +1 MB after 300 frames (2,700 tiles)** | `bench`, 30 Sep 2026 |
| CUDA and TensorRT libraries on the Jetson | several hundred MB, **not measured yet**: read it from `bench` + `tegrastats` | — |

The model uses a small share of the 8 GB. The two numbers that need the real Jetson are the CUDA/TensorRT share and the FP16 speed.

### 5. Real-time budget
Frames are rescaled to the ground resolution the model learned, 2.4 cm per pixel, so the work per frame depends on the
ground area covered, not on the camera's megapixels.

At 20 m height with a 61.2° lens, a 4:3 frame covers 23.7 × 17.7 m, which is 990 × 740 px at 2.4 cm/px. With 25% tile
overlap that is 12 tiles of 384 px. Flying at 5 m/s with 25% overlap between frames gives one frame every 2.7 s, so
**each tile must take under about 220 ms**.

Measured on a PC CPU (FP32, onnxruntime): 144 ms per tile. The Jetson GPU in FP16 should be well inside the budget, but
`bench` on the Jetson is the number to trust. The pruned model from part P needs fewer operations per tile; build its
engine the same way and compare.

### 6. Output
`<out>.jsonl` (streamed during the flight) and `<out>.geojson` (written at the end). Each patch record has:
- the polygon, `problem`, `area_m2`, `confidence` and `lat`/`lon`;
- `needs_check`: the mean probability is below `--check-below`, so a person should look;
- `dat` and `in_stage_window`: with `--dat`, a problem outside its documented vulnerability window has its probability
  down-weighted (weight 0.25, from the 02 documents);
- with LiDAR, `canopy_height_m` and `below_expected_height` against the documented height for that DAT.

### 7. Later: INT8
The 67 TOPS figure for the Orin Nano Super is INT8. FP16 comes first because it needs no calibration. INT8 needs about
500 calibration tiles and must pass `check` before it flies.

### Verified here (30 Sep 2026, PC, onnxruntime CPU, the molab-trained `scout_real_pipeline.onnx`)
- **Pruned model (run 2, part P):** 83 ms per tile against 144 ms for the full model, and the process takes 216 MB
  against 322 MB.
- **Same answers as the notebook.** On the 12 weedy-rice test tiles in `09_Dataset_Review`, the runtime gave the notebook's
  weedy-rice area per tile within a median 4.8% (tiling vs whole-tile inference). Area error against the ground truth
  was 29.8 m² per tile for the runtime vs 32.3 m² for the notebook. Patch positions agree with the notebook's GeoJSON to
  about 1 cm.
- **Memory flat:** 300 frames, RSS 321 → 322 MB.
- **Not verified here:** anything that needs the Jetson (TensorRT engine, FP16 accuracy, GPU speed). Run steps 2-3 on the
  Jetson.

## B. RGB tile classifier (notebook 01 model; superseded)

Kept for reference until the clean-up moves it to the archive. The flight runtime above no longer depends on it.

### 1. Prepare the Jetson
- JetPack 6.2 or newer (it also enables the higher "Super" power mode on Orin Nano; pick the MAXN mode with `nvpmodel`).
- Python packages: `numpy`, `opencv-python` (or the JetPack OpenCV), `pillow`, and an **onnxruntime-gpu** wheel built for your
  JetPack (TensorRT + CUDA providers). The Ultralytics NVIDIA Jetson guide lists working wheels:
  https://docs.ultralytics.com/guides/nvidia-jetson/
- Optional for boxes: `pip install ultralytics`.

### 2. Copy the models (from notebook 01 `scout_outputs/`)
```
edge_manifest.json  edge_backbone.onnx  [edge_backbone.onnx.data]  edge_prototypes.npz  yolo_det_best.pt
```
TensorRT engines are device-specific, so build them **on the Jetson**:
```bash
# classifier: onnxruntime builds and caches the TensorRT FP16 engine automatically on the first run (trt_cache/)
# optional explicit engine:
/usr/src/tensorrt/bin/trtexec --onnx=edge_backbone.onnx --saveEngine=edge_backbone_fp16.engine --fp16
# YOLO detector:
yolo export model=yolo_det_best.pt format=engine half=True imgsz=640
```

### 3. Camera intrinsics (`camera.json`)
Use your calibration (`fx, fy, cx, cy` in pixels), or `{"focal_mm": ..., "sensor_w_mm": ...}` and the script derives `fx`.
Wrong intrinsics give wrong positions, so calibrate once with a checkerboard (OpenCV `calibrateCamera`). The slab
runtime reads the same file with `--camera-json`.

### 4. Run
```bash
# process a folder of frames (DJI JPEGs carry GPS in EXIF and gimbal angles + relative altitude in XMP)
python3 scout_edge_infer.py run --manifest edge_manifest.json --images /data/flight01 \
    --camera camera.json --dat 72 --out flight01.geojson
# live: keep watching the folder the camera writes to; add --yolo yolo_det_best.engine for boxes
python3 scout_edge_infer.py run --manifest edge_manifest.json --images /data/live --watch --dat 72
# frames without metadata: give a telemetry CSV (file,lat,lon,alt_agl,yaw,pitch,roll) with --telemetry
```
Outputs: `flight01.geojson` (tile polygons with class, score, centroid lat/lon) and `flight01.jsonl` (one alert per line, for streaming
to the ground station).

### 5. Teach the drone a new pest in the field (few-shot, no retraining)
```bash
python3 scout_edge_infer.py add-class --manifest edge_manifest.json --name false_smut --images ./false_smut_photos
```
5-20 close photos are enough to add a prototype. `--healthy normal` sets which classes never raise alerts.
`--unknown-thr` labels tiles that match no prototype well as `unknown`; send those to an agronomist.

## Notes
- Geotagging assumes flat ground at take-off height (`alt_agl` = height above the field). Paddy fields are flat; on
  terraces, use the LiDAR DTM.
- Classifier tile size (`--tile`, default 448 px) should cover about 0.5-1 m of canopy. At 20 m altitude with a 12 mm lens
  on a 4/3" sensor, 448 px is about 2.4 m, so fly lower or use the zoom camera for lesion-level diseases (see the paddy
  guide, Table 4).
