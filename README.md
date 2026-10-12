# SCOUT: drone pest and disease detection for paddy (IGSTC-WISER)

Code for SCOUT, the AI-enabled scout drone for real-time pest detection and geotagging in paddy. The models take a
**slab** per ground patch: an RGB layer, a thermal layer and a LiDAR layer, with a flag for each sensor that was on.
Each notebook is a [marimo](https://marimo.io) notebook (`.py`) that runs on [molab](https://molab.marimo.io). The
`ipynb/` folder has the same notebooks as Jupyter files **with the outputs of the last run saved in them**, so they can
be read on GitHub like a Colab notebook.

| Notebook | Data | What it tests | Read it with outputs |
|---|---|---|---|
| `04_scout_real_slabs.py` | 7 public datasets (drone RGB + thermal, drone weedy-rice tiles with GPS, drone LiDAR, leaf and pest photos) | Traditional models vs the proposed fusion model (P1) on real data; weedy rice mapped to GPS; the team's PMP-DACIS pruning for the Jetson; is the accuracy real? | [`ipynb/04_scout_real_slabs.ipynb`](ipynb/04_scout_real_slabs.ipynb) |
| `05_tihan_hyderabad_multispectral.py` | TiHAN's MicaSense RedEdge flight over Rajendranagar, Hyderabad (17 Sep 2019) | Can an RGB camera find what the multispectral bands see, on parts of the plot never trained on; geotags tested on held-out capture pairs, shown over satellite imagery | code only (see *Data*) |
| `06_impact_multistage_paddy.py` | IMPaCT-UAV (IIT Tirupati, Vijayawada, Kharif 2025, nursery to harvest) | Growth stage from one drone photo on a field and on a flight date never seen; which sensor to switch on at each stage | code only (not run yet) |

## Latest results (notebook 04, molab run of 6 Oct 2026, RTX PRO 6000, 51 min)

| Task | Best traditional | P1 (proposed) |
|---|---|---|
| Blast grade from drone RGB + thermal (macro-F1, 5 seeds) | 0.779 (late fusion) | **0.903 ± 0.027** |
| Same, thermal camera off at test time | 0.581 (early fusion) | **0.893** |
| Weedy rice on drone tiles (IoU) | 0.711 (ResNet-34) | **0.798** |
| Weedy rice on a flight date never seen (IoU) | 0.666 | **0.741** |
| 10 rice pests incl. brown planthopper (accuracy) | 0.762 | **0.866** (BPH F1 0.740) |
| Paddy Doctor, 8 leaf diseases (accuracy) | 0.975 | 0.976 (a tie) |
| Same models on another dataset (Odisha photos, 4 diseases) | 0.266 | **0.515** |
| 70% of the encoder's MLP weights pruned (IoU) | L1 0.771, random 0.787 | PMP-DACIS 0.786 |

How much of the other sensors RGB can stand in for, on held-out slabs: thermal R² 0.11, canopy height R² 0.30. The rest
is what only a real thermal camera or LiDAR measures. The full write-up is
[`results/scout_real_outputs/ANALYSIS.md`](results/scout_real_outputs/ANALYSIS.md).

## How the notebooks check that the accuracy is real

- **Held-out tests that are hard on purpose:** whole blocks of a plot never trained on (05), a flight date never seen
  (04 C, 06), a field never seen (06), photos from another dataset (04 G), and an audit of near-copies between training
  and test photos (04 G).
- **Fit check on every training run (new, 12 Oct).** Each epoch logs the score on clean training images next to the
  validation score; training stops when validation stops improving. After training:
  - **overfitting** = the train score is more than 0.10 above validation at the kept epoch, or validation peaked in the
    first half and the curves parted after it;
  - **underfitting** = the model does not fit even its training images (macro-F1 below 0.80, IoU below 0.55).
  - A run that fails is retrained once from the same start. Overfitting gets the regularisation used in COCO and
    ImageNet training: MixUp / CutMix (copy-paste of boxes with their masks for segmentation), a moving average of
    the weights (EMA) and stronger weight decay. Underfitting gets 1.5x the epochs. The better validation score is kept,
    and the table `G_fit_check.csv` (`fit_check.csv` in 05 and 06) says what happened to each run.
  - The random forest in 05 gets the same check; its remedy is shallower trees.
- **Methods that did not change any answer were removed** (after the 6 Oct run): YOLO26-cls (tied EfficientNet), the
  separate LiDAR part D (the same question as part S), the frozen-encoder ablations, the retrain on synthetic thermal
  and LiDAR layers, and in 05 the ResNet-34 CNN. Each removal is noted in the code with the numbers that justified it.

## Geotagging

Each detected patch is outlined and turned into lat/lon with the frame's GPS position, the camera heading and the ground
size of a pixel. Heading and pixel size are **measured** by matching overlapping frames (ORB features + RANSAC): where
one frame's centre lands in the next, compared with the GPS step between them. Outputs: GeoJSON, CSV and KML (opens in
Google Earth and QGIS).

**Train / test for the geotags (new, 12 Oct).** A ground point seen in two overlapping frames should get the same
coordinates from each. The corrections are fitted on some frame pairs and scored on others:

- **05:** heading offset and pixel size are fitted on four runs of the flight and scored on the fifth, in turn. The map
  uses whichever correction has the lowest error on held-out pairs. On the TiHAN flight: 0.69 m median as recorded,
  **0.62 m** with the measured heading and scale (the heading offset alone does not help).
- **04:** the heading of each frame comes from its other neighbours, and the pixel size from the *other* flights.
  On the 6 Oct run, the old north-up assumption gave 9.4 m and the measured heading + scale 0.42 m (median). The
  held-out version runs from the next run.
- **Where the tags land:** a picture of the tags over satellite imagery (Esri World Imagery, OpenStreetMap as fallback;
  no key needed): `analysis/geotag_satellite.png` (05) and `analysis/C_geotag_satellite.png` (04).

These numbers measure how well frames agree with each other. The absolute position also carries the drone's GPS error
(a few metres without RTK).

**Open-source tools that can do better, and where each fits:**

| Tool | What it gives | Where it fits in SCOUT |
|---|---|---|
| OpenDroneMap / WebODM (uses OpenSfM) | Orthomosaic, surface model and camera poses from bundle adjustment; supports ground control points and MicaSense multispectral | After a flight: the reference to check our tags against; with 4-5 ground control points, centimetre-level maps |
| COLMAP (pycolmap) | Structure from motion with GPS priors | A lighter alternative to ODM for checking frame poses |
| RTKLIB | Post-processed GPS (PPK) from the drone's raw GNSS log and a base station | Centimetre positions without an RTK radio link, if the drone logs raw GNSS |
| QGIS | Opens the GeoJSON / KML over satellite basemaps; measures distances | Visual checks in the field office |
| pyproj, rasterio, shapely | Coordinate maths, outlines, file formats | What the notebooks and the Jetson runtime use now |

In flight, the Jetson keeps the direct method (GPS + heading + pixel size; milliseconds per frame). An RTK or PPK GPS
improves the absolute accuracy far more than any software step. Bundle adjustment (ODM, COLMAP) is for checking after
the flight, not for live use.

## Run it

- **molab:** open a notebook, choose **Run all** once. 04 downloads about 6 GB of public data (no login or token).
  At the end, press the two download buttons (results zip, models zip).
- **On the PC:** `python tools/fetch_results.py` unpacks the zips into `results/` and `scout_*_models/`, checks every
  file, archives the run it replaces and rebuilds `ipynb/<notebook>.ipynb` with the new outputs.
  `python tools/export_ipynb.py` does only the last step.
- **05** reads `tihan_pack.zip` (135 MB, made on the PC from the raw TIFFs). Share it on Google Drive as "Anyone with the
  link", keep the link private, and paste it into `_TIHAN_PACK_URL` in the settings cell.
- **06** reads `impact_pack.zip`: run `SCOUT_IMPACT_DIR="<folder with Field001_3acres, Field002_2acres>" python
  06_impact_multistage_paddy.py` on a PC that sees the IMPaCT folders, then upload the pack. The transplanting date (12 July
  2025, from the dataset paper's crop calendar) is built in; `Field_Records.xlsx` or `transplant_dates` override it.
- **Settings** go through `SCOUT_CFG`, e.g. `SCOUT_CFG='{"parts": "AC", "fit_guard": false}'`. Without a GPU the
  notebooks run a small smoke test (tiny encoder, 1 epoch) whose scores mean nothing.

## Data

- **04 (downloaded by the notebook):** rice blast drone RGB + thermal (figshare 30585938); weedy-rice drone tiles
  (Project-AgML, Mekong Delta); Paddy Doctor (Petchiammal et al. 2023); VineLiDAR; Rice Pest Dataset (Quach et al. 2024,
  Zenodo 8418217); PaddyNet leaf colour chart; rice false smut (Mendeley gpsft4c2zy); Odisha rice leaf diseases
  (Project-AgML, test only). Credits and sizes are in the notebook's first cell.
- **05:** TiHAN's flight `paddy_season4_RededgeMultispectral_20190917_05m`. The licence is not stated, so nothing made
  from it (figures, tables, models) is in this repository until TiHAN agrees. `tools/export_ipynb.py` writes 05 as code
  only unless `--allow-tihan` is given.
- **06:** IMPaCT-UAV-MsRGB, IEEE DataPort 10.21227/475s-fq42 (Sukanya et al., arXiv 2601.01084), CC BY 4.0.

## Jetson runtime (`jetson/`)

- `scout_controller.py` decides the crop stage from the first frames and switches thermal and LiDAR by the sensor plan.
- `scout_pipeline_infer.py` runs the exported model (TensorRT FP16 or ONNX): frame → tiles → problem map → outlines →
  lat/lon, written as GeoJSON lines.
- Memory stays flat on the Orin Nano 8 GB: fixed buffers, a 2-frame queue, and a free-RAM watchdog.
- `README.md` in that folder covers setup and the memory and time budgets.

## Folder

| Path | What it is |
|---|---|
| `04_*.py`, `05_*.py`, `06_*.py` | The marimo notebooks (the source) |
| `ipynb/` | The same notebooks as Jupyter files with the last run's outputs saved in them |
| `results/scout_real_outputs/` | Tables, figures, geotags and `ANALYSIS.md` of notebook 04's last run |
| `jetson/` | Flight runtime and controller for the Jetson Orin Nano |
| `tools/` | `fetch_results.py`, `export_ipynb.py`, `export_dataset_review.py` |

Not in the repository: the datasets, the trained models (`scout_*_models/`, ONNX), and anything made from TiHAN's flight.

## Checked on the PC on 12 Oct 2026 (CPU, small settings: the scores mean nothing, the code paths do)

- `marimo check` passes for 04, 05 and 06.
- **The fit guard** on purpose-made cases: random labels (overfitting → MixUp/CutMix + EMA retrain, kept when better),
  a model too small for its task (underfitting → longer retrain), runs without a validation set, and part P's fixed
  budget (left unchecked).
- **05 end to end on the real TiHAN data** (tiny encoder, 3 epochs), including the geotag train / test, the satellite
  picture, the KML and the results zip. The ONNX export needs `onnx` and `onnxscript`, which molab has.
- **04's satellite map** on the 6 Oct run's 148 test tiles and 967 patches: the tags land on the rice fields of each
  flight date.
- **06's new-date split and fit guard** on synthetic data. The real IMPaCT run is still to come.
- `tools/export_ipynb.py` writes valid notebooks; 04 gets 40 outputs from the 6 Oct run (9 figures, the tables and the findings).
