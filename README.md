# SCOUT: does a thermal camera help a drone find weeds and pests in young paddy?

SCOUT is the scouting drone of an Indo-German project on paddy. It carries a colour camera, a thermal camera and a
LiDAR. A thermal camera costs weight, power and money, so before flying it we tested whether it actually helps a deep
network find weeds in young rice, and whether it helps spot fall armyworm damage on maize. This repository holds the
notebooks, the analysis scripts and the results behind those tests.

*Last updated: 27 December 2026.*

![SCOUT pipeline on paddy test photo 11](docs/pipeline.png)

## Results at a glance

| Question | Answer | Numbers |
|---|---|---|
| Does SCOUT beat a standard U-Net on paddy weeds? | Yes | weed IoU 0.236 against 0.161 (+0.075, 95% CI 0.051 to 0.102) |
| Where does that gain come from? | The DINOv3 colour encoder | +0.114 from the encoder; the edge path adds 0.000 |
| Does adding thermal help on paddy weeds? | No | colour only 0.228, colour + thermal 0.229; 90% CI of the difference −0.018 to +0.018 |
| Does any of ten thermal variants help? | No | best gains +0.006 to +0.010, every interval crosses zero |
| Does thermal help with fall armyworm on maize? | This data cannot say | every model AUC > 0.99, but background-only models score 0.98 too |

IoU is intersection over union for the weed class (shared area of prediction and truth over their combined area).
AUC is the area under the ROC curve (0.5 is chance, 1 is perfect).

### Weed maps on four test photos

The colour U-Net paints weed onto rice leaves and bright water (photos 97 and 67) and misses the weed in photo 75.
Both SCOUT networks keep the rice green. Photo 6 is the one case where the thermal input clearly helps.

![Prediction maps of the three networks](docs/maps.png)

### Every thermal design against colour alone

Left: the difference in weed IoU between each thermal design and the colour-only network (thick bar 90%, thin bar
95%). The grey band is the ±0.02 equivalence margin. Right: per plant, temperature separates weed from rice
(AUC 0.847), but once colour and leaf shape are known it adds 0.001.

![Thermal designs and plant-level test](docs/thermal_tests.png)

### Maize: near-perfect scores that mean nothing

All infested plants were photographed on 8 November 2023 and all healthy ones on 9 and 11 November. The networks learn
the day, not the insect. With every leaf pixel blanked out, they still score 0.98, and the capture hour alone gives
0.998. Infested leaves were in fact slightly cooler (median 30.7 °C against 31.6 °C).

![Maize pairs and the background-only inputs](docs/maize.png)

| Input | Colour | Thermal | Colour + thermal |
|---|---|---|---|
| Full photo | 0.995 | 0.997 | 0.993 |
| Leaf pixels only | 0.992 | 0.996 | 0.989 |
| Background only | 0.983 | 0.992 | 0.983 |
| Day check (healthy 9 Nov vs 11 Nov) | 0.595 | 0.668 | 0.627 |

<details>
<summary><b>How the 0.99 scores were checked</b></summary>

`maize/verify_maize.py` re-reads the 632 radiometric photos and the saved held-out predictions.

| Check | Result |
|---|---|
| AUC recomputed from the saved predictions | matches every reported value |
| Capture bursts split across folds | 0 of 179 |
| Near-duplicate photos across folds | none above 0.95 similarity |
| Mean colour of the photo (3 numbers), logistic regression | AUC 0.933 |
| Nearest thumbnail in another fold, no training | AUC 0.920 |
| Infested vs healthy 9 Nov, full-photo models | 1.000 |

So the scores are real held-out results, not leakage. They are high because the sessions differ in light and framing.
</details>

<details>
<summary><b>The data</b></summary>

- **Paddy:** [Visible-thermal database of rice field](https://doi.org/10.17632/9xg52j8tmw.3), Zamani and Baleghi,
  Mendeley Data, CC BY 4.0. 100 colour and thermal pairs (594 × 385) from Amol, Iran, three weeks after
  transplanting. The thermal photos are stored as colour pictures and are decoded back to °C from the hue and the
  range written in each file.
- **Maize:** [Thermal and RGB image dataset for fall armyworm](https://doi.org/10.6084/m9.figshare.28388018.v1),
  Sandhya et al., Figshare (`IFR.zip`, radiometric FLIR E8 files). No licence is stated on the record. 632 files keep
  the raw thermal reading, the calibration constants and the camera's own colour photo.

![Paddy pairs](docs/pairs.png)

![Evidence in the paddy data](docs/paddy_data.png)
</details>

<details>
<summary><b>The experiments</b></summary>

| Experiment | Notebook | Runs | What it asked |
|---|---|---|---|
| Pilot | `paddy/07_iran_rgb_thermal_weeds.py` | 35 | three U-Nets against SCOUT-Fusion, five folds |
| Exploratory | `paddy/08_iran_thermal_gain.py` | 195 | 13 models and variants, three seeds: where does the colour gain come from, can any thermal fix help |
| Confirmatory | `paddy/09_iran_claims.py` | 150 | five seeds, tests fixed in the code before the run: colour alone against fusion, three new thermal designs |
| Maize | `maize/10_maize_faw_thermal.py` | 270 | colour, thermal and fusion on full photo, leaf and background, plus a day check |

All runs use five-fold cross-validation. Intervals come from a bootstrap over photo groups and training seeds.
</details>

<details>
<summary><b>Run it</b></summary>

The notebooks are [marimo](https://marimo.io) files written for molab with a GPU. No account tokens are needed; the
datasets download on their own.

1. Open a notebook on molab, pick a GPU and choose **Run all**.
2. When it finishes, press **Download results (zip)**.
3. Unzip it into the matching `results/` folder here.

The scripts in `paddy/paper/code/` rebuild the figures and numbers from those results;
`python paddy/paper/code/make_graphs.py` redraws the graphs (the map figure also needs the dataset folder and the
prediction maps the notebooks write). The maize check runs on a laptop:
`python maize/verify_maize.py <IFR.zip> maize maize/results/scout_maize_faw_outputs`.
</details>

<details>
<summary><b>Names in the result files</b></summary>

The CSV files use short variant codes. These are the names used in the write-ups.

| Code | Name |
|---|---|
| T1, T2, T3 | U-Net with colour, colour + thermal stacked, thermal only |
| C0 (A1) | SCOUT-Colour |
| C1, C2 | SCOUT-Colour with a ResNet-34 encoder, without the edge path |
| F0 (P1) | original SCOUT-Fusion (absolute and relative temperature) |
| F0R (P1R) | SCOUT-Fusion (relative temperature) |
| F1 to F6, D1 | exploratory thermal fixes |
| G1, G2, G3 | local contrast, thermal-only head, all changes |
</details>

<details>
<summary><b>What is in this repository</b></summary>

```
paddy/                      weed segmentation on the Iran paddy pairs
  07_ 08_ 09_*.py           pilot, exploratory and confirmatory notebooks
  paper/code/               scripts for the figures, numbers and extra checks
  paper/figures/            the figures
  results/                  analysis tables and ANALYSIS.md of each run
maize/                      fall armyworm on the FLIR E8 maize photos
  10_maize_faw_thermal.py   notebook
  faw_decode.py             reads the radiometric FLIR files
  verify_maize.py           the checks on the 0.99 scores
  results/                  tables, figures and ANALYSIS.md
docs/                       images for this page
```

Prediction maps, per-run files and model weights are left out to keep the repository small; the notebooks write them
again. The earlier notebooks (04 to 06) and the Jetson runtime are on the `archive/previous` branch.
</details>

A paper and a book chapter on this work are in preparation.
