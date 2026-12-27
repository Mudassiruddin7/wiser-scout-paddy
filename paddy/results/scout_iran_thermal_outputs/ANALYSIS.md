# Notebook 08 results: does the thermal camera help?

> **Correction (notebook 09, 22 Dec 2026).** The cold-photo explanation of the broken F0 run below is not supported.
> In notebook 09 no F0 run broke down (0 of 25), and making the whole scene 6 °C colder changed F0's weed IoU by
> less than 0.002. Treat that run as a rare training failure. Claim 1 was shown in notebook 09 instead: see
> `../scout_iran_claims_outputs/ANALYSIS.md`.

Run on molab, 22 Dec 2026: RTX PRO 6000, 173 min. 13 versions of the model, each trained 15 times (3 seeds × 5
folds), so 195 training runs in all. Score: weed IoU (intersection over union: the overlap between the predicted
weed pixels and the true weed pixels, from 0 to 1), with the test photos of all 5 folds pooled. Intervals come from a
two-level bootstrap (resampling both the photo groups and the seeds, 4,000 times); overlapping photo pairs are
resampled together.

## Answer in one paragraph

No version of the thermal fusion gave a measurable gain over the same network fed colour alone (C0). The
pre-registered claim that the published fusion model (F0) is as good as colour-only also failed, and for an
informative reason: one of its 15 training runs broke down on the coldest test photos and predicted about 12 times
too much weed. Turning off the thermal input of that same trained model fixed it. So on this dataset the thermal
camera adds no accuracy and adds one documented way to fail. The colour model's advantage over a traditional CNN
(convolutional neural network) comes from the DINOv3 colour encoder, not from the decoder, the edge path or thermal.

## The two pre-registered claims

| Claim | Test | Result | Verdict |
|---|---|---|---|
| H1: colour-only is as good as the published fusion model | F0 − C0, 90% interval inside ±0.02 | −0.053 (90%: −0.107 to +0.015) | not shown |
| H2: a fix makes thermal help | F1 to F5 − C0, Holm-corrected | +0.000 to +0.010, all Holm p = 1.00 | no measurable gain |

H2 in detail (95% intervals):

| Fix | What it changes | Weed IoU gain over C0 |
|---|---|---|
| F1 | no camera dropout in training | +0.007 (−0.013 to +0.025) |
| F2 | per-pair alignment without labels | −0.001 (−0.028 to +0.026) |
| F3 | ImageNet-pretrained thermal encoder | +0.010 (−0.013 to +0.036) |
| F4 | thermal also in the edge path | +0.000 (−0.018 to +0.018) |
| F5 | all four together | +0.005 (−0.014 to +0.025) |

The upper ends of these intervals rule out any thermal gain larger than about 0.025 to 0.036 weed IoU.

## Why H1 failed: one broken run

| F0 weed IoU per run | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| seed 7 | 0.179 | 0.206 | 0.315 | 0.231 | **0.060** |
| seed 1007 | 0.160 | 0.180 | 0.331 | 0.224 | 0.297 |
| seed 2007 | 0.166 | 0.196 | 0.300 | 0.218 | 0.282 |

- The run F0, seed 7, fold 5 marked 12.3 times as many weed pixels as there were (C0 on the same photos: 1.3 times).
  Most of the false weed sat on photos 96 to 100.
- Its validation score had looked normal (0.433), because the validation photos come from earlier in the session.
- With thermal switched off at test time, the same model scored 0.223 on that fold, which is normal.
- Fold 5's test photos are the coldest in the set. Lowest scene temperature, median per fold: 32, 33, 29, 32 and
  27.5 °C; photos 96 to 100 drop to 24 to 26 °C. The model's second thermal channel is absolute temperature
  ((T − 35) / 5), so these photos fall outside what that run had learned, and its thermal branch fired as "weed".
- None of the other 14 F0 runs, and none of the F1 to F5 runs, failed this way: none marked more than 3 times the
  true weed area on any fold (on fold 5 the highest among them was 2.8).

Checks run after the fact, so they are not part of the pre-registered test
(`paper/code/posthoc_sensitivity_08.py`):

| Data used | F0 − C0 | 90% interval | Within ±0.02? |
|---|---|---|---|
| all runs (as pre-registered) | −0.053 | −0.107 to +0.015 | no |
| folds 1 to 4 only (coldest fold left out) | +0.003 | −0.013 to +0.020 | yes |
| F0 with thermal off at test, all runs | +0.003 | −0.013 to +0.016 | yes |
| F4 (thermal in edge path), all runs | +0.000 | −0.015 to +0.015 | yes |

Dropping seed 7 instead leaves only two seeds, which widens every interval past ±0.02, so that check settles
nothing.

## What the colour side contributes

| Step | Weed IoU difference (95%) |
|---|---|
| traditional U-Net (T1) → SCOUT decoder + edge path, same ResNet-34 encoder (C1) | −0.039 (−0.056 to −0.022) |
| ResNet-34 → DINOv3 encoder (C1 → C0) | **+0.114 (+0.085 to +0.142)** |
| edge path removed (C0 → C2) | −0.000 (−0.022 to +0.019) |
| overall, traditional U-Net → C0 | **+0.075 (+0.051 to +0.102)** |

With the same encoder, the SCOUT decoder is worse than the U-Net decoder. The edge path neither helps nor hurts.
All of the gain comes from the DINOv3 encoder.

## The other review points

- **Thermal decoding.** Decoding with the camera's own colour bar instead of the hue rule: +0.001 (−0.015 to +0.017).
  The choice of decoding hides no gain.
- **Alignment.** Share of plant pixels matched within 3 px: fixed transform 70%, label-free per-pair 73%,
  label-assisted 75%. Even the label-assisted alignment, which a drone could not use, adds nothing: −0.001
  (−0.015 to +0.013) against the label-free one.
- **Photos where colour does worst** (the lowest third, 33 photos): F5 − C0 = +0.002 (−0.026 to +0.024). Thermal
  does not rescue the hard photos either.
- **Thermal alone**, scored in the colour view on pixels where both label sets agree: thermal-only U-Net (T3) 0.101
  against colour U-Net (T1) 0.134, a difference of −0.033 (−0.060 to −0.006). Thermal carries less weed
  information than colour.
- **Gate weights.** The fusion gives thermal a small weight, highest on water (F5: water 0.21, rice 0.12, weed
  0.13). It uses thermal mostly to find water, not weeds.
- **Thin weeds.** Weed recall by leaf half-width class, thinnest to widest: C0 0.38, 0.45, 0.45, 0.47, 0.32; F5
  0.36, 0.44, 0.43, 0.42, 0.31. Thermal does not help the thin leaves it was expected to help with.
- **Stability over seeds** (standard deviation of weed IoU): C0 0.011, F0 0.053, F5 0.004.

## Results by version (photos pooled, 3 seeds)

| Version | Weed IoU | Rice IoU | Spray patch precision | Rice false targets per photo | Weed plants reached | ms per image |
|---|---|---|---|---|---|---|
| T1 traditional U-Net, colour | 0.161 | 0.625 | 0.19 | 4.02 | 0.69 | 3.6 |
| T3 traditional U-Net, thermal only | 0.173* | 0.635* | 0.15 | 5.18 | 0.71 | 3.4 |
| **C0 SCOUT, colour only** | **0.236** | **0.667** | **0.30** | **2.34** | **0.73** | **5.0** |
| F0 SCOUT-Fusion as published | 0.183 | 0.654 | 0.23 | 2.97 | 0.73 | 6.3 |
| F5 SCOUT-Fusion, all four fixes | 0.241 | 0.668 | 0.33 | 2.30 | 0.72 | 7.8 |

\* scored in the thermal view, so not directly comparable; the common-view comparison is in the list above.

C0 is as accurate as the best fusion version, runs faster (5.0 against 7.8 ms per image) and is smaller (28 against
39 million parameters). It also needs only one camera.

## What this means for the paper

1. The paper can no longer say that colour-only is "as good as" SCOUT-Fusion in the pre-registered sense. It can
   say that no thermal gain was found in five targeted fixes and that thermal gains larger than about 0.03 weed IoU
   are ruled out.
2. The broken run belongs in the paper as a finding: fusing absolute temperature made one training run fail on
   colder scenes, and validation did not catch it. For a drone this means a risk under changing weather unless
   thermal is fed only as temperature relative to the scene.
3. The recommended model becomes C0 (DINOv3 colour network), and the gain should be credited to the encoder.
4. The F0 number of 0.183 is the 3-seed result. The paper's earlier single-run P1 figure of 0.240 is close to
   seeds 1007 and 2007 here (0.245 and 0.235, all folds pooled) and should be reported with this spread.

Files: `analysis/` (all tables, `verdict.json`, `findings.md`), `figures/` (`fig_differences.png`,
`fig_example_maps.png`), `maps/` (seed-7 predictions). The per-run files and the C0 and F5 weights were deleted after
this analysis: `analysis/per_photo_results.csv` holds every run's numbers, and notebook 09 retrains C0.
