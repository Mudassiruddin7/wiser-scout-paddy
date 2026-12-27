# Notebook 10 results: maize fall armyworm, colour vs thermal vs fusion

molab, 27 Dec 2026, RTX PRO 6000, 28.6 min, 270 runs, GPU 98% busy on average (peak memory 62 GB).

| Input | Colour AUC | Thermal AUC | Fusion AUC |
|---|---|---|---|
| Full photo (primary) | 0.995 | 0.997 | 0.993 |
| Leaf pixels only | 0.992 | 0.996 | 0.989 |
| Background only (no leaves) | 0.983 | 0.992 | 0.983 |
| Day detector (healthy 9 vs 11 Nov) | 0.595 | 0.668 | 0.627 |

Fusion minus colour: -0.002 (95% -0.008 to +0.003), no gain. Capture hour alone: AUC 0.998.

**Verdict: the near-perfect scores cannot be credited to the insect.** Models that see only soil and background,
with every leaf removed, separate "infested" from "healthy" almost as well (0.98-0.99), and capture hour alone scores
0.998. Infested and healthy photos come from different days and times, so the networks learn the session (light,
soil, sun angle, plants photographed), not the feeding damage. All three modalities fail the pre-set shortcut check.
The day detector stayed moderate (0.60-0.67), but the background-only result is decisive on its own.

What can still be said: the pipeline, radiometric decoding and 8-process GPU use work (98% utilisation); this
dataset cannot test whether thermal detects FAW. A valid test needs infested and healthy plants photographed in the
same session, ideally the same plants before and after infestation.

## Verification of the 0.99 scores (27 Dec 2026, `verify_maize.py`)

Run on the laptop: `python -I verify_maize.py <IFR.zip> <folder with faw_decode.py> results/scout_maize_faw_outputs`.

| Check | Result |
|---|---|
| AUC recomputed from the saved held-out predictions | matches every reported value (e.g. full photo 0.995 / 0.997 / 0.993) |
| Bursts split across folds | 0 of 179; every photo predicted exactly once per model and seed |
| Near-duplicate photos across folds (16 x 20 thumbnails) | none above 0.95 similarity; median closest match 0.51 |
| Mean colour of the whole photo, 3 numbers, logistic regression | AUC 0.933 |
| Mean colour of the background only | AUC 0.788 |
| Leaf share / mean leaf temperature / mean background temperature | 0.795 / 0.655 / 0.533 |
| Nearest thumbnail in another fold, no training | AUC 0.920 |
| Full-photo models, infested (8 Nov) vs healthy 9 Nov / 11 Nov | 1.000 for all three / 0.987 to 0.996 |

Reading: the 0.99 values are genuine held-out results, not leakage or train-set overfitting. They are high because
the capture sessions differ in light, framing and scene, which trivial features already pick up (shortcut learning).
They say nothing about whether the insect is detected.
