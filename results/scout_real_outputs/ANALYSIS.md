# Run analysis: notebook 04 on molab (run 4, 6 Oct 2026, evening)

**Setup:** RTX PRO 6000 Blackwell, 51 minutes, DINOv3 ConvNeXt-T, every part (A B Y F C D E P G S). Data checks: 46 pass,
1 warning (weedy-rice test tiles lie within 15 m of training tiles). This is the first complete run: the few-shot bug is
fixed, E1 is back, and part S is new. Run 3's write-up is in `Documents/WISER_archive_2026-10-06/08_results_replaced/`.

## Short version

- **Drone tasks: P1 wins again, by the same margins as run 3.** Blast grade 0.903 against 0.779; weedy rice on a new
  flight date 0.741 against 0.666.
- **The real few-shot numbers are low.** With 5 photos of a new leaf disease, P1 recognises it 30% of the time (the
  buggy test said 99%). No method does well: the frozen DINOv3 encoder finds new diseases best (45%) but then gets the
  known ones wrong half the time. Few-shot works for false smut, which looks unlike anything trained (0.876).
- **Thermal and LiDAR carry information RGB does not.** Part S tried to predict them from RGB: R² 0.11 for thermal and
  0.30 for canopy height. So 89% of the thermal signal and 70% of the height signal only a real sensor can give.
- **The planthopper test is back:** 10 rice pests, P1 0.866 against 0.762; brown planthopper F1 0.740.

## Results, run 4 against run 3

| Part | Traditional best | P1 (run 4) | P1 (run 3) |
|---|---|---|---|
| A · blast grade, drone RGB + thermal (macro-F1, 5 seeds) | late fusion 0.779 ± 0.024 | **0.903 ± 0.027** | 0.894 |
| A · thermal off at test time | early fusion 0.664 → 0.581 | 0.903 → 0.893 | 0.894 → 0.875 |
| B · Paddy Doctor, 8 diseases | EfficientNet 0.975, YOLO 0.974 | 0.976 | 0.977 |
| G · same models on Odisha photos | EfficientNet 0.266, YOLO 0.270 | **0.515** | 0.513 |
| C · weedy rice, authors' split (IoU) | ResNet-34 0.711 | **0.798** | 0.799 |
| C · weedy rice, new flight date | 0.666 | **0.741** | 0.746 |
| D · canopy height from RGB alone (R²) | — | 0.33 | 0.39 |
| E1 · 10 rice pests incl. BPH | EfficientNet 0.762 | **0.866** (BPH F1 0.740) | not run |
| E2 · biotic vs abiotic | EfficientNet 0.932 | 0.944 | 0.938 |
| E2 · N deficient vs healthy, same source | — | 0.855 | 0.789 |
| E3 · false smut from 5 photos (new / known) | EfficientNet 0.948 / 0.763 | 0.876 / **0.939** | 0.896 / 0.946 |
| P · 70% of encoder MLP weights removed (IoU) | random 0.787, L1 0.771 | PMP-DACIS 0.786 | 0.784 |

The numbers repeat within about 0.01 where nothing changed, which is the best evidence so far that they are stable.

## Few-shot, done correctly (part B, 2 new diseases: bacterial panicle blight, downy mildew)

| Features | K = 1 (new / known) | K = 5 | K = 10 |
|---|---|---|---|
| DINOv3 ConvNeXt-T, frozen | 0.19 / 0.48 | 0.45 / 0.44 | 0.52 / 0.43 |
| EfficientNet trained on 8 diseases | 0.06 / 0.87 | 0.25 / 0.85 | 0.42 / 0.83 |
| P1 trained on 8 diseases | 0.21 / 0.96 | 0.30 / 0.96 | 0.33 / 0.96 |

- Training on the 8 known diseases makes the features good for those 8 and poor for new ones that look similar.
  P1 keeps the known diseases intact (0.96) but adds the new ones slowly; the frozen encoder does the reverse.
- Queries far from their support photos: P1 0.175 (all queries 0.302), so the score depends on how alike the photos are.
- For SCOUT this means: a new problem that looks unlike the trained ones (false smut) can be added from a handful of
  photos; one that looks like a known disease needs tens of labelled photos and a short fine-tune.

## Part S: full slabs with thermal and LiDAR predicted from RGB

| Step | Result |
|---|---|
| RGB → thermal (learned on the blast plots) | R² 0.11 on held-out plots |
| RGB → canopy height (learned on VineLiDAR) | R² 0.30 on held-out slabs |
| P1 on weedy rice, RGB only (part C) | IoU 0.798 |
| P1 on weedy rice, RGB + synthetic thermal + synthetic LiDAR | IoU 0.803 |
| the same model with thermal and LiDAR switched off | IoU 0.785 |

- The three-sensor path now runs end to end, and the filled layers are in the models zip
  (`fullslab/weedy_rice_fullslab_layers.npz`, 209 MB) for testing the Jetson runtime with all three layers.
- The +0.005 is within noise, as expected: the filled layers come from the RGB.
- The useful number is the low R². A real thermal camera and a real LiDAR measure things RGB cannot predict, which
  is the strongest argument this project has for carrying them.

## Pruning (part P)

PMP-DACIS beats magnitude pruning by 0.016 IoU (95% 0.012 to 0.020) and ties random units (−0.001, 95% −0.005 to
+0.003). 29.1 → 11.0 M parameters, 28.8 → 13.2 GFLOPs, CPU 41 → 31 ms per tile. Same finding as runs 2 and 3.

## Overfitting check (part G)

- Validation curves flat at the end.
- Small train-test gaps on B (about 0.02), C (0.003) and E2 (0.05).
- **E1 shows a real gap:** EfficientNet 0.994 → 0.762, P1 0.992 → 0.866. The pest photos come from the web, with many
  styles and few per class, and P1 generalises better there.
- On the Odisha photos the 97% falls to 0.515 (P1) and about 0.27 (the others). That is still the number to quote for
  field use.

## What to tell the PI

1. On drone data P1 is clearly and stably better (blast +0.12 macro-F1, weedy rice on a new date +0.075 IoU).
2. Adding a new disease from 5 photos does not work yet for diseases that look like known ones (30%); it works for
   visually distinct problems like false smut (0.88).
3. RGB can predict only 11% of the thermal signal and 30% of canopy height, so thermal and LiDAR are worth carrying.
4. The planthopper test: 0.866 for 10 pests, BPH F1 0.74, but on web photos, not field or drone views.
