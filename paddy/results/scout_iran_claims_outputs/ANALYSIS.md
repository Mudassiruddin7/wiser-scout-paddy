# Notebook 09 results: the two claims

Run on molab, 22 Dec 2026: RTX PRO 6000, 63.9 min in all. 6 variants, each trained 25 times (5 seeds × 5 folds), so
150 training runs. Four helper processes shared the GPU (36 to 38 runs each, no errors), which made training about
2.3 times faster than one run at a time. Score: weed IoU (intersection over union between predicted and true weed
pixels, 0 to 1), test photos of all folds pooled. Intervals: two-level bootstrap over photo groups and seeds, 4,000
draws.

## Claim 1: colour only is as good as SCOUT-Fusion: shown

| Test | Weed IoU difference | 90% interval | Inside ±0.02? |
|---|---|---|---|
| **F0R − C0** (pre-registered H1) | **+0.001** | **−0.018 to +0.018** | **yes: equivalent** |
| F0 − C0 (published model, absolute temperature) | −0.010 | −0.029 to +0.007 | no |

The colour-only network (C0, 0.228) and SCOUT-Fusion with scene-relative temperature (F0R, 0.229) are equivalent
within 0.02 weed IoU. The published model, which also reads absolute temperature, scores 0.218. It is slightly worse,
and its interval reaches −0.029, so it is not shown to be equivalent. The absolute-temperature channel itself costs
−0.012 (95% −0.029 to +0.003).

## Claim 2: thermal gives a measurable gain: not shown

| Fix | Weed IoU gain over C0 | 95% interval | Holm p |
|---|---|---|---|
| G1 local temperature contrast | +0.007 | −0.018 to +0.027 | 0.72 |
| G2 G1 + thermal-only training head | +0.006 | −0.012 to +0.024 | 0.72 |
| G3 G2 + the 08 fixes | +0.007 | −0.018 to +0.029 | 0.72 |

No fix gave a measurable gain. The pre-registered bound (every fusion design's one-sided 95% upper bound below +0.02)
also failed, narrowly:

| Design | Largest gain the data allow (one-sided 95%) |
|---|---|
| F0 | +0.007 |
| F0R | +0.018 |
| G2 | +0.021 |
| G1 | +0.024 |
| G3 | +0.025 |

What the paper can say: no measurable thermal gain from eight fixes over two rounds; for the published design and its
relative-temperature version a gain of 0.02 is ruled out; for the three new designs any gain is at most about 0.025
weed IoU (about 11% of C0's 0.228).

The plant-level test agrees. Thermal alone separates weed plants from rice plants with AUC 0.85, but on top of the
colour model's call and the leaf shape it adds +0.001 AUC (95% −0.005 to +0.007). Thermal mostly repeats what colour
and leaf width already show: adding leaf shape to thermal alone raises its AUC by +0.091.

## Correction to the notebook 08 explanation

Notebook 08 traced its one broken run to the cold fold 5 photos and the absolute-temperature input. This run does not
support that explanation:

- No run broke down: 0 of 25 for every variant, including the published model F0. The highest ratio of predicted to
  true weed pixels was 3.7 (08's broken run: 12.3). F0 with the same training seed on fold 5 scored 0.298.
- Making the whole scene 6 °C colder, 3 °C colder or 3 °C warmer changed F0's weed IoU by at most 0.001 (95% within
  ±0.002).

The 08 breakdown is therefore best described as a rare training failure (1 in 15 runs there, 0 in 25 here), not as a
general weakness of absolute temperature. One recipe change may explain why it did not recur: notebooks 07 and 08
scored validation photos with the network in training mode, so those photos shifted the BatchNorm statistics of the
saved model; notebook 09 scores them in evaluation mode. This cannot be checked further, because the broken model was
not saved.

## Other results

| Variant | Weed IoU | Spray patch precision | Rice false targets per photo | Weed plants reached | ms per image |
|---|---|---|---|---|---|
| C0 colour only | 0.228 | 0.28 | 3.08 | 0.73 | 4.9 |
| F0R | 0.229 | 0.28 | 3.03 | 0.74 | 6.2 |
| G1 | 0.234 | 0.29 | 2.76 | 0.76 | 6.3 |
| G2 | 0.234 | 0.29 | 2.90 | 0.77 | 6.1 |
| G3 | 0.235 | 0.28 | 2.80 | 0.77 | 7.2 |
| F0 published | 0.218 | 0.26 | 3.48 | 0.78 | 6.4 |

- G1 to G3 show slightly fewer rice false targets (2.8 to 2.9 against 3.1 per photo). This was not a pre-registered
  test and their weed IoU gains are within noise, so it is a lead, not a finding.
- With thermal switched off at test time, G3 drops to 0.218 and F0R to 0.226: the fusion models lean on thermal a
  little, but they gain nothing over a network trained on colour alone.
- Thermal gate weight is still highest on water (0.21 to 0.28) and lower on weed (0.14 to 0.16).
- C0 scores 0.228 here against 0.236 in notebook 08. The difference comes from the validation change, which also
  moved the best epoch earlier (24 against 34 on average). Every comparison above is within this run.
- Seed spread of weed IoU: 0.005 to 0.015 for every variant.

## For the paper

1. Claim 1 is now a pre-registered result: colour only is equivalent to SCOUT-Fusion with scene-relative
   temperature (+0.001, 90% −0.018 to +0.018).
2. Claim 2 is a bounded negative: no measurable gain from eight thermal fixes; at most about +0.025 weed IoU.
3. Report the 08 breakdown as a single unexplained training failure that did not recur in 25 runs, and drop the
   cold-photo explanation.
4. The deployment recommendation stays C0: same accuracy, one camera, 4.9 against 6.2 to 7.2 ms per image.

Files: `analysis/` (all tables, `verdict.json`, `findings.md`, plant-level test), `figures/`, `maps/` (every run's
test predictions), `logs/` (the four helper logs). The per-run files were deleted after checking that
`analysis/per_photo_results.csv` holds all of their rows.
