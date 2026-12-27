# Findings

- Weed IoU: P1 SCOUT-Fusion 0.240 against the best traditional CNN (T2 U-Net CNN · RGB + thermal stacked) 0.150. Rice IoU 0.659 against 0.619.
- Paired bootstrap over test images, P1 minus T2 U-Net CNN · RGB + thermal stacked, weed IoU: +0.090 (95% CI +0.060 to +0.123).
- Weed plants found: P1 69%, T2 U-Net CNN · RGB + thermal stacked 58%; rice plants wrongly called weed: P1 2%, T2 U-Net CNN · RGB + thermal stacked 5%.
- Thermal stacked into the traditional CNN: weed IoU 0.150 (RGB) -> 0.150 (RGB + thermal).
- Thermal inside SCOUT: weed IoU 0.238 without the thermal branch -> 0.240 with it.
- Thermal camera off at test time: P1 weed IoU 0.239 (with thermal 0.240); T2 0.152 (with thermal 0.150).
- Thermal alone (T3): rice IoU 0.655, weed IoU 0.183.
- Without the alignment correction: P1 weed IoU 0.242 (with it 0.240).
- Plain averaging instead of gates: weed IoU 0.222 (gates 0.240).
- P1's thermal gate share by scale: scale 1/4 0.10, scale 1/8 0.08, scale 1/16 0.04, scale 1/32 0.04.
- Temperature: weed minus rice, median +0.94 deg C per image (weed warmer in 90% of images); rice minus water/soil -2.90 deg C.
- Camera alignment: 51% of visible plant pixels lie on a thermal plant pixel without correction, 53% with the fixed rig correction, 85% within 6 px.
