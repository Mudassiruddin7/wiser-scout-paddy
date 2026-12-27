# Findings, notebook 09

- [Claim 1, H1] F0R minus C0 = +0.001, 90% interval -0.018 to +0.018, margin ±0.02: colour-only is EQUIVALENT to SCOUT-Fusion with scene-relative temperature.
- [Claim 1, published model] F0 minus C0 = -0.010, 90% -0.029 to +0.007: equivalence not shown.
- [Breakdowns] runs with more than 6x the true weed area: C0 0/25, F0 0/25, F0-off 0/25, F0@+3C 0/25, F0@-3C 0/25, F0@-6C 0/25, F0R 0/25, F0R-off 0/25, G1 0/25, G2 0/25, G3 0/25, G3-off 0/25.
- [Claim 2, H2] G2 minus C0: +0.006 (95% -0.012 to +0.024), Holm p 0.722: no measurable gain
- [Claim 2, H2] G1 minus C0: +0.007 (95% -0.018 to +0.027), Holm p 0.722: no measurable gain
- [Claim 2, H2] G3 minus C0: +0.007 (95% -0.018 to +0.029), Holm p 0.722: no measurable gain
- [Claim 2, bound] one-sided 95% upper bounds of the thermal gain: F0R +0.018, G1 +0.024, G2 +0.021, G3 +0.025, F0 +0.007. A gain of 0.02 or more cannot be ruled out for every design.
- [Component] F0 minus F0R (absolute temperature channel): -0.012 (95% -0.029 to +0.003).
- [Component] G1 minus F0R (local contrast channel): +0.005 (95% -0.007 to +0.018).
- [Component] G2 minus G1 (thermal-only training head): -0.000 (95% -0.015 to +0.015).
- [Component] G3 minus G2 (notebook 08 fixes): +0.001 (95% -0.014 to +0.015).
- [Component] F0@-6C minus F0 (whole scene -6 C, published model): -0.000 (95% -0.002 to +0.002).
- [Component] F0@-3C minus F0 (whole scene -3 C, published model): -0.001 (95% -0.002 to +0.001).
- [Component] F0@+3C minus F0 (whole scene +3 C, published model): +0.000 (95% -0.001 to +0.002).
- [Plant information] colour model + thermal minus colour model: AUC +0.004 (95% -0.011 to +0.019).
- [Plant information] colour model + shape + thermal minus colour model + shape: AUC +0.001 (95% -0.005 to +0.007).
- [Plant information] hand colour + shape + thermal minus hand colour + shape: AUC +0.008 (95% +0.000 to +0.016).
- [Plant information] thermal + shape minus thermal only: AUC +0.091 (95% +0.062 to +0.121).
