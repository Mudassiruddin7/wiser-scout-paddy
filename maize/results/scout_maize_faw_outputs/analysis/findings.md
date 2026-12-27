# Findings, notebook 10 (maize fall armyworm)

- [FAW, full] colour AUC 0.995 (0.988 to 1.000); thermal AUC 0.997 (0.993 to 1.000); fusion AUC 0.993 (0.985 to 0.999)
- [FAW, leaf] colour AUC 0.992 (0.983 to 0.998); thermal AUC 0.996 (0.992 to 0.999); fusion AUC 0.989 (0.978 to 0.997)
- [FAW, background] colour AUC 0.983 (0.967 to 0.995); thermal AUC 0.992 (0.984 to 0.998); fusion AUC 0.983 (0.965 to 0.995)
- [day detector, full] colour AUC 0.595 (0.521 to 0.668); thermal AUC 0.668 (0.592 to 0.748); fusion AUC 0.627 (0.557 to 0.698)
- [Thermal signal] thermal-only AUC 0.997, 95% 0.993 to 1.000: above chance.
- [Thermal gain] fusion minus colour -0.002, 95% -0.008 to +0.003: no gain shown.
- [Shortcut check, colour] day detector AUC 0.595, background-only AUC 0.983: confounded (an upper bound reaches 0.75); cannot be attributed to the insect.
- [Shortcut check, thermal] day detector AUC 0.668, background-only AUC 0.992: confounded (an upper bound reaches 0.75); cannot be attributed to the insect.
- [Shortcut check, fusion] day detector AUC 0.627, background-only AUC 0.983: confounded (an upper bound reaches 0.75); cannot be attributed to the insect.
- [Metadata baseline] capture hour: AUC 0.998
- [Metadata baseline] camera settings (emissivity, reflected and air temperature, humidity, distance): constant across photos
- [Metadata baseline] mean absolute leaf temperature: AUC 0.655
- [Metadata baseline] mean absolute background temperature: AUC 0.533
- [Metadata baseline] leaf share of the photo: AUC 0.795
- [GPU] mean utilisation 98% over 335 samples (99% while busy), peak memory 62.0 GB.
