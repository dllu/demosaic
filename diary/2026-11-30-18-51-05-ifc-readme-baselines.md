# Compare Guangzhou IFC against darktable and RawNIND in the README

Recorded: 2026-11-30T18:51:05-08:00 (America/Los_Angeles).

The README now shows the Guangzhou IFC rooftop helipad and eastern sky at the same native coordinates for darktable, RawNIND, Fast and Quality. Both public modes use denoising ISO 700, the single-parameter estimate from this frame’s Bayer shadows. The README board shows the +4 EV RGB pixels. A separate display magnifies the residual texture for all four methods.

The external comparisons use the released pre-upsampled RawNIND checkpoint and darktable AMaZE plus its default profiled wavelet denoiser. Darktable's 16,383 white point differs from LibRaw's 15,872 on this RAF. Reversing darktable's demosaic input scaling recovered every integer Bayer code in the registered regions. The output conversion uses camera calibration alone. [Native board and methods](../docs/comparisons/ifc/README.md) · [Baseline hashes and coordinates](../docs/comparisons/ifc/baselines/manifest.json)

The before/after evidence records the inference change from 0.2.0 to 0.2.1. At Quality 1600 the shifted-grid RMS dropped from 3.62 to 0.48 DN16. At Quality 700 the four-region sky high-pass RMS fell from 0.921 to 0.065 DN16, while the rim response went from 1.012 to 1.002. The earlier exhibits are preserved in the [sky correction report](../docs/comparisons/smooth-sky/README.md) and the [implementation diary](2026-11-30-17-57-56-sensor-sky-fixed-crops.md).
