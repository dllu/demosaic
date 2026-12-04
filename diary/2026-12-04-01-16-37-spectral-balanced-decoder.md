# Measured RAW pairs and the spectral decoder

Recorded: 2026-12-04T01:16:37-08:00 (America/Los_Angeles).

Jointly tuning the optical estimator, final two decoder blocks and readout took 919.68 s for 3,200 updates. Training used actual CFA references at their measured photosites and separate finite-pixel optical targets. Relative to the calibrated parent, every fixed exact-target crop improved and dark blank-field error roughly halved. Both wire directions remained visible under the two noise profiles. The right intersections are too dark on parts of the platform fence, and the camera's ISO 100 cab mesh still shows narrower wires.

Three whole-file exports per mode measured a median 29.45 s for the 32-pixel-overlap policy versus 30.97 s for Quality. Replaying the installed command reproduced every stored 16-bit sample of the plaque, and the final fixed replay reproduced all 77 display and linear files for the 37 cases.

[Trained endpoint](../docs/results/spectral-ca-balanced-v1/training.json) · [Timings](../docs/results/spectral-ca-balanced-v1/timings.json) · [Native and optical review](../docs/comparisons/spectral-ca/balanced.md) · [Standard PSNR history](../docs/performance-history.md) · [Platform](../docs/gfx-qualitative.md) · [Cab mesh](../docs/gfx-green-mesh.md)

Standard 427-photo / known CFA / unseen CFA PSNR was 36.583 / 54.168 / 53.795 dB, with 0/427 photo wins over Quality. The source-bound chart includes all four trained endpoints and the matched color-policy comparison.
