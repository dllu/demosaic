# Quality 2 local default and a controlled artifact check

Recorded: 2026-12-20T17:19:17-08:00 (America/Los_Angeles).

[Quality 2 review](../docs/results/quality2-preview/report.md) · [CLI](../docs/usage.md) · [Platform](../docs/gfx-qualitative.md) · [Cab](../docs/gfx-green-mesh.md) · [Photo and camera history](../docs/performance-history.md)

Tested the Stage 2 EMA and intermediate detail EMA at 24,000 updates on the same CPU FP32 grid while the GPU kept training. The detector correction on its own cleared the dark speck count in all four cab cases. The unchanged embedded lens profile left about half a pixel of RGB separation at the stars in both networks. Fitting the field reduced that to 0.092 and 0.093 px. Full-plaque registration improved too. Bright overshoot persists. Continued detail training increased all eight cab contrast measurements against the embedded parent. The fitted field gives up a little on the left.

Named the Stage 2 weights with the sensor correction and spatially checked field **Quality 2**. The model directory now selects it when installed, including the local link in this research checkout. Retained Fast where the separate file is absent. Moved V7, Direct CA and Spectral CA out of the quickstart while preserving the controls and explicit commands. The trained Stage 2 beats V7 on all three broad PSNR panels. V7 still gives a sharper calibrated star profile, and Spectral CA shows more fine wires with some false continuations. Quality remains the historical benchmark reference because it leads Stage 2 in deep shadows and on both measured camera panels.

The registered [80-source calibration check](../docs/results/quality2-preview/fields.json) favored the conservative fit with a good table and the unrestricted fit with severe errors. The [automatic CLI checks](../docs/results/quality2-preview/automatic-noise.json) reproduced the cab and plaque findings. On the separate ornaments, an optional compact-source correction lifted the cyan clipped core while preserving a genuinely blue lamp. It remains opt-in.

No new training endpoint or comparable full-panel evaluation completed during this work. Preserved the source-bound chart, all earlier receipts and the frozen training queue. The [directional phase](../docs/nafnet-detail.md) already targets edge excursions and alignment with perturbed optics. Compare embedded and validated fields at the next endpoints, and check true gaps and isolated lights alongside the measured profiles.
