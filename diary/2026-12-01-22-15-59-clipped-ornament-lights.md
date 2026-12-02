# Repair colored cores in clipped ornament lights

Recorded: 2026-12-01T22:15:59-08:00 (America/Los_Angeles).

Registered the editor screenshot against the DSCF3929 camera JPEG and the full Quality preview. Neither public mode reproduced a black hole at the reported ornaments. Both inferred blue in the center of a small light that clipped all four Bayer phases. At (6032, 6045) the old Fast preview was (100, 104, 255).

The 0.2.2 source uses the local sensor footprint and calibrated camera white to correct these compact cores after blending. The corrected pixel reaches white in both modes. Nearby bulbs with usable color evidence keep their saturated blue and violet. The same-exposure JPEG has a different tone curve, and the color above sensor saturation is unknown. [Native before/after crops, both checkpoints and full-frame evidence](../docs/comparisons/clipped-lights/README.md)

The fixed-set replay matched all 36 previous crops per mode and their shifted-grid controls in camera-linear RGB. We inspected both station scenes, the four exact targets and the IFC comparisons. The checkpoint weights and corresponding PSNR history carry their original evaluation policies. [Fixed-set evidence](../docs/comparisons/clipped-lights/README.md#fixed-set-replay)
