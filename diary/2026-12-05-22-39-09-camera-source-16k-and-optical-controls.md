# Camera-source training at 16k and paired optical controls

Recorded: 2026-12-05T22:39:09-08:00 (America/Los_Angeles).


The 16k camera-source EMA gains 0.0114 dB on 427 photographs, with a paired 95% interval of +0.0004 to +0.0220 dB. It loses 0.4384 dB on unseen cameras. The 12k paired sharp-target model and calibrated presence policy reach 37.255 and 37.236 dB on photos. The latter recovers 41.7/27.1% on the nominal left cab. Fixed 37-case inspections covered both cab profiles, the platform, all three IFC profiles, the plaque and the four exact targets. The six separate Q2, Sony and GFX 50R crops are complete for those endpoints and the packed 7.5k camera anchor. [Training identities, times and paired comparisons](../docs/comparisons/unified-frame/sensor-training-controls.md) · [PSNR history](../docs/performance-history.md) · [Platform](../docs/gfx-qualitative.md) · [Cab](../docs/gfx-green-mesh.md) · [Three cameras](../docs/cross-camera-qualitative.md)

On 512 fresh observations a separately fitted noise-dependent RGB kernel showed no reliable photographic or camera improvement. [Fit, holdout, intervals and sources](../docs/comparisons/unified-frame/electronic-read-noise.md#can-a-noise-dependent-output-kernel-recover-the-remaining-camera-psnr)

A scratch checkpoint launcher shadowed the Python standard-library queue module. Loading PyTorch from that directory started duplicate local review workers, exhausting unified memory. We removed those workers, renamed and guarded the launcher, and verified the complete 9k EMA and optimizer. The Colab A100 reproduced the original training binding and benchmarked 21 resumed updates at 1.873 seconds per update. Across CPUs the fitted read-noise coefficients differed in the last binary64 digits. The continuation uses the original coefficients after verifying the calibration file digest and agreement to relative tolerance 1e−13. The original checkpoint and experiment receipts are preserved.
