# Measured color, sensor noise and the camera projection

Recorded: 2026-12-05T15:13:38-08:00 (America/Los_Angeles).


The 500-update wide spectral endpoint, matched 7,500-update learned detector fork and 2,500-update camera projection now have the 427-photo and measured camera panels, repeat-exposure SNR and all 37 native comparisons. The camera projection improved known and unseen camera PSNR over the packaged unified model, with a large loss of wire contrast. The wide spectral arm recovered both right cab directions, accompanied by false continuation at synthetic material boundaries. [Training, complete comparisons and native exact targets](../docs/comparisons/unified-frame/carrier-and-proximal.md) · [Source-bound PSNR chart](../docs/performance-history.md) · [Platform scene](../docs/gfx-qualitative.md) · [Fine cab mesh](../docs/gfx-green-mesh.md)

Independent resampling tests show that the camera-initialized student's better initial SNR accounts for much of its advantage over the V7-initialized model. At 500 updates training improves high-noise SNR and costs low- and middle-noise SNR. Training now includes independently colored materials and controls for transfer into an unmodulated channel. A separate optical-pair recipe integrates the same admitted photographic radiance through ideal and aberrated lenses, shares sampled photons and compares against the same unblurred target. [Repeat observations](../docs/results/unified-native-sensor-v10/camera-carrier-checks.json) · [Optical training](../scripts/paired_optical_training.py)
