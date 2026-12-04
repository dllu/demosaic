# Highlight headroom in the calibrated mesh reconstruction

Recorded: 2026-12-04T01:32:14-08:00 (America/Los_Angeles).

On the balanced parent, increasing exposure revealed a large loss of highlight color and detail. The follow-up trained on sensor radiance above the ADC limit, a one-sided loss for saturation and aligned native-pixel sampling. The new EMA took 651.09 s and 2,400 updates. On 96 independent QI sources at 6× exposure, rendered PSNR rose from 29.58 to 41.08 dB. Quality gave 41.28 dB. The bounded optical target regressed 1.47 dB from the balanced parent.

The new model recovered 71% / 66% and 93% / 90% of nominal ISO 100 cab contrast at +4 EV. The overcast sky differed from Quality by 0.045 display code RMS. The real cab and controlled gaps still show incomplete wire geometry. On 102 MP the median times for the new model and Quality were 29.09 and 31.16 s, including calibration, loading and writing the TIFF. A clean wheel reproduced the fixed-run TIFF values on both the left cab and the plaque.

[Endpoint report and controls](../docs/comparisons/spectral-ca/radiance.md) · [Training receipt](../docs/results/spectral-ca-radiance-v1/training.json) · [Performance history](../docs/performance-history.md) · [Ochanomizu platform](../docs/gfx-qualitative.md) · [Both cab crops](../docs/gfx-green-mesh.md)

Standard 427-photo / known CFA / unseen CFA PSNR was 37.024 / 54.198 / 53.753 dB, with 5/427 photo wins over Quality. The source-bound chart includes all four trained endpoints and the matched color-policy comparison.
