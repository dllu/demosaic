# Count independent sensor samples in the color estimate

Recorded: 2026-12-04T02:03:29-08:00 (America/Los_Angeles).

The calibrated model’s local color estimate repeated boundary samples inside its averaging window. Treating each unsaturated photosite as one measurement and excluding samples too close to the ADC ceiling raised ordinary development PSNR by 0.77 dB and simulated-optics PSNR by 0.66 dB. All 13 trained tensors are identical to the radiance EMA. Independent 96-photo exposure checks reached 42.06, 42.15 and 41.22 dB. The previous policy scored 41.77, 41.91 and 41.08. The native plaque, mesh and overcast sky were reviewed again at their frozen coordinates.

The release still has rounded right-hand cab openings and weak local contrast on the left. Both wire directions exceed 50% under both noise priors. New tests separate full-cell recovery from the shape of the intersection, and use the RAW’s second green lattice to verify the presence of higher harmonics. The raw signal supports further right-hand detail. Parallel patch fitting reproduced every fixed calibration record.

[Selected policy and native review](../docs/comparisons/spectral-ca/README.md) · [Measured weights](../docs/results/spectral-ca-measured-v1/policy.json) · [PSNR history](../docs/performance-history.md) · [Platform review](../docs/gfx-qualitative.md) · [Cab review](../docs/gfx-green-mesh.md)

Full cab exports took 28.86 s vs 30.82 s for Quality (three launches each). The packaged replay matched all 77 native outputs, with zero changed TIFF values in an isolated wheel on the cab and plaque.

Across 128 exact sharp photographic targets, median in-phase green detail at 0.125–0.25 cycles/pixel was 72.1%, versus 65.6% for Quality with geometric correction and 68.4% when feeding rectified CFA phases to the Quality backbone. Standalone Direct CA retained 85.0% here despite its serious dark-wire regression.

Standard 427-photo / known CFA / unseen CFA PSNR was 37.094 / 54.194 / 53.767 dB, with 9/427 photo wins over Quality. The source-bound chart includes all four trained endpoints and the matched color-policy comparison.
