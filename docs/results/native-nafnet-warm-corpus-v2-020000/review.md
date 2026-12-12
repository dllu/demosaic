# Stage 1B at +20k on corpus v2

On December 11 the first 20,000 continuation updates improved ordinary-noise PSNR on all 16 development photos. The Union Pacific stars kept their edge width. The fine cab wires lost contrast under both noise profiles, and the overcast sky still shows isolated colored points. The 96 synthetic crossings show a modest reduction in the effect of a wire on nearby pixels beyond its end.

This is the EMA at 100,000 cumulative updates, SHA256 `85ff90a39876ce3950c80ddba048f7c5167b940a6fa115462bd1681e1d4fed41`. It started from the [80k EMA](../native-nafnet-warm-080000/report.md) and trained all layers for 640,000 more examples over 12.65 active hours. The first 200 timed updates after warmup of the execution kernels averaged 2.297 s each at the 256-pixel photo size. The [snapshot](snapshot.json) binds the [recipe](recipe.json) and [throughput measurement](throughput.json) records the +250 checkpoint. Stage 1B continues to +240k. The full 427-photo, complete camera, repeat-exposure and complete fixed-set reviews await that endpoint.

The new Commons manifest supplied the photo stream. The [loader](../../../scripts/nafnet_continuation_data.py) verifies the paired, native and PixelShift banks against the parent. Its native index lists 106 sources. The [277-target RAW release](../../corpus-v2.md#camera-linear-raw-release) is available for a separate experiment. The optimizer restart, flat loss, negative-tail simulation and photo sampling all changed together.

## Development panel

| Matched observations | 80k | 1B +20k | Quality | Gain over 80k |
| --- | ---: | ---: | ---: | ---: |
| Ordinary photos, five conditions | 37.036 | 37.150 | 37.604 | +0.115 |
| ISO 100 prior | 39.116 | 39.286 | 39.590 | +0.170 |
| ISO 1600 prior | 37.224 | 37.364 | 37.805 | +0.140 |
| ISO 12800 prior | 33.380 | 33.465 | 33.989 | +0.085 |
| Shadows | 39.866 | 39.931 | 40.433 | +0.065 |
| Legacy noise | 35.594 | 35.707 | 36.205 | +0.113 |
| ADC only | 37.924 | 38.155 | 38.203 | +0.231 |
| Highlights | 34.625 | 34.824 | 35.341 | +0.199 |
| Known cameras, one acquisition per scene | 54.881 | 55.039 | 55.145 | +0.157 |
| Unseen cameras, one acquisition per scene | 52.445 | 52.536 | 52.657 | +0.091 |

All scores are in dB. Photos use rendered sRGB and cameras use measured sensor sites. The ordinary mean excludes ADC only and highlights. The preview binds the same evaluator and input hashes as 80k. The Quality scores come from the matching canonical observations. One of 16 five-condition photo means exceeds Quality. The [pre-run extrapolation](../../nafnet-continuation.md#ordinary-photo-psnr-forecast-at-320k-total-updates) needs 37.127 dB here and 37.412 dB at +120k to reach parity at a constant gain per doubling. The current 0.023 dB cushion is small compared with the previous extrapolation error. [CUDA FP32 preview](development.json) · [80k rows](../v11-backbone-gate0/nafnet-warm-preview-080000.json) · [Source means and comparisons](comparison.json)

![Two native crops showing the noisy Bayer interpolation, Quality, both NAFNet checkpoints and exact simulated target](targets.png)

Each row shows the central 128 × 128 pixels from an exact simulated 256 × 256 development observation, at 0 EV with the same camera transform throughout. The noisier train retains the window pillars but loses the small display characters and roof equipment. The façade shows softened branches against the stonework. Selection used clean-target gradient strength within each of two quartets. [CPU FP32 replay, source IDs, noise, ROI, transforms and checkpoint hashes](targets.json)

## Native review

**Union Pacific plaque, DSCF3689 at +2 EV.** The same calibrated lens field and 512/128 sensor grid gave median 10–90% widths of 4.015 px at 80k and 4.017 px at +20k. RGB midpoint spread was 0.120 and 0.121 px. On the six registered edges, maximum bright overshoot went from 1.15% to 0.94%, with zero reversal inside the transitions. Both matched CPU FP32 renders have soft star tips and legible dates. The camera JPEG shows stronger lettering. Geometrically corrected Quality measures 4.13 px. [Native plaque and JPEG](plaque-cpu/plaque.png) · [Profiles, full-frame ROI and linear output hashes](plaque-cpu/stars.json) · [Quality measurement](../../comparisons/unified-frame/shared-decoder.md#training-the-decoder-on-circular-pupil-images)

**Ochanomizu cab, DSCF3842 at +4 EV.** Each pair gives coherent green contrast in the two wire directions as a percentage of the independent DSCF3835 ISO 100 reference. Registration comes from the noisy capture and reference. The matched NAFNet cab renders use the standard GPU policy.

| Profile and ROI | 80k | 1B +20k | Quality |
| --- | ---: | ---: | ---: |
| ISO 6400 left | 20.7 / 26.4 | 19.2 / 24.4 | 6.0 / 7.6 |
| ISO 6400 right | 34.0 / 36.9 | 31.9 / 35.6 | 18.8 / 12.4 |
| Station fit left | 17.3 / 20.9 | 16.4 / 18.9 | 15.0 / 16.6 |
| Station fit right | 31.1 / 32.5 | 28.9 / 28.5 | 24.3 / 19.9 |

All eight values fell but still exceed Quality. Phase correlation changed by at most 0.011. The left lattice still breaks up beside the post, and the right shows mottling and purple-black pits. Across both crops nominal specks went from 25 to 17 and station-fit specks from 25 to 23. Every remaining detected center coincided with a site selected by the RAW-only negative-outlier test. Diagnostic copies and Quality scored zero. Many wire crossings are still absent in the diagnostic copies. [Native cab and both JPEGs](cab-review/cab.png) · [Geometry and conditioning](cab-review/fixed.json) · [Directional scores](cab-review/contrast.json) · [Speck counts](shadow-specks/vs-80k.json) · [Diagnostic crops](shadow-specks/cab-specks.png) · [Per-site results](shadow-specks/cab-specks.json)

**Ochanomizu platform, DSCF3879 at +2 EV.** The matched CPU FP32 NAFNet renders preserve the large fence diamonds with rougher openings than Quality. The smallest building braces and leaf tips still merge. A few colored points remain in the sky. High-pass RMS is 7.46 DN16 at 80k, 7.54 at +20k and 0.33 for the saved Quality control. The separate DSCF3880 ISO 100 platform exposure and the cab reference differ in aperture, shutter time and moving subjects. Both serve as qualitative references. [Four native platform regions](platform-cpu/platform.png) · [Registered crops and sources](platform-cpu/fixed.json) · [Sky measurements](platform-cpu/sky.json)

## Does the wire stop at the boundary?

One wire family stops while the other crosses the boundary. Each of 96 simulated scene pairs shares the common photons and read noise. The exterior Bayer samples match exactly from six pixels past the boundary. We measure both the response aligned with the interrupted wire and the total change in the reconstructed green channel, which also catches changes unrelated to wire phase.

| Controlled crossing metric | 80k | 1B +20k | Quality |
| --- | ---: | ---: | ---: |
| Mean transfer where wire exists | 43.76% | 43.52% | 47.79% |
| 95th percentile absolute transfer 6–12 px past end | 4.63% | 3.54% | 3.70% |
| Mean RMS change 6–12 px past end, DN16 | 12.20 | 11.72 | 8.38 |
| Mean RMS change 48–96 px past end, DN16 | 3.09 | 2.96 | 1.34 |

The 95% paired bootstrap interval for the near-boundary change in directional leakage spans −2.10 to +0.01 percentage points. The ordering against Quality on this metric is too close to call. For total RMS change against 80k the corresponding interval is −0.92 to −0.05 DN16. Substantial sensitivity to distant structure remains.

The +20k replay runs [the crossing generator and scorer](../../../scripts/audit_spectral_leakage.py) in CPU FP32, two exposures per forward pass, using the [80k study’s seeds and saved Quality controls](../native-nafnet-warm-080000/crossing-leakage.json). Twelve evenly spaced 80k CPU checks reproduced the saved intact and near-boundary transfer fractions within 0.000001. [All seeds and spot checks](crossing-preview.json) · [10,000 paired resamples and interval estimates](comparison.json)
