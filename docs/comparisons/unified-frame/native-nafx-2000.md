# Warm NAF-X at 2,000 updates

Warm NAF-X improves on its 500-update checkpoint across all five development groups, but still gives up real wire contrast as it suppresses noise. The one-block model reached this checkpoint on its independent 80,000-update schedule. Its 64,000 optimizer examples took 36.0 active training minutes on the GB10. The 20.26M-parameter network uses a partially transferred X-Restormer trunk, a fitted 3×3 RGB head, and separate initial learning rates for the trunk, new layers and head. [Checkpoint, donor and inference policy](../../results/native-nafx-warm-002000/checkpoint.json) · [Optimizer history and training recipe](../../results/native-nafx-warm-002000/training.json) · [Matched optimizer comparisons](native-optimizer.md)

## Full photo and camera panels

| Fixed panel, PSNR in dB | Warm NAF-X 2k | Quality | Circular-pupil |
| --- | ---: | ---: | ---: |
| 427 photos, all seven conditions | 31.800 | 37.247 | 37.268 |
| Known, four camera scenes | 50.865 | 54.337 | 54.295 |
| Unseen, five camera scenes | 49.160 | 53.978 | 53.893 |

Quality leads on all 427 independent photo averages, by 5.447 dB (paired 95% interval 5.320 to 5.574 dB), and on every measured camera scene. Across the five ordinary noisy conditions NAF-X scores 32.402 dB, a 5.043 dB deficit. Its highlight and ADC-only scores are 29.244 and 31.348 dB. All three panels use the same frozen observations, one exposure and CUDA IEEE FP32. These scores belong to the 2,000-update EMA. [Canonical measurements](../../results/native-nafx-warm-002000/primary.json) · [Paired source and condition differences](../../results/native-nafx-warm-002000/paired-primary.json) · [PSNR history](../../performance-history.md)

On held-out Sony four-exposure targets, the hybrid reaches 38.00, 37.83, 36.94 and 34.57 dB rendered sRGB under the four noise profiles. Quality scores 42.07, 42.26, 41.07 and 39.22 dB. These targets can contain residual sensor noise and motion. [320 paired PixelShift observations](../../results/native-nafx-warm-002000/pixelshift.json) · [Quality on the same observations](../../results/unified-native-sensor-v10/pixelshift-quality.json)

On 512 fresh photographs, Quality and NAF-X received the same six Bayer noise draws at each of three gains on the GB10. Physical-radiance total SNR measures error against the unbounded camera target. Repeat SNR measures the output variance between those six draws. [All 9,216 observations and device binding](../../results/native-nafx-warm-002000/confirm-snr.json) · [Physical and common bounded targets](../../results/native-nafx-warm-002000/target-domains.json)

| Gain | Physical total SNR, NAF-X / Quality (dB) | Repeat SNR, NAF-X / Quality (dB) |
| --- | ---: | ---: |
| Low | 27.11 / 33.10 | 45.29 / 46.32 |
| Middle | 25.00 / 30.74 | 34.10 / 38.42 |
| High | 21.42 / 27.72 | 25.71 / 33.24 |

The repeat-SNR gap widens from 1.03 dB at low gain to 7.52 dB at high gain. Quality has higher physical total SNR on all 512 middle- and high-gain photographs.

On 96 uniform or sloping synthetic surfaces, high-pass residuals average 154.0 DN16 in green and 128.8 DN16 in chroma for NAF-X. Quality measures 3.91 and 3.75 DN16. The native residual crops show coarse grain on the second and third surfaces even where their target has a smooth gradient or constant color. [Native flat-field residuals](../../results/native-nafx-warm-002000/flat-nulls.png) · [Two independent noise draws per surface](../../results/native-nafx-warm-002000/flat-nulls.json)

The real-sky test adds a periodic signal to one side of the RAW and keeps all photosites on the other side identical. Across six orientations and phases per scene, changes 6–12 pixels into untouched sky average 1.40 DN16 on the platform and 0.23 DN16 at IFC for NAF-X. Circular-pupil gives 36.80 and 4.97 DN16. Inside the patterned area, NAF-X also has a weaker response, 108.28 and 26.91 DN16 versus 211.53 and 50.01 DN16. Both baseline replays matched their saved crops exactly. The early hybrid transfers less neighboring texture in these two scenes, even as it leaves more ordinary noise on flat surfaces. [Native sky perturbations and distance bands](../../results/native-nafx-warm-002000/real-sky-transfer.json)

The paired synthetic tests share photons and read noise across each pair of inputs. With a wire pattern ending at an edge, NAF-X changes the untouched exterior by 0.64 DN16 at 6–12 px, versus 5.58 for Quality. When an independent wire family continues across the edge, the values are 0.54 and 5.53 DN16. Inside the patterned region, NAF-X retains 63.1% and 62.4% of the injected modulation, compared with 51.4% and 47.8% for Quality. The candidate still shows substantial grain on both sides. Each test covers 96 independent scenes. [Terminating wires and exact targets](../../results/native-nafx-warm-002000/boundary-leakage.png) · [Exterior-only residuals](../../results/native-nafx-warm-002000/boundary-leakage.json) · [Continuing-wire targets](../../results/native-nafx-warm-002000/crossing-leakage.png) · [Crossing measurements](../../results/native-nafx-warm-002000/crossing-leakage.json)

## Development photos and camera crops

| Subset, PSNR in dB | Warm NAF-X 500 | Warm NAF-X 2,000 | Circular-pupil |
| --- | ---: | ---: | ---: |
| Ordinary photos | 31.834 | 32.579 | 37.620 |
| Highlight photos | 29.057 | 29.474 | 35.239 |
| Quantization only | 30.137 | 31.417 | 38.591 |
| Known camera subset | 50.952 | 52.878 | 55.085 |
| Unseen camera subset | 46.677 | 49.260 | 52.678 |

The ordinary mean covers the same 16 photos under five noisy conditions. Quality scores 37.604 dB. The stonework and dark cab windows retain visible grain. Both 128-pixel crops use a 256-pixel observation with the same exposure and rendering across columns. [Noisy, restored and exact targets at 100%](../../results/v11-backbone-gate0/photo-crops-nafx-warm-002000.png) · [Sources, coordinates, exposure and weights](../../results/v11-backbone-gate0/photo-crops-nafx-warm-002000.json) · [Per-observation scores](../../results/v11-backbone-gate0/nafx-warm-preview-002000.json)

## Simulated chromatic aberration

Supplying the correct per-pixel displacement improves NAF-X on 101 of 128 held-out photos, by 1.03 dB on average (paired 95% interval +0.79 to +1.31). It scores 35.329 dB, compared with 35.533 dB for geometrically corrected Quality and 36.253 dB for the 500-update NAF-X. On 48 procedural targets it reaches 47.352 dB, up from 46.798 at 500 updates and below Quality’s 57.663. Stage one trains on demosaicing and denoising. These observations test the supplied displacement before optical training. [Model binding and optical measurements](../../results/native-nafx-warm-002000/optical.json) · [Matched comparisons](../../results/native-nafx-warm-002000/paired-optical.json)

In the two native triplets the column labeled “Unified GAT” shows the 2,000-update NAF-X EMA. The sunflower seeds remain soft and the white window edges have visible color displacement relative to the exact target. Both crops use 96 × 96 native pixels at 0 EV. [Sunflower](../../results/native-nafx-warm-002000/target-1.png) · [Roof and windows](../../results/native-nafx-warm-002000/target-2.png) · [Exposure, CFA, noise and exact source crops](../../results/native-nafx-warm-002000/triplets.json)

## Fixed photographs

| Cab contrast relative to independent ISO 100, two directions | NAF-X 500 | NAF-X 2,000 | Circular-pupil |
| --- | ---: | ---: | ---: |
| Nominal ISO 6400, left | 47.6% / 45.9% | 27.2% / 34.0% | 49.6% / 29.0% |
| Nominal ISO 6400, right | 47.5% / 45.9% | 28.2% / 31.9% | 58.8% / 49.8% |
| Station noise fit, left | 54.3% / 53.7% | 37.9% / 44.7% | 46.7% / 37.5% |
| Station noise fit, right | 52.3% / 53.7% | 36.3% / 41.9% | 56.4% / 48.9% |

At +4 EV the wire directions are faint and colored specks persist between crossings. On the separate platform exposure, overcast-sky high-pass RMS declines from 145.2 to 87.6 DN16, against 2.2 for circular-pupil. Grain is still visible against the sky and building. Independent ISO 100 and camera JPEGs provide photographic references. [Cab at both noise priors](../../results/native-nafx-warm-002000/ochanomizu/cab.png) · [Wire measurements](../../results/native-nafx-warm-002000/ochanomizu/cab-contrast.json) · [Platform, foliage, building and sky](../../results/native-nafx-warm-002000/ochanomizu/platform.png) · [Linear sky residuals](../../results/native-nafx-warm-002000/ochanomizu/sky-residuals.json)

The plaque's center-row star transition changes from 4.24 to 4.22 px. The RGB midpoint spread is 0.099 px and bright overshoot falls from 2.04% to 0.57% with single crossings at each measured threshold. The date, wreath and shield lettering remain diffuse next to circular-pupil, which reaches 3.12 px. The calibrated RAW and JPEG panels use the same registered native region. [Plaque at +2 EV](../../results/v11-backbone-gate0/nafx-warm-002000/calibrated-plaque.png) · [RGB row profiles](../../results/v11-backbone-gate0/nafx-warm-002000/calibrated-star-row.png) · [Source and calibration](../../results/v11-backbone-gate0/nafx-warm-002000/calibrated-plaque.json)

With the nine-knot lens table embedded in the RAF, NAF-X gives a 4.34 px median star transition and a 0.225 px RGB midpoint spread. Geometrically corrected Quality gives 4.13 px and 0.604 px with that same table. NAF-X aligns the channels more closely, while the yellow lettering and shield outlines look grainier and softer. The observed contrast at the nominal cab-wire crossings is also higher than Quality in both crops, although the independent ISO 100 exposure resolves the crossings much more distinctly. [Native plaque with embedded CA and camera JPEG](../../results/native-nafx-warm-002000/embedded-plaque/plaque.png) · [Same-row RGB profiles](../../results/native-nafx-warm-002000/embedded-plaque/plaque-profiles.json) · [Both cab crossing profiles](../../results/native-nafx-warm-002000/wire-crossings.png)

The exact-target scores rise to 26.87 dB on bark, 31.28 on fur, 25.96 on Almaty rooftops and 22.71 on the Handorf façade. Fine hairs remain mottled and the radial rooftop ornament loses its spokes. On the IFC helipad the circular markings remain faint and the open sky has colored grain at all three conditioning settings. Moving the inference grid changes the linear sky/edge region by 1.09, 1.13 and 1.24 DN16 RMS respectively. All three IFC displays use +4 EV. [Four native exact targets](../../results/native-nafx-warm-002000/exact-targets.png) · [IFC ISO 700](../../results/native-nafx-warm-002000/ifc-iso700.png) · [ISO 1600](../../results/native-nafx-warm-002000/ifc-iso1600.png) · [ISO 2500](../../results/native-nafx-warm-002000/ifc-iso2500.png) · [Full native receipt](../../results/native-nafx-warm-002000/fixed-run.json)
