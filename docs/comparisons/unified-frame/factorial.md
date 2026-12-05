# Independently exposed crossing materials

This matched training experiment tests whether a model can learn to recover two crossing structures, including their real gaps, without transferring a pattern onto an unrelated surface. It uses the same 33,029,163-parameter sensor-frame DRUNet at inference as the main 64,000-update study. [Network and sensor model](README.md)

## Matched training branches

Both branches started with the same raw parameters, EMA and Adam moments after 9,000 A100 updates. Each trained for 4,000 further updates of eight examples. The control continued the original A100 schedule. The experimental branch ran on the local GB10 and replaced two of each sixteen updates. For those updates a training photograph provided the backdrop for two finite, partly interrupted materials. Four exposures contained neither, either or both structures. They shared their camera, Bayer pattern, blur, saturation calibration and spatially varying lens field. Each received a fresh photon and read-noise draw. All other slots used the same data schedule and seeds. The change in GPU is a limitation of this comparison. [Bound parent and control](../../results/unified-frame-factorial-v8/launch.json) · [Training source](../../results/unified-frame-factorial-v8/training-source.tar.gz)

The additional loss estimates both materials’ amplitudes jointly over native 64×64-pixel windows. It penalizes missing contrast where the material exists and false contrast where it ends. A weight derived from the simulated Bayer photon counts reduces the contribution of structures the detector barely resolves. The Ochanomizu mesh, IFC helipad and Union Pacific sign are held out. [Loss and exposure simulator](../../../scripts/unified_factorial_training.py) · [Training driver](../../../scripts/train_frame_response.py)

The experiment completed 32,000 examples in 617.47 seconds on the GB10. The matched four-thousand-update interval on the A100 took 478.53 seconds. Exactly 4,000 examples used the changed exposure design. The evaluated FP16-storage EMA has SHA256 `847bae1a500380edf64edf81b49cc68c36f0547a0c0f84e199b267da193e8fee`. The archive also identifies the FP32 EMA and full resumable optimizer. [Training receipt](../../results/unified-frame-factorial-v8/training.json) · [Compute and weights](../../results/unified-frame-factorial-v8/compute.json) · [Parameter changes since step 9,000](../../results/unified-frame-factorial-v8/trainable-update.json)

## Registered native crops

On the left cab panel the surface behind the rail is nearly smooth in both 13,000-update branches. On the right, the new branch recovers a stronger diagonal at station-fit conditioning. Crossings remain incomplete, and a weak green tint follows some streaks. At nominal ISO 6400 the second right-hand direction weakens. The platform’s larger fence diamonds survive. The overcast sky looks smooth in all three matched outputs, and the building supports remain distinct. Foliage is softer than the separate f/5.6 ISO 100 exposure. [Native parent, equal-step control and foreground materials](../../results/unified-frame-factorial-v8/matched-native.png) · [Both cab crops, noise settings and camera JPEGs](../../results/unified-frame-factorial-v8/cab.png) · [Platform foliage, fence, building and sky](../../results/unified-frame-factorial-v8/platform.png)

The IFC helipad rim is perceptible through a larger part of the arc in the material branch. Its green response against measured photosites was 1.045, 1.041 and 0.993 at conditioning ISO 700, 1600 and 2500. The matched continuation gave 1.000, 0.944 and 0.875. The dark sky has broad, low-contrast color variation at +4 EV. I could see the tower boundary and bright-window spill. The former repeat model’s sharp vertical break through the rim is absent in these two 13,000-update renders. [Helipad at 700](../../results/unified-frame-factorial-v8/ifc-iso700.png) · [1600](../../results/unified-frame-factorial-v8/ifc-iso1600.png) · [2500](../../results/unified-frame-factorial-v8/ifc-iso2500.png) · [Rim and grid measurements](../../results/unified-frame-factorial-v8/ifc.json)

The Union Pacific date, lettering, border and shields have less visible color separation than Quality with geometric EXIF correction. Gray gradients remain across the stars, and the fine wreath needles are softer than in the camera JPEG. The median 10–90% star edge is 2.69 px with 0.078 px RGB midpoint spread, versus 4.13 px and 0.604 px for geometric Quality. The worst bright excursion on the registered row is 0.013% of local contrast. This reaches 65% of the baseline transition width. [Native plaque and same-exposure Provia JPEG](../../results/unified-frame-factorial-v8/plaque.png) · [Camera-linear profiles](../../results/unified-frame-factorial-v8/star-profiles.png) · [Registered RGB profiles including the JPEG](../../results/unified-frame-factorial-v8/star-profiles-display.png)

The Q2 rock ridges have less yellow/blue separation. The Sony fuselage windows have crisp boundaries against the bright surface. The GFX 50R concrete grain looks close to the parent at native scale. On the Handorf and Almaty exact targets, roof and window outlines survive more consistently than the small masonry or patterned round ornament. The sunflower center still lacks individual florets. The second exact optical test shows cleaner window frames while losing rows of roof tiles. [Q2, Sony and GFX 50R](../../results/unified-frame-factorial-v8/three-cameras.png) · [Exact photographic crops](../../results/unified-frame-factorial-v8/exact-targets.png) · [Exact optical crop coordinates, conditioning and hashes](../../results/unified-frame-factorial-v8/triplets.json)

![Native sunflower crop with noisy CFA, geometric Quality, the material-state model and the exact target](../../results/unified-frame-factorial-v8/target-1.png)

![Native roof and windows with the same methods and exact target](../../results/unified-frame-factorial-v8/target-2.png)

The separate GFX100S ornament exposure exposes a highlight limitation. A core that Quality rendered white becomes lavender at sRGB8 (137, 148, 255). A genuine unsaturated blue sample renders (62, 31, 168) versus Quality’s (0, 0, 251). The camera JPEG provides a same-exposure rendering with a different tone and color transform. On 96 test photographs the material branch scores 40.93, 40.64 and 39.71 dB at 1×, 2.5× and 6× headroom. Quality scores 42.04, 42.17 and 41.28 dB. [Native ornament lights](../../results/unified-frame-factorial-v8/ornament-lights.png) · [Raw and rendered probe values](../../results/unified-frame-factorial-v8/ornament-lights.json) · [Exact headroom panel](../../results/unified-frame-factorial-v8/headroom.json)

Over four real sensor frames the blind fit tends to underestimate the magnitude of the manufacturer’s radial profile. On the plaque its RMS difference from the embedded table is 0.79 px for red and 0.19 px for blue over a uniform 65×65 grid. The manufacturer table specifies zero blue displacement in this exposure. On the 24 displaced simulated lenses, sharing the fit across eight patches per lens reduces red/blue endpoint error from 0.535/0.717 to 0.488/0.662 px. The simulation supplies exact displacements. The manufacturer's metadata provides an independent comparison on real photographs. [Real radial fields](../../results/unified-frame-factorial-v8/real-radial.png) · [Source-disjoint lens and clipped-lamp controls](../../results/unified-frame-factorial-v8/physical-controls.json)

In the amplified flat-field residuals, one smooth surface acquires a fine alternating grid and another shows coarser mottling. Average green and chroma high-pass RMS are both 8.23 DN16, compared with 3.91 and 3.75 for Quality. In the synthetic crossing with a continuing wire on a flat surface, some reconstructed traces bend and run beyond the termination. In the photographic boundary examples the model preserves stronger edges on the doorway and lattice, while very weak features on the foreground material disappear. These effects qualify the visually smooth overcast sky and the improvements on the bright plaque. [Amplified flat residuals](../../results/unified-frame-factorial-v8/flat-nulls.png) · [Finite crossings](../../results/unified-frame-factorial-v8/crossing-leakage.png) · [Photographic boundaries](../../results/unified-frame-factorial-v8/photographic-leakage.png)

On the GB10, the public CLI averaged 32.09 s for the 102 MP cab exposure and 3.04 s for the plaque ROI using embedded calibration. Estimating the whole-sensor field took the corresponding exports to 34.22 s and 3.21 s. Quality took 37.40 s and 4.60 s across the same two cycles. These wall times include RAW decoding and TIFF writing. [Per-export times, conditioning and tile counts](../../results/unified-frame-factorial-v8/timings.json)

## Independent exposure noise

On 512 source-disjoint photographs with six independent sensor reads at each noise level, total linear SNR falls below Quality by 1.30, 0.82 and 0.56 dB from low to high noise. The simultaneous 95% intervals for those differences are [−1.46, −1.14], [−0.94, −0.70] and [−0.66, −0.47] dB. At low noise the repeat-only SNR improves by 0.53 dB. That statistic measures consistency across independent exposures. The larger error against true radiance accounts for the lower total SNR. [Per-source bias, variance and total SNR](../../results/unified-frame-factorial-v8/confirm-snr.json)

Across four native IFC sky regions, the green-relative chroma RMS between 4- and 16-pixel Gaussian scales averages 0.487, 0.731 and 0.786 DN16 at conditioning ISO 700, 1600 and 2500. The corresponding Quality figures are 0.090, 0.008 and 0.012. Replaying two shifted tile grids changes this measure's signal at ISO 2500 by 0.049 DN16 RMS on average. Most of the broad variation persists. [Native sky and shifted-grid measurements](../../results/unified-frame-factorial-v8/open-sky-grid.json)

On the canonical panels, the equal-step unmodified model scores 36.511, 53.772 and 53.068 dB on photographs, known cameras and unseen cameras. The material branch scores 36.490, 53.327 and 52.958 dB. The source-paired measurements favor the original training mixture on all three means. [Paired photographs and camera scenes](../../results/unified-frame-factorial-v8/paired-primary.json) · [PSNR history](../../performance-history.md)

In the six registered sign regions, the JPEG-aligned luminance detail increases most on the date (+23.9%) and shields (+19.7%) relative to Quality with the same geometric CA prior. The gold lettering gains 13.7%, white rim 12.3% and wreath 10.8%. All methods use the same regional masks and camera transform. [Matched-detail measurements](../../results/unified-frame-factorial-v8/plaque-detail.json)

## Equal-step results

Across 96 synthetic wire tests, the intervention increases intact response by 10.20 percentage points against its unmodified continuation. It also increases false signal inside a gap by 1.26 points and smooth-background RMS error by 0.53 DN16. On the real cab it helps one right-hand direction more than the other. These results favor retaining the shared training baseline for broader reconstruction. All three noise evaluations below used the same GB10 sensor observations. We compared every observation hash across checkpoints, covering all 9,216 noisy exposures. The independent A100 control evaluations use the same source plan with device-specific noise draws. [Paired source results and bootstrap intervals](../../results/unified-frame-factorial-v8/matched-training.json) · [9k matched reads](../../results/unified-frame-factorial-v8/controls/parent-9000/matched-snr.json) · [13k control matched reads](../../results/unified-frame-factorial-v8/controls/continuation-13000/matched-snr.json)

| Checkpoint | 427 photos / known / unseen cameras (dB) | 128 optical photos (linear dB) | Total SNR Δ vs Quality, low / middle / high (dB) | 1× / 2.5× / 6× headroom (dB) |
|---|---|---|---|---|
| Quality | 37.247 / 54.337 / 53.978 | 34.55 | Reference | 42.04 / 42.17 / 41.28 |
| Parent at 9,000 | 36.442 / 53.477 / 53.250 | 36.66 | -1.23 / -0.80 / -0.58 | 40.86 / 40.57 / 39.70 |
| Unmodified at 13,000 | 36.511 / 53.772 / 53.068 | 36.82 | -1.17 / -0.77 / -0.55 | 40.98 / 40.63 / 39.76 |
| Finite materials at 13,000 | 36.490 / 53.327 / 52.958 | 36.87 | -1.30 / -0.82 / -0.56 | 40.93 / 40.64 / 39.71 |

| Checkpoint | Nominal left (%) | Nominal right (%) | Station-fit left (%) | Station-fit right (%) |
|---|---|---|---|---|
| Quality | 6.0 / 7.6 | 18.8 / 12.4 | 15.0 / 16.6 | 24.3 / 19.9 |
| Optical Joint | 76.9 / 65.5 | 68.9 / 72.5 | 69.1 / 56.6 | 68.3 / 69.6 |
| Parent at 9,000 | 3.7 / 4.5 | 31.3 / 18.0 | 18.2 / 19.4 | 45.9 / 32.6 |
| Unmodified at 13,000 | 1.8 / 2.4 | 22.7 / 14.7 | 11.8 / 11.3 | 47.4 / 31.5 |
| Finite materials at 13,000 | 3.0 / 3.0 | 28.3 / 11.5 | 17.2 / 16.4 | 60.1 / 36.5 |

| Measurement | Parent at 9,000 | Unmodified at 13,000 | Finite materials at 13,000 | Material minus unmodified, mean [95% interval] |
|---|---|---|---|---|
| Intact wire response (%) | 29.40 | 27.21 | 37.41 | +10.20 [+7.74, +12.73] |
| Spurious wire response inside a gap (%) | 2.39 | 1.93 | 3.19 | +1.26 [+0.77, +1.78] |
| Smooth wire backdrop RMS error (DN16) | 5.80 | 5.69 | 6.21 | +0.53 [+0.47, +0.58] |
| Flat / smooth green highpass (DN16) | 8.43 | 7.63 | 8.23 | +0.60 [+0.35, +0.83] |
| Flat / smooth chroma highpass (DN16) | 8.69 | 7.83 | 8.23 | +0.39 [+0.25, +0.53] |
| Absolute exterior transfer on photographic material (%) | 1.64 | 1.82 | 1.99 | +0.17 [-0.17, +0.54] |
| High-noise repeat SNR (dB) | 32.57 | 32.52 | 32.45 | -0.07 [-0.10, -0.04] |

The endpoint, its canonical observations, native replay and two complete controls are bound to the version history. The canonical photo and camera panels and the synthetic optical controls have different targets. Each photographic ISO 100 reference retains its own aperture and exposure. [Historical registry](../../results/version-PSNR-history-corpus-v29.json) · [All registered crops and RAW profiles](../../results/unified-frame-factorial-v8/fixed-run.json) · [Repeat-exposure and registration data](../../results/unified-frame-factorial-v8/matched-native.json)
