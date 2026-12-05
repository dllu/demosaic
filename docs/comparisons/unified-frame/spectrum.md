# Using the two green Bayer phases inside the DRUNet bottleneck

This comparison asks whether a unified network can make better use of faint repeating structures when it receives explicit evidence from the native green photosites. In the earlier [material training experiment](factorial.md), both left cab-mesh contrasts were near 3% after 13,000 updates. Both directions are visible in measurements taken before the decoder.

The phase-spectrum branch replaces window attention with one input to the ordinary stride-eight DRUNet bottleneck. Its phase-shared stem, WB and matrix, clipping thresholds, noise-anchored signed GAT, blind radial fit, decoder and RGB prediction are identical to the [attention model](README.md). There is one learned 64-to-512 projection at the bottleneck entrance. The selected projection can be set to zero to measure its effect on the final RGB output. [Implementation](../../../src/demosaic/green_spectrum.py)

The measurement uses overlapping 128×128-native-pixel windows. In each window the model excludes saturated samples, subtracts each green phase’s weighted local mean and takes its tapered Fourier transform. It aligns the two phases to the same physical origin. Independent shot and read noise has zero expected cross power, while a resolved, correctly phased image structure contributes positive cross power. A continuous Wiener gain uses the common signal estimate, a noise floor in GAT coordinates and the number of frequencies in the window. Overlap-add carries the measured signal back to native sensor locations. The ordinary encoder features tell the decoder about color, edges and where materials end. The approximation to the noise distribution is least accurate near black and clipping. [CFA phase, blank, censored and odd-size tests](../../../tests/test_green_spectrum.py)

The training comparison forks the A100 attention trajectory at update 33,000. Shared raw weights, EMA weights and Adam moments transfer by parameter name. The new projection starts at zero. Both branches then use the same photographs, optical and noise draws, teacher schedule, loss, optimizer schedule and 31,000 updates of eight examples. Both trajectories end at 64,000 updates. The checkout exports each branch separately. The Ochanomizu platform and cab, IFC and Union Pacific capture families stay outside the training corpus. [Trainer](../../../scripts/train_frame_response.py)

The handoff audit checks every shared raw tensor and EMA tensor and all three Adam tensors for each shared parameter tensor. The removed attention block has 131,076 parameters. The new projection has 32,768. The spectrum network has 32,930,855 trainable parameters in total. [Exact transfer audit](../../results/unified-frame-spectrum-v9/handoff.json) · [Bound optimizer, source snapshot, and training schedule](../../results/unified-frame-spectrum-v9/launch.json)

The 64k green-spectrum model has a 2.59 px star edge and lower distant lamp interference than the matched 64k attention branch. Its photo score is 0.018 dB lower, its amplified flat-field chroma is higher, and both models recover only about 8% of the nominal left cab mesh. The attention EMA is the packaged standalone model. [Native inspection and selection](#native-review-and-model-choice)

## Completed matched trajectories

The phase-spectrum branch completed 31,000 additional updates on the Colab A100 in 3,658.90 s. The shared prefix took 3,958.46 s. Including that prefix, the trajectory saw 512,000 training examples over 64,000 updates. The matched attention continuation took 3,654.70 s after the fork. All 310 commonly logged update positions have the same training domain and the domain totals match exactly. The evaluated FP16-storage EMA has SHA256 `fdc0f318ed8841de9e6773a3104d4a4def7fb1e6ea97d94dd3afd539e3520ed7`. The archived FP32 EMA and Adam checkpoint are separately identified. [Training recipe and counts](../../results/unified-frame-spectrum-v9/training.json) · [Parameter changes by group](../../results/unified-frame-spectrum-v9/trainable-update.json) · [Training time, logs, checkpoints and released A100](../../results/unified-frame-spectrum-v9/compute.json)

## Photo quality and independent noise

| Model | 427 photos / known / unseen cameras (dB) | 128 simulated-CA photos (linear dB) | 512-photo total SNR Δ vs Quality, low / middle / high (dB) |
|---|---|---|---|
| Quality | 37.247 / 54.337 / 53.978 | 34.55 | Reference |
| Direct CA | 33.292 / 52.774 / 51.813 | 39.57 | -3.57 / -2.43 / -1.75 |
| Spectral CA | 37.094 / 54.194 / 53.767 | 36.33 | -0.08 / -0.02 / -0.08 |
| Optical Joint | 37.245 / 54.336 / 53.909 | 36.98 | 0.17 / 0.18 / 0.17 |
| Shared parent, 33k | 36.670 / 53.143 / 53.082 | 36.69 | -1.01 / -0.70 / -0.49 |
| Material training, 13k | 36.490 / 53.327 / 52.958 | 36.87 | -1.30 / -0.82 / -0.56 |
| Window attention, 64k | 36.805 / 53.132 / 52.832 | 36.73 | -0.81 / -0.57 / -0.40 |
| Green spectrum, 64k | 36.787 / 53.013 / 52.838 | 36.70 | -0.82 / -0.57 / -0.41 |

Each candidate’s total SNR difference uses Quality on the same independent sensor reads. The two 64k branches additionally share the exact A100 noisy observations. The 427-photo panel has 28 Bayer/noise conditions per photo. The camera panels weight complete scenes. The 128-photo optical panel uses known simulated CA and a camera-linear target. [Paired primary panels](../../results/unified-frame-spectrum-v9/paired-primary.json) · [512 separate photographs and 9,216 readings](../../results/unified-frame-spectrum-v9/confirm-snr.json) · [Linear SNR across the full photo panel](../../results/unified-frame-spectrum-v9/linear-427.json) · [Displaced and zero-CA optical controls](../../results/unified-frame-spectrum-v9/optical.json)

## Native photographic comparisons

| Model | Nominal left (%) | Nominal right (%) | Station-fit left (%) | Station-fit right (%) |
|---|---|---|---|---|
| Quality | 6.0 / 7.6 | 18.8 / 12.4 | 15.0 / 16.6 | 24.3 / 19.9 |
| Optical Joint | 76.9 / 65.5 | 68.9 / 72.5 | 69.1 / 56.6 | 68.3 / 69.6 |
| Shared parent, 33k | 3.5 / 2.8 | 30.6 / 8.9 | 27.5 / 27.1 | 50.3 / 30.2 |
| Materials, 13k | 3.0 / 3.0 | 28.3 / 11.5 | 17.2 / 16.4 | 60.1 / 36.5 |
| Window attention, 64k | 8.6 / 7.1 | 46.1 / 29.1 | 29.6 / 40.1 | 49.8 / 50.4 |
| Spectrum disabled, same weights | 7.7 / 7.7 | 44.9 / 28.1 | 27.5 / 35.5 | 47.3 / 46.4 |
| Green spectrum, 64k | 8.0 / 7.8 | 46.4 / 29.9 | 28.6 / 37.3 | 48.8 / 48.6 |

Each cell lists the two wire directions separately. The ISO 100 reference is a separate f/5.6 capture. “Spectrum disabled” zeroes only the trained projection at inference. The same model weights, full Bayer sensor grid, tile setting and conditioning feed both replays. [Cab crops and straight-out-of-camera JPEGs](../../results/unified-frame-spectrum-v9/cab.png) · [Main platform fence, sky, leaves and building](../../results/unified-frame-spectrum-v9/platform.png) · [Matched parent, trained modules, ablation and references](../../results/unified-frame-spectrum-v9/controls/spectrum-native.png) · [Direction and phase controls](../../results/unified-frame-spectrum-v9/controls/spectrum-cab.json) · [Alternate tile grids](../../results/unified-frame-spectrum-v9/grid.json)

| Model | 10–90% width (px) | RGB midpoint spread (px) | Worst under / overshoot / reversal (%) |
|---|---|---|---|
| Quality + EXIF geometric CA | 4.13 | 0.60 | 0.01 / 0.57 / 0.00 |
| Optical Joint | 3.39 | 0.11 | 0.94 / 1.88 / 0.00 |
| Materials, 13k | 2.69 | 0.08 | 0.00 / 0.01 / 0.00 |
| Window attention, 64k | 2.67 | 0.06 | 0.28 / 0.00 / 0.00 |
| Green spectrum, 64k | 2.59 | 0.06 | 0.07 / 0.00 / 0.00 |

On the registered plaque, fine-detail contrast aligned with its camera JPEG increases by 27.1% on the date, 15.9% on the lettering, 15.1% on the white rim, and 13.2% in the wreath relative to identically calibrated geometric Quality. These are signed projections onto the registered JPEG band, whose tone curve and sharpening differ. [Full native plaque at +2 EV and original JPEG](../../results/unified-frame-spectrum-v9/plaque.png) · [Fixed detail regions and correlations](../../results/unified-frame-spectrum-v9/plaque-detail.json) · [Linear star profiles](../../results/unified-frame-spectrum-v9/star-profiles.png) · [Display-code profiles including JPEG](../../results/unified-frame-spectrum-v9/star-profiles-display.png) · [Embedded versus blind inference](../../results/unified-frame-spectrum-v9/plaque-prior-ablation.png)

| Model | Helipad rim response, ISO 700 / 1600 / 2500 | Grid-shift green RMS for the corresponding crops (DN16) |
|---|---|---|
| Quality | 1.002 / 0.937 / 0.948 | 0.241 / 0.481 / 0.419 |
| Optical Joint | 1.002 / 0.916 / 0.937 | 0.374 / 0.291 / 0.381 |
| Materials, 13k | 1.045 / 1.041 / 0.993 | 0.197 / 0.194 / 0.196 |
| Window attention, 64k | 0.948 / 0.953 / 0.996 | 0.216 / 0.216 / 0.210 |
| Spectrum disabled | 0.947 / 0.965 / 1.008 | 0.215 / 0.205 / 0.208 |
| Green spectrum, 64k | 0.952 / 0.967 / 1.007 | 0.216 / 0.205 / 0.208 |

Rim response uses independent green sites in the measured RAW. The paired sky crop reports sensitivity to an alternate tile grid. The camera JPEG has its own exposure rendering. [IFC at ISO 700](../../results/unified-frame-spectrum-v9/ifc-iso700.png) · [ISO 1600](../../results/unified-frame-spectrum-v9/ifc-iso1600.png) · [ISO 2500](../../results/unified-frame-spectrum-v9/ifc-iso2500.png) · [Rim, sky and grid measurements](../../results/unified-frame-spectrum-v9/controls/ifc.json)

## Highlights, chroma and false detail

| Model | 1× / 2.5× / 6× headroom (dB) | Colored-highlight MAE at 2.5× |
|---|---|---|
| Quality | 42.04 / 42.17 / 41.28 | 0.0073 |
| Materials, 13k | 40.93 / 40.64 / 39.71 | 0.0097 |
| Window attention, 64k | 41.31 / 41.02 / 40.04 | 0.0092 |
| Green spectrum, 64k | 41.27 / 40.99 / 39.99 | 0.0092 |

The sampled white ornament core renders sRGB8 (159, 220, 255) and the unsaturated blue point (52, 0, 205). The normalized detector reads and scene-independent synthetic exposures assess different parts of the highlight problem. [Native ornament lights and camera JPEG](../../results/unified-frame-spectrum-v9/ornament-lights.png) · [Detector and display values](../../results/unified-frame-spectrum-v9/ornament-lights.json) · [Simulated headroom and partially clipped colors](../../results/unified-frame-spectrum-v9/headroom.json)

| Model | Flat green / chroma highpass (DN16) | 95th percentile exterior transfer, isolated / crossing / photographic (%) |
|---|---|---|
| Quality | 3.91 / 3.75 | 5.6 / 4.5 / 5.7 |
| Materials, 13k | 8.23 / 8.23 | 6.7 / 11.1 / 5.7 |
| Window attention, 64k | 4.92 / 5.06 | 11.9 / 19.9 / 6.0 |
| Green spectrum, 64k | 5.09 / 5.21 | 11.8 / 18.2 / 6.8 |

Across four registered IFC sky regions, camera-linear chroma RMS between 4- and 16-pixel Gaussian scales is 0.330 / 0.632 / 1.478 DN16 at ISO 700/1600/2500. Quality measures 0.090 / 0.008 / 0.012. In the independent finite-lamp intervention, the average reconstructed change more than 64 pixels from the added light is 1.70 DN16 RMS. [Open-sky crops at three tile overlaps](../../results/unified-frame-spectrum-v9/open-sky-grid.json) · [Amplified flat-field residuals](../../results/unified-frame-spectrum-v9/flat-nulls.png) · [Finite crossings with exact targets](../../results/unified-frame-spectrum-v9/crossing-leakage.png) · [Photographic texture boundaries](../../results/unified-frame-spectrum-v9/photographic-leakage.png) · [Light and geometry interventions](../../results/unified-frame-spectrum-v9/physical-controls.json)

| Measurement | Independent sources | Attention / green spectrum | Spectrum minus attention, mean [95% interval] |
|---|---|---|---|
| Low-noise total SNR (dB) | 512 | 29.994 / 29.982 | -0.011 [-0.024, +0.002] |
| Middle-noise total SNR (dB) | 512 | 27.901 / 27.892 | -0.009 [-0.019, +0.004] |
| High-noise total SNR (dB) | 512 | 25.201 / 25.183 | -0.018 [-0.031, -0.007] |
| 6× headroom (dB) | 96 | 40.038 / 39.995 | -0.043 [-0.089, -0.002] |
| Intact wire signal (%) | 96 | 43.027 / 42.777 | -0.250 [-0.485, -0.007] |
| False wire in gap (%) | 96 | 5.283 / 5.309 | +0.026 [-0.170, +0.227] |
| Flat-field chroma (DN16) | 96 | 5.064 / 5.206 | +0.142 [+0.113, +0.176] |
| Exterior transfer on photographs (%) | 32 | 1.698 / 1.730 | +0.032 [-0.318, +0.534] |
| Distant response to finite lamp (DN16) | 96 | 1.910 / 1.699 | -0.212 [-0.358, -0.095] |

The intervals are source-paired marginal 95% bootstrap intervals. Each wire measurement has 96 independently simulated scenes. The photographic texture and SNR comparisons use their own held-out sources. On 24 nonzero simulated lenses, the single-patch red/blue errors are 0.538 / 0.718 px, and the shared fit gives 0.491 / 0.664 px. On the plaque, blind error relative to the embedded radial table is 0.784 / 0.183 px RMS. [All paired statistics and bound observations](../../results/unified-frame-spectrum-v9/matched-endpoints.json) · [Manufacturer and estimated fields on four GFX exposures](../../results/unified-frame-spectrum-v9/real-radial.png) · [Independent simulated lenses](../../results/unified-frame-spectrum-v9/physical-controls.json) · [Intact wires and gaps](../../results/unified-frame-spectrum-v9/wires.json)

## Exact optical crops and public inference time

The following native crops show noisy CFA, Quality with geometric CA correction, the unified reconstruction and the known target. All four columns use the same 96×96 observation and 0 EV display. [Sources, crop coordinates, noise and checkpoint hashes](../../results/unified-frame-spectrum-v9/triplets.json) · [Additional exact bark, fur and architectural crops](../../results/unified-frame-spectrum-v9/exact-targets.png) · [Six native Q2, Sony and GFX 50R crops](../../results/unified-frame-spectrum-v9/three-cameras.png) · [Full 37-case replay receipt](../../results/unified-frame-spectrum-v9/fixed-run.json)

![Native sunflower crop and exact target](../../results/unified-frame-spectrum-v9/target-1.png)

![Native roof and window crop and exact target](../../results/unified-frame-spectrum-v9/target-2.png)

| CLI and lens setting | 102 MP cab frame (s) | 475×244 plaque crop (s) |
|---|---|---|
| Quality | 31.31 | 4.68 |
| unified-frame-v7 | 30.98 | 3.14 |
| unified-frame-spectrum-v9 | 30.93 | 3.13 |
| unified-frame-spectrum-v9 (blind) | 31.79 | 3.19 |

The GB10 measurements include decoding, calibration, restoration, blending, TIFF writing and process startup. Full-frame and crop times are means of two cycles in reversed order. [Per-export times and settings](../../results/unified-frame-spectrum-v9/timings.json) · [Full version history](../../performance-history.md)

## Native review and model choice

The plaque's stars retain a tonal gradient and the raised-looking edges of the gold characters are visible. The upper arcs of the date, shields and outer rim separate more clearly from black than in geometrically corrected Quality. Fine wreath needles still merge compared with the more contrasty camera JPEG. Camera-linear star edge widths remain above half the geometric Quality baseline. The separate optical controls show cleaner roof-window edges and a distinct sunflower rim, while losing fine tile rows and the flower's individual florets.

On Ochanomizu, most left cab crossings disappear over the dark panel. The right retains one stronger diagonal, with a weaker second family. At the station-fitted noise setting more crossings appear, together with uneven green and purple variation. The platform's larger diamonds, structural braces and leaf outlines persist, and its overcast sky looks even at +2 EV. Inspection of the 64k and projection-disabled panels shows a slight increase in right mesh contrast. Disabling the projection changes the left nominal responses by only 0.28 and 0.10 percentage points. It costs 1.55 and 1.84 points on the right. Across both profiles, the largest contribution is 2.17 points. The two separately exposed camera JPEGs and ISO 100 crops retain more complete openings. [Both cab profiles and JPEGs](../../results/unified-frame-spectrum-v9/cab.png) · [Both branches and ablation](../../results/unified-frame-spectrum-v9/controls/spectrum-native.png)

At IFC the smooth rim extends through the dark side of the deck, with the best visible arc at conditioning ISO 700 and 1600. At 2500 broad diagonal changes in sky color show through at +4 EV. The separate ornament shows a cyan core where Quality renders white. The synthetic crossing target exposes excess long diagonals continuing over the other material. In the photographic overlay, the doorway and lattice sharpen, while thin low-contrast foreground edges soften. At native scale the Q2 rocks have less colored separation, the Sony windows preserve the shadowed rim and the GFX 50R concrete retains its grain. The Handorf beams and brick boundaries remain clearer than its small decorations. The pattern on the Almaty dome and strand-level fur detail still fall short of the exact targets.

The green-spectrum path has a measurable but small effect on cab contrast. Its star transitions are slightly narrower and its distant lamp response is smaller. The attention model has higher ordinary-photo scores and repeat-exposure total SNR at all three noise levels, lower amplified flat-field chroma, and stronger mesh at station-fit conditioning. We selected the attention checkpoint for the packaged `unified` research mode. Quality remains the general reference and Spectral CA retains more real cab mesh. The green-spectrum EMA remains available from the source checkout with `--mode unified --checkpoint src/demosaic/weights/unified-gat-spectrum.safetensors`. [Packaged sensor-frame model](README.md) · [Mode guidance](../../current-model.md)
