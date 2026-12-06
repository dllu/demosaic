# What changes across independent Bayer readouts

The full 427-photo result was 37.212 dB, down 0.035 dB from Quality (paired 95% interval −0.048 to −0.023). [Paired 427-photo scores](../../results/photographic-phase-1152/paired-primary.json)

The trained photographic decoder reached 54.083 dB on the five unseen camera scenes. Quality measured 53.978 dB and the matched material control measured 53.941 dB. The mean difference from Quality is +0.104 dB, with a paired whole-scene interval of −0.032 to +0.308. The known-camera result falls to 54.231 dB, compared with 54.337 for Quality. On the real ISO 6400 cab, the faint left direction falls from 28.9% to 24.4% of the separate ISO 100 exposure. [Measured camera rows](../../results/unified-shared-decoder-cameras/comparison.json) · [Registered cab profiles](../../results/photographic-phase-1152/cab-contrast.json)

## Photograph-trained weights

The one-pass model merges rank-four changes into the existing stem, encoder, two decoder scales and output convolution. Training took 2,092.6 seconds for 6,758 examples and 1,152 updates on GB10. The exported weights use moving averages of the low-rank factors. The training bank contains 1,024 admitted photographs with recurring structures, single dominant structures and controls. The train/holdout split uses the source hash. [Parent, optimizer and SHA256](../../results/photographic-phase-1152/checkpoint.json) · [Training mixture and budget](../../results/photographic-phase-1152/training.json)

A fresh evaluation used 144 acquisitions and 779 individual examples. On surfaces with multiple recurring structures, the model gains 0.205 dB sensor PSNR and 1.112 dB repeat-only SNR over its parent. On surfaces with one dominant structure those gains are 0.287 and 1.234 dB. The signed responses to intact and occluded texture weaken by roughly one percentage point, and the RMS response beyond the changed material increases by 2.71 DN16 on the multiple-structure group. Ordinary photo display PSNR falls by 0.136 dB. The gains come principally from stronger denoising. [Per-domain and per-frequency results](../../results/photographic-phase-1152/heldout-photos.json) · [All acquisitions](../../results/photographic-phase-1152/heldout-photos.json.gz)

![Native simulated surface with multiple recurring details](../../results/photographic-phase-1152/photographic-multiple-triplet.png)

![Native simulated surface with one dominant detail](../../results/photographic-phase-1152/photographic-single-triplet.png)

Each image contains a 112 × 112 native window, from a single noisy observation through the two decoders to its exact simulated target. The gallery receipt gives the per-source exposure, noise, weights, coordinates and display transform. [Crop provenance](../../results/photographic-phase-1152/heldout-photos.json)

The four registered cab ratios are 47.9% / 24.4% left and 55.9% / 42.1% right at nominal ISO 6400. At the station-fit conditioning they are 42.5% / 28.7% and 51.0% / 40.3%. Below the rail, the weak left crossings are faint against the cab. The overcast sky remains smooth. Dark depressions remain in the station fence. The IFC +4 EV truss fades as conditioning rises from ISO 700 to 2500. The calibrated plaque gives 3.23 px transitions and a 0.083 px channel spread. In the other-camera review the blue Q2 shadow, partly clipped aircraft and GFX stone seam resemble their parent crops. [Cab and two JPEGs](../../results/photographic-phase-1152/cab.png) · [Platform](../../results/photographic-phase-1152/platform.png) · [IFC](../../results/photographic-phase-1152/ifc-iso700.png) · [Plaque](../../results/photographic-phase-1152/calibrated-plaque-camera.png) · [Q2, Sony and GFX 50R](../../results/photographic-phase-1152/three-cameras.png)

## Which trained weights changed the cab

Restoring the original six output convolution rows recovered less than 0.1 percentage point of the weak left diagonal. Applying only the trained stem and first encoder scale to the original model captured most of the unseen-camera gain and most of the loss on that diagonal. The decoder scales contributed a smaller change in the same direction. Each row uses identical RAW inputs, lens geometry, exposure and noise conditioning. These are diagnostic weight substitutions with the original deployment architecture. [Exact layer masks, checkpoint hashes and 162 camera observations for each substitution](../../results/photographic-phase-1152/layer-attribution/summary.json)

| Trained weights present | Known cameras, dB | Unseen cameras, dB | Weak left cab, nominal ISO 6400 |
| --- | ---: | ---: | ---: |
| Starting model | 54.319 | 53.941 | 28.9% |
| Stem, input convolution and first encoder scale | 54.235 | 54.068 | 25.5% |
| Upper two decoder scales | 54.317 | 53.974 | 26.9% |
| Output convolution alone | 54.318 | 53.946 | 28.9% |
| All fitted weights | 54.231 | 54.083 | 24.4% |

Below the horizontal rail in the left crop, the input-layer changes weaken fine crossings while preserving the upright green rail. The output-only crop closely resembles the starting model. [Nominal ISO 6400, native crops](../../results/photographic-phase-1152/layer-attribution/iso6400.png) · [Station noise fit, native crops](../../results/photographic-phase-1152/layer-attribution/station-fit.png)

## Separating pattern-dependent bias from repeat noise

We simulated six hundred eighty-eight single RAW exposures from 86 withheld source shards. Each scene was acquired twice through all four Bayer patterns, with the same incident optical image, registration, exposure and ADC. Comparing independent readouts yields three contributions to the mean squared single-exposure error. They are the systematic error common to all patterns, the additional systematic error associated with the Bayer pattern, and the variance across photon and read noise. Their signed estimates sum to the ordinary single-exposure MSE for each scene. [Simulator and decomposition](../../../scripts/cfa_repeat_training.py) · [Independent-noise and registration tests](../../../tests/test_cfa_repeat_training.py)

| Optics | Shards | Sensor PSNR gain over Quality | Display PSNR gain over Quality | Unified sensor MSE, common / Bayer / repeat |
| --- | ---: | ---: | ---: | ---: |
| Focused | 29 | +0.149 dB | -0.249 dB | 50.4% / 18.2% / 31.4% |
| Circular aperture | 29 | +1.490 dB | +1.287 dB | 73.5% / 9.4% / 17.0% |
| Matched Gaussian | 28 | +0.893 dB | +1.561 dB | 71.4% / 9.5% / 19.1% |

These rows compare the circular-pupil decoder to Quality plus geometric CA at the same known field. With a circular aperture, the unified model has less total error, but roughly 9% of its remaining sensor error is associated with the Bayer pattern. On the focused draws this fraction rises to 18%. The table averages fractions per source, so a single bright crop cannot dominate them. [Signed per-source observations and uncertainty](../../results/unified-cfa-readouts/summary.json) · [Frozen observations](../../results/unified-cfa-readouts/cfa-results.json.gz)

On the actual left cab, clipping the green high-pass measurements at four estimated noise standard deviations retains 99.3% of the weak-direction sinusoidal amplitude at nominal ISO 6400. The corresponding station-fit value is 98.7%. The measurement uses the two green lattices with their native phase offsets over the same 160 × 160 patch. This attenuation accounts for little of the weak diagonal. [Native crop, frequencies and noise profiles](../../results/unified-cfa-readouts/cab-censoring.json)

The [camera and optical endpoint comparison](optical-teacher-controls.md) tracks the fixed 427-photo and six-repeat scores separately from this source-controlled study.

## Can internal activation thresholds separate noise from detail?

Two fits change the thresholds of 768 channels in eight existing decoder activations. The first learns one shift per channel. The second also uses the read standard deviation at black and total noise at 18% sensor exposure. Both start from the circular-pupil decoder. Each takes 480 updates and 2,820 training exposures. Together they took 1,406 seconds on GB10. Inference uses the frozen parent and the FP32 moving average of its fitted table. [Paired training and source hashes](../../results/unified-threshold-controls/fit.json) · [Constant table and composed checkpoint](../../results/constant-threshold-480/checkpoint.json) · [Noise-conditioned table and composed checkpoint](../../results/noise-threshold-480/checkpoint.json) · [Inference implementation](../../results/unified-threshold-controls/replay.py)

| Model | Known cameras, dB | Unseen cameras, dB | Nominal left cab, two diagonals | Nominal right cab, two diagonals |
| --- | ---: | ---: | ---: | ---: |
| Quality | 54.337 | 53.978 | 6.0% / 7.6% | 18.8% / 12.4% |
| Circular-pupil parent | 54.295 | 53.893 | 49.6% / 29.0% | 58.8% / 49.8% |
| Constant thresholds | 54.288 | 54.017 | 47.8% / 26.5% | 56.1% / 45.5% |
| Noise-conditioned thresholds | 54.249 | 54.044 | 48.2% / 26.6% | 56.6% / 45.9% |

At the measured station noise profile the conditioned model reaches 43.6% / 33.1% on the left and 52.4% / 44.5% on the right. The lower left crossings stay faint. The platform sky stays smooth, with muted fine leaves and dark pits in the larger fence. At +4 EV the IFC truss loses contrast at conditioning ISO 2500. The tower boundary remains continuous through the inspected crop. The plaque retains the date and star outlines, with weaker relief than the camera JPEG. The Q2 shadow has little chroma variation, the Sony fuselage highlight remains clipped, and the GFX 50R masonry seam is visible. [Constant thresholds, camera scores](../../results/constant-threshold-480/camera-panels.json) · [Conditioned thresholds, camera scores](../../results/noise-threshold-480/camera-panels.json) · [Cab and both independent JPEGs](../../results/noise-threshold-480/cab.png) · [Platform](../../results/noise-threshold-480/platform.png) · [IFC at 2500](../../results/noise-threshold-480/ifc-iso2500.png) · [Plaque](../../results/noise-threshold-480/plaque.png) · [Three additional cameras](../../results/noise-threshold-480/three-cameras.png)

Across 42 fresh multiple-texture acquisitions the conditioned table gains 0.075 dB in sensor PSNR and 0.940 dB in repeat-only SNR over its parent. On 14 native camera draws it loses 0.164 dB sensor PSNR. Both threshold fits increase the signed photographic phase penalty. The 168-acquisition component study and both complete measured-camera panels cover these two tables. The full 427-photo panel is outside this component study. [Per-domain comparisons and underlying observations](../../results/unified-threshold-controls/summary.json)

![Constant thresholds, Almaty at native scale](../../results/constant-threshold-480/fixed-triplet-1.png)

![Constant thresholds, Handorf at native scale](../../results/constant-threshold-480/fixed-triplet-2.png)

![Noise-conditioned thresholds, Almaty at native scale](../../results/noise-threshold-480/fixed-triplet-1.png)

![Noise-conditioned thresholds, Handorf at native scale](../../results/noise-threshold-480/fixed-triplet-2.png)

Both sets use matched 128 × 128 native crops, ISO 6400 conditioning and +3 EV display. The noisy previews, camera matrices, exact target and sensor coordinates are shared. Brick edges and roof facets remain softer than the exact targets. [Constant-threshold crop sources](../../results/constant-threshold-480/fixed-triplets.json) · [Conditioned-threshold crop sources](../../results/noise-threshold-480/fixed-triplets.json)

## Does more context recover the second orientation?

On 24 acquisitions with two recurring structures, the circular-pupil model recovered 76.6% and 59.8% of the two signed photographic projections with a 192-pixel field. Increasing the field to 384 pixels gave 77.1% and 60.3%. The paired 95% source interval for the second change spans −0.01 to +1.18 percentage points. All predictions were measured in the same central 160 × 160 pixels with the same simulated RAW samples, exact target and camera calibration. The sample contained 21 distinct foreground photographs. [Binding, individual sources and intervals](../../results/unified-texture-context/summary.json) · [Two readouts, both fields and three Fourier windows](../../results/unified-texture-context/context-observations.json.gz)

| Model | First / second response, 384 px | Sensor PSNR on these surfaces |
| --- | ---: | ---: |
| Quality with geometric CA | 66.3% / 52.6% | 50.54 dB |
| Circular pupil | 77.1% / 60.3% | 51.37 dB |
| Photographic phase | 75.3% / 57.5% | 51.43 dB |

These are signed projections at two frequencies selected from the exact clean material, measured with 128-pixel Hann windows. A reliability term discounts weak target coefficients. Each source receives equal weight. The real cab comparison uses a different measure against a second photograph. [Photographic measurement](../../../scripts/photographic_phase_risk.py)

We also tested whether another wire family biases each directional amplitude estimate. A simultaneous fit controls for the other two templates using the inverse variance of the Bayer sites. On 96 fresh pairs with an interrupted crossing, the 95th percentile of unwanted transfer 6–12 pixels past the boundary moved from 17.0% to 16.9%. Intact transfer moved from 100.9% to 100.2%. On the real cab the nominal left response moved from 49.6% / 29.0% to 47.6% / 29.2%. At the station-fit noise level it moved from 46.7% / 37.5% to 45.0% / 37.9%. The horizontal rail and green post remain visible. Under the rail the second family stays faint. The independent ISO 100 image resolves crossings across a larger part of that area. [Frozen linear outputs and simulated observations](../../results/unified-texture-context/sector-observations.tar.xz)

![Native cab under both noise assumptions with independent camera JPEGs and the ISO 100 reference](../../results/unified-texture-context/cab.png)

## How much blur can the RAW independently identify?

We fitted slanted edge profiles to individual green photosites, retaining angular phase coverage, signal-to-noise and fit residual checks. On 96 generated charts the median fitted widths were 0.45, 0.62, 0.89, 1.27, 1.70 and 2.23 native pixels for Gaussian optical widths of 0.35, 0.55, 0.85, 1.25, 1.70 and 2.20 before pixel-area integration.

With ordinary withheld QI photographs the scene edges have their own widths. For 128 sources with additional Gaussian blur of 0, 0.45, 0.90 or 1.60 pixels, respectively 39, 43, 50 and 65 sources yielded four or more accepted edges. The median lower-fifth width across those supported sources measured 0.32, 0.55, 0.98 and 1.64 pixels. Coverage depends on the scene. In particular, a wide edge in one photograph can also reflect the subject or focal plane. [Estimator and validation programs](../../results/unified-texture-context/operators.tar.xz) · [Every photographic and generated edge fit](../../results/unified-texture-context/edge-observations.tar.xz)

With the registered evaluation crops and a 64-pixel margin excluded, the 10th percentile of fitted width was 0.77 px across 263 plaque-frame edges, 0.74 px across 71 cab-frame edges and 0.90 px across 34 IFC-frame edges. These are effective green widths sampled across each frame. They cannot establish the PSF of an individual star, wire or helipad strut. The circular-pupil checkpoint continues to use the measured aperture prior. [Native coordinates, exposures and fitted widths](../../results/unified-texture-context/edge-observations.tar.xz)
