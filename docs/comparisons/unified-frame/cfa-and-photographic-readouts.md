# What changes across independent Bayer readouts

The trained photographic decoder reached 54.083 dB on the five unseen camera scenes. Quality measured 53.978 dB and the matched material control measured 53.941 dB. The mean difference from Quality is +0.104 dB, with a paired whole-scene interval of −0.032 to +0.308. The known-camera result falls to 54.231 dB, compared with 54.337 for Quality. On the real ISO 6400 cab, the faint left direction falls from 28.9% to 24.4% of the separate ISO 100 exposure. [Measured camera rows](../../results/unified-shared-decoder-cameras/comparison.json) · [Registered cab profiles](../../results/photographic-phase-1152/cab-contrast.json)

## Photograph-trained weights

The one-pass model merges rank-four changes into the existing stem, encoder, two decoder scales and output convolution. Training took 2,092.6 seconds for 6,758 examples and 1,152 updates on GB10. The exported weights use moving averages of the low-rank factors. The training bank contains 1,024 admitted photographs with recurring structures, single dominant structures and controls. The train/holdout split uses the source hash. [Parent, optimizer and SHA256](../../results/photographic-phase-1152/checkpoint.json) · [Training mixture and budget](../../results/photographic-phase-1152/training.json)

A fresh evaluation used 144 acquisitions and 779 individual examples. On surfaces with multiple recurring structures, the model gains 0.205 dB sensor PSNR and 1.112 dB repeat-only SNR over its parent. On surfaces with one dominant structure those gains are 0.287 and 1.234 dB. The signed responses to intact and occluded texture weaken by roughly one percentage point, and the RMS response beyond the changed material increases by 2.71 DN16 on the multiple-structure group. Ordinary photo display PSNR falls by 0.136 dB. The gains come principally from stronger denoising. [Per-domain and per-frequency results](../../results/photographic-phase-1152/heldout-photos.json) · [All acquisitions](../../results/photographic-phase-1152/heldout-photos.json.gz)

![Native simulated surface with multiple recurring details](../../results/photographic-phase-1152/photographic-multiple-triplet.png)

![Native simulated surface with one dominant detail](../../results/photographic-phase-1152/photographic-single-triplet.png)

Each image contains a 112 × 112 native window, from a single noisy observation through the two decoders to its exact simulated target. The gallery receipt gives the per-source exposure, noise, weights, coordinates and display transform. [Crop provenance](../../results/photographic-phase-1152/heldout-photos.json)

The four registered cab ratios are 47.9% / 24.4% left and 55.9% / 42.1% right at nominal ISO 6400. At the station-fit conditioning they are 42.5% / 28.7% and 51.0% / 40.3%. Below the rail, the weak left crossings are faint against the cab. The overcast sky remains smooth. Dark depressions remain in the station fence. The IFC +4 EV truss fades as conditioning rises from ISO 700 to 2500. The calibrated plaque gives 3.23 px transitions and a 0.083 px channel spread. In the other-camera review the blue Q2 shadow, partly clipped aircraft and GFX stone seam resemble their parent crops. [Cab and two JPEGs](../../results/photographic-phase-1152/cab.png) · [Platform](../../results/photographic-phase-1152/platform.png) · [IFC](../../results/photographic-phase-1152/ifc-iso700.png) · [Plaque](../../results/photographic-phase-1152/calibrated-plaque-camera.png) · [Q2, Sony and GFX 50R](../../results/photographic-phase-1152/three-cameras.png)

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
