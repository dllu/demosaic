# Fitting the shared decoder across cameras and textures

The layerwise fit preserves the real cab response of its starting model. At nominal ISO 6400 the two directions reach 49.6% / 29.0% of the independent ISO 100 exposure on the left and 58.8% / 49.8% on the right. The corresponding baseline gives 49.7% / 28.9% and 58.8% / 49.8%. The weaker left diagonal remains incomplete. The ratio uses coherent signed modulation at each registered direction. The independent exposure has a different aperture and shutter time. [All four crop/profile combinations](../../results/stage-mixture-288/cab-contrast.json)

## One deployment weight set

An optimizer fitted six convex weights for each of nine groups in the same native 33M camera decoder. Training used 288 updates and 1,072 examples over 410.5 seconds on GB10. It saw registered Bayer observations, low-noise camera sources, QI photos, flats, sharp/blurred pairs and woven interventions. The optical and directional calibration stayed at the matched material control. The exported convolution tensors already contain the weighted combination. Each tile runs one decoder. [Stage order and donor coefficients](../../results/stage-mixture-288/mixing-order.json) · [Per-domain counts, split and source hashes](../../results/stage-mixture-288/training.json) · [Checkpoint and optimizer](../../results/stage-mixture-288/checkpoint.json)

The standalone weight set measured 37.268 dB on the 427 photos. Its gain over Quality was 0.0205 dB (paired 95% interval +0.0094 to +0.0312, 298 of 427 wins). Against its own parent it gained 0.0154 dB on average and won on 396 photos. The known and unseen camera means fell by 0.024 and 0.048 dB relative to that parent. [Per-photo and per-camera results](../../results/stage-mixture-288/paired-primary.json) · [Matched parent comparison](../../results/stage-mixture-288/matched-sensor-training.json)

The 120 fresh draws use withheld camera identifiers and a separate QI shard partition for this fit. An ancestor may have seen some of these training-corpus sources. Each entry below averages paired forward differences over the draws in its own domain. [Exact matched observations](../../results/stage-mixture-288/disjoint-rows.json.gz)

| Domain | Draws | Sensor PSNR difference, dB | Display PSNR difference, dB |
| --- | ---: | ---: | ---: |
| flat | 10 | +0.322 | +0.639 |
| native | 20 | +0.026 | +0.022 |
| optics | 10 | -0.005 | +0.046 |
| paired | 30 | +0.037 | Unscored |
| photo | 30 | +0.033 | +0.087 |
| woven | 20 | -0.005 | -0.003 |

The platform fence still has dark diamond-shaped interiors. Overcast sky is smooth. On the plaque the red and cyan outlines visible in Quality are largely suppressed, and the embossed date is softer than the camera JPEG. At +4 EV the IFC truss is clearer at conditioning ISO 700 than at 2500. An open western sky patch has broad, low-contrast variation. The Q2 blue shadow, Sony clipped aircraft highlight and GFX 50R stone seam look similar to the parent. [Platform](../../results/stage-mixture-288/platform.png) · [Cab and camera JPEGs](../../results/stage-mixture-288/cab.png) · [Plaque](../../results/stage-mixture-288/plaque.png) · [IFC](../../results/stage-mixture-288/ifc-iso700.png) · [Other cameras](../../results/stage-mixture-288/three-cameras.png)

![Native Almaty rooftop comparison](../../results/stage-mixture-288/fixed-triplet-1.png)

![Native Handorf timber and masonry comparison](../../results/stage-mixture-288/fixed-triplet-2.png)

The two native exact targets use the same 128 × 128 patch and +3 EV in all columns. The noisy preview uses Malvar demosaicing. [Source images, coordinates, noise, transforms and digests](../../results/stage-mixture-288/fixed-triplets.json)

## Full 33M joint continuation

The joint update trained the full decoder, optical conditioning and directional output for 2,500 updates of eight examples. It started from the combined optical and directional checkpoint. It took 3,767.0 measured training seconds on GB10 after excluding the recorded pause. On the smaller development subset the photo / known / unseen results were 37.083 / 51.945 / 52.506 dB. Quality measured 37.174 / 51.917 / 52.737 dB on that subset. [Timing and training data](../../results/joint-spatial-optics-2500/training.json) · [Development rows](../../results/joint-spatial-optics-2500/development.json) · [Weights](../../results/joint-spatial-optics-2500/checkpoint.json)

![Joint continuation native Almaty comparison](../../results/joint-spatial-optics-2500/fixed-triplet-1.png)

![Joint continuation native Handorf comparison](../../results/joint-spatial-optics-2500/fixed-triplet-2.png)

At nominal ISO 6400 the full continuation recovered 43.3% / 23.3% on the left and 52.3% / 42.3% on the right. The weaker direction became harder to follow. Both models retained smooth overcast sky, dark pits in platform fence openings, and softer Almaty roof ornament than the exact target. The fixed plaque profile measured a 3.33 px median star transition and 0.08% maximum bright overshoot for the full continuation. The stage mixture measured 3.27 px and 0.40%. Their median range across the three channel midpoints was 0.61 px with the embedded radial prior. [Cab profiles](../../results/joint-spatial-optics-2500/cab-contrast.json) · [Full continuation stars](../../results/joint-spatial-optics-2500/plaque-profiles.json) · [Layerwise fit stars](../../results/stage-mixture-288/plaque-profiles.json)

The [endpoint comparison](optical-teacher-controls.md) records the full 427-photo, known/unseen camera and six-exposure scores as those evaluations complete.

With the independently fitted full-frame radial prior and aperture-derived diffraction widths, the full continuation measured 3.32 px transition width, 0.08 px RGB midpoint spread and 0.76% maximum bright overshoot. The layerwise fit measured 3.31 px, 0.10 px and 1.48%. The camera JPEG retains stronger contrast along the date and embossed rim. Both RAW crops use +2 EV. [Full continuation and camera JPEG](../../results/joint-spatial-optics-2500/calibrated-plaque-camera.png) · [Layerwise fit and camera JPEG](../../results/stage-mixture-288/calibrated-plaque-camera.png) · [Six transitions and verification rows](../../results/stage-mixture-288/calibrated-plaque-camera.json)

## Photographic supervision and lens simulation

One follow-up uses 1,024 training-corpus photographs selected for recurring structures and controls. Each draw crosses actual surface detail with an occluder, then generates two independent sets of photons and read noise. A local Fourier loss measures the signed response at two nonparallel frequencies selected from the clean target. It penalizes phase displacement as well as amplitude error. A separate repeat term measures noise. Rank-four changes in ordinary decoder convolutions merge into their original tensors on export. [Photographic objective](../../../scripts/photographic_phase_risk.py) · [Original source selection](../../results/unified-signed-interpolation/training-texture-index.json)

The optical follow-up compares a positive Airy intensity kernel with a Gaussian of the same full width at half maximum. Both use the deployment color wavelengths and integrate the twice-sampled image before CFA sampling. The kernel extends 24 native pixels from its center. In a numerical test, its contrast at 0.25 cycles per native pixel agreed with circular-pupil theory, including source-cell integration, to within 0.012. The experiment updates the existing PSF coefficients. [Simulator](../../../scripts/diffraction_training.py) · [Flux, registration and frequency tests](../../../tests/test_diffraction_training.py) · [Circular-pupil transfer function, Simon Fraser University, lecture 18](https://www.sfu.ca/~gchapman/e894/e894l18p.pdf#page=10)

## Measured-camera cross-check

Every model saw the same 72 known and 90 unseen observations in blind single-exposure inference on GB10. The layerwise fit reached 54.295 / 53.893 dB, compared with 54.319 / 53.941 dB for its starting point. The full 2.5k continuation reached 54.340 / 53.916 dB. Its fixed 427-photo score was 37.207 dB, compared with 37.247 for Quality. [Matched 427-photo and camera panels](../../results/joint-spatial-optics-2500/paired-primary.json) Quality reached 54.337 / 53.978 dB. The four known and five unseen scenes provide few independent samples. The paired scene intervals for the joint model's differences include zero on both panels. [Individual observations and scene intervals](../../results/unified-shared-decoder-cameras/comparison.json)

## Training the decoder on circular-pupil images

The primary replay independently reproduced its parent’s measurements on every one of the 11,956 photo observations and 162 measured-camera observations. The candidate scores 37.268 / 54.295 / 53.893 dB on the photo, known-camera and unseen-camera panels. [Independent A100 scores and checkpoint](../../results/circular-pupil-576/primary.json) · [Paired comparisons](../../results/circular-pupil-576/paired-primary.json)

The 576-update fit narrowed the real plaque stars from 3.31 to 3.12 native pixels. It retained the gold date's shading and separation between wreath needles. The shield lettering retains less microcontrast than the camera JPEG. With the fitted full-frame radial calibration, the median red/green/blue midpoint spread is 0.100 px. On the six registered transitions the largest bright overshoot is 1.48%, the largest dark undershoot is 1.32%, and the reverse-direction excursion is zero. Geometrically corrected Quality measures 4.13 px. V7 measures 2.44 px. The fixed embedded-lens replay measures 3.07 px, with more residual channel displacement. [Fitted radial profiles and detail regions](../../results/circular-pupil-576/calibrated-plaque-camera.json) · [Embedded lens replay](../../results/circular-pupil-576/plaque-profiles.json)

![Native Union Pacific plaque against geometrically corrected Quality and the camera JPEG](../../results/circular-pupil-576/calibrated-plaque-camera.png)

The camera JPEG has a darker surround and greater variation across each star face. In the RAW renderings the blue channel also reaches display white on portions of the stars. The measured sensor-linear transition widths use the unclipped linear outputs. [Three-star RGB row at native sampling](../../results/circular-pupil-576/calibrated-star-row.png) · [Pixel values](../../results/circular-pupil-576/calibrated-star-row.json)

Training adjusted 2,304 existing weights in eight decoder activations. Each sharp target used the same latent photograph, relative to a measured image simulated through the lens and integrated across the CFA pixel. The 2,304 training examples took 498.9 seconds on GB10. The checkpoint holds the EMA of those coefficients with the layerwise fit as its parent. The full trainer also accepts `--paired-optics --shared-psf --circular-pupil` to draw both optical families. [Frozen training source, optimizer and checkpoint](../../results/circular-pupil-576/checkpoint.json) · [Training data, groups and budget](../../results/circular-pupil-576/training.json)

On 86 withheld source shards the circular-aperture examples gained 0.209 dB sensor PSNR (95% paired interval +0.175 to +0.245) and 0.151 dB display PSNR. The Gaussian examples gained 0.063 and 0.089 dB. Zero-width predictions were pixel-identical to the parent across both optical families. The normalized penalty for excess shoulder variation and null-region response increased by 0.022 on circular examples and 0.049 on Gaussians. Greater recovered modulation comes with a measurable cost on some profiles. [Paired estimates](../../results/circular-pupil-576/optical-holdout.json) · [Per-shard responses](../../results/circular-pupil-576/optical-rows.json.gz)

The nominal cab ratios are 49.6% / 29.0% left and 58.8% / 49.8% right. The station-fit ratios are 46.7% / 37.5% and 56.4% / 48.9%. The thin left diagonal fades through the lower half of the crop. The platform sky stays smooth, with dark depressions in the larger station fence. Some broad shading remains in the western IFC sky at ISO 700. Conditioning at 2500 softens the helipad struts. The Q2 blue shadow, clipped Sony fuselage and GFX 50R stone seam show no visible change at these windows. [Cab and independent camera references](../../results/circular-pupil-576/cab.png) · [Platform](../../results/circular-pupil-576/platform.png) · [IFC at ISO 700](../../results/circular-pupil-576/ifc-iso700.png) · [Other cameras](../../results/circular-pupil-576/three-cameras.png)

![Almaty rooftop detail at native scale](../../results/circular-pupil-576/fixed-triplet-1.png)

![Handorf façade at native scale](../../results/circular-pupil-576/fixed-triplet-2.png)

Both rooftop and façade comparisons preserve the same +3 EV display and native 128 × 128 sensor window. Their photographic exact targets contain finer roof facets and masonry than either decoder. [Coordinates, exposure, camera conditioning and hashes](../../results/circular-pupil-576/fixed-triplets.json)

## Physical sensor radiance and repeat noise

On 512 independent photographs with six RAW readings per noise level the circular-pupil decoder gains +0.330 / +0.207 / +0.158 dB against Quality in total physical-radiance SNR. Its repeat-only differences are -0.248 / -0.251 / -0.260 dB. The gains in squared error include improved agreement of the mean reconstruction with the physical target. [Paired intervals, common bounded rendering and both reference-white receipts](repeat-targets.md#circular-pupil-decoder-on-six-independent-readings)
