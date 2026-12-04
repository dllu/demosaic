# Training the headroom-preserving Spectral CA decoder

This report records the trained radiance endpoint with its original color estimate. The [current mode and measured-site color comparison](README.md) cover the subsequent inference policy.

Spectral CA recovers **71% and 66%** of the independent ISO 100 wire contrast in the left crop and **93% and 90%** in the right crop. Quality recovers 6–19%. Both wire families are visible and follow the reference orientation and phase. The weakest left segments still fade out, and some right crossings have rounded, dark openings. Spectral CA is available as an opt-in mode. Quality remains the general photographic recommendation.

![Native left and right cab crops with Quality, original Direct CA, Spectral CA and the independent ISO 100 reference](../../results/spectral-ca-radiance-v1/cab-native.png)

## What 50% means on these photographs

Each cell contains 160×160 native sensor pixels. DSCF3842 was shot at ISO 6400, f/1.7 and 1/300 s. DSCF3835 was a separate 2.5 s ISO 100 exposure at f/5.6, taken 46 seconds earlier and independently demosaiced with AHD. The noisy RAW origins are (806, 6489) and (1026, 6449). Both ISO 100 crops begin one column earlier. RAW panels use +4 EV and the original camera JPEGs retain their own rendering. Exposure, aperture, subject motion and focus can all affect the apparent wire width. [All native crops, two priors and both camera JPEGs](../../results/spectral-ca-radiance-v1/cab.png) · [Camera files, display and coordinates](../../../configs/gfx-green-mesh-20231231.json)

We compare the signed modulation in the camera green plane along the two observed wire directions. Each exposure is normalized by its own local mean. A single translation per ROI is estimated from the noisy green samples and ISO 100 reference and shared by all reconstructions. A Hann window suppresses crop-boundary leakage. The signed projection penalizes out-of-phase structure that an unsigned contrast measurement could reward. The full-ROI minimum across eight measurements is **59.9%**. [Measurement implementation](../../../scripts/score_cab_contrast.py) · [Frozen input and reference](../../results/spectral-ca-detail-v1/cab-observations.json)

| Model and supplied noise | Left direction 1 | Left direction 2 | Right direction 1 | Right direction 2 |
| --- | ---: | ---: | ---: | ---: |
| Quality, nominal | 6.0% | 7.6% | 18.8% | 12.4% |
| Standalone Direct CA, nominal | 0.5% | 1.9% | 0.3% | 1.7% |
| Balanced parent, nominal | 71.0% | 65.9% | 92.6% | 90.0% |
| **Spectral CA, nominal** | **71.3%** | **66.1%** | **92.6%** | **90.1%** |
| Quality, transferred station fit | 15.0% | 16.6% | 24.3% | 19.9% |
| Standalone Direct CA, transferred | 2.5% | 4.6% | 3.5% | 6.4% |
| Balanced parent, transferred | 67.2% | 59.8% | 86.3% | 84.2% |
| **Spectral CA, transferred** | **67.2%** | **59.9%** | **86.4%** | **84.4%** |

Nominal correlations with the reference are 0.936, 0.909, 0.955 and 0.948. In unnormalized linear sensor units the amplitude ratios are 44.8%, 41.6%, 59.0% and 57.4%. Brightness normalization matters for these different exposures. Across sixteen overlapping 64×64 windows per crop, each direction clears 50% in **11/16 left and 16/16 right windows** under either prior. The weakest nominal left windows reach about 23% and 20%. [Signed amplitudes and correlations](../../results/spectral-ca-radiance-v1/cab-contrast.json) · [Local windows and harmonics](../../results/spectral-ca-radiance-v1/cab-local.json)

![Folded green intensity across the two wire families in both crops](../../results/spectral-ca-radiance-v1/wire-profiles.png)

All registered pixels contribute to these profiles, weighted with the same Hann window and grouped into 24 phase bins derived from the reference. The main period is well recovered. The second harmonic reaches roughly 150% of the reference on right direction 2 and only 15% on right direction 1. This helps explain the dark dots and the rounded wire shapes seen in the crop. [Phase-binned intensities](../../results/spectral-ca-radiance-v1/wire-profiles.json)

![Green contrast through a complete wire crossing, folded over both wire phases](../../results/spectral-ca-radiance-v1/wire-crossings.png)

Folding both directions together shows the shape of the average crossing. Every panel uses the same ISO 100 phase map, registration, 12×12 bins and color scale. These are measurements across repeated cells, averaged over the crop. Relative RMS error of the complete cell falls from 0.935 to 0.483 on the left and from 0.851 to 0.368 on the right compared with Quality. After subtracting the best additive model of the two wire directions, the remaining crossing-shape errors are 0.882 and 0.813, only slightly below Quality’s 0.928 and 0.828. The right cell has too much contrast in the dark corners. [Two-dimensional profiles, bin weights and errors](../../results/spectral-ca-radiance-v1/wire-crossings.json)

A separate test searched for wire periods from measured ISO 6400 green sites alone, then fitted and scored additional harmonics on different subsets of the other green lattice. It used neither the model output nor the ISO 100 image. On the right, higher harmonics reduced held-out squared error by 1,478 and 1,158 DN16² when swapping the two lattices. On the left the changes were +170 and −5 DN16². The single RAW contains more right-hand crossing detail than the release reconstructs. Evidence for the left-hand shape varies with the sampled lattice. [Actual CFA coordinates and fold results](../../results/spectral-ca-radiance-v1/raw-waveform.json) · [Probe implementation](../../../scripts/probe_cab_waveform.py)

## Measurement model and training

The network rectifies red and blue on their separate Bayer lattices with lens displacements evaluated at each absolute sensor position. The cross-power between the two independently sampled green phases identifies locally repeating signals at arbitrary orientations. Neighboring frequency bands help reject isolated edges, and the complementary green phase and color samples check local amplitude. The optical estimator and denoiser operate on measured CFA values. Signal supported by these measurements is restored in linear camera RGB. Inference has no cab coordinates, reference image or prescribed wire frequency. [Model](../../../src/demosaic/spectral_ca.py)

We simulate separate radial red and blue displacement, channel blur, sensor-area integration, shot and read noise, clipping and quantization. The sharper target subtracts **0.45 sensor pixel** from the standard deviation of the common Gaussian, down to zero, while keeping pixel-area integration and natural surface shading. The latest continuation retains the scene radiance above the ADC ceiling. Its sensor-space loss uses the measurement as a lower bound at saturation, and the rendered loss compares colors across the full target. This treatment restored much of the highlight detail lost in the previous training run. Rendered QI sources and the approximate lens PSF still limit physical fidelity. [Observation and target construction](../../../src/demosaic/ca_optics.py) · [Training recipe](../../../scripts/train_balanced_ca.py)

The first pass saw 90,778 QI training photos, 18,156 procedural images and 3,888 further simulated dark scenes. A second stage fitted spectral modulation, and a third trained the final decoder blocks on simulated optics and measured RawNIND CFA pairs. The final stage used 2,400 AdamW updates and 19,800 examples: 9,000 ideal-lens QI/procedural draws, 6,000 optical draws, 3,600 measured-RAW draws from 896 prepared crops, and 1,200 dark textures or blanks. It took **651.09 s** on the GB10, or **35 min 11 s** inclusive of the first three stages. None of the fixed photographic captures, camera JPEGs or capture siblings entered training. The standing scenes have been inspected during development. The additional held-out photo and procedural panels test generalization. [Stage-by-stage budgets, outcomes and sources](balanced.md) · [Training split](../../../configs/ca-corpus.json)

The trained component is the EMA with SHA256 `e6eedfff776f3c0a534a4ddc49708a3ee292d8e0c237cc36eeaf653efed8e97c`, initialized from balanced component `c56517939b56dccdc630565c05abeb2b1c9ae3f2ce067337064184bf250b7ad0` and composed with Quality backbone `9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09`. [Endpoint and budget](../../results/spectral-ca-radiance-v1/training.json) · [Optics source binding](../../results/spectral-ca-radiance-v1/training-provenance.json) · [Exact training sources](../../results/spectral-ca-radiance-v1/training-source.tar.xz) · [Evaluated model source](../../results/spectral-ca-radiance-v1/inference-source.py.xz)

## Sharpness against known targets

| Linear camera PSNR (dB) | Quality + geometric CA | Standalone Direct CA | Balanced parent | Spectral CA |
| --- | ---: | ---: | ---: | ---: |
| 32 historical photos | 32.07 | 34.21 | **34.25** | 33.08 |
| 128 fresh photos | 35.53 | **39.57** | 37.78 | 36.31 |
| 48 procedural scenes | **57.66** | 56.06 | 56.14 | 55.50 |
| Same 128 photos, sharper target | 34.30 | — | **36.42** | 35.03 |
| Same 48 procedural scenes, sharper target | **57.33** | — | 55.80 | 55.15 |

These historical targets are bounded to the sensor range. On the fresh photos the release gains **0.78 dB** over Quality with post-demosaic geometric correction, winning on 107/128 sources (paired source bootstrap 95% interval +0.59 to +0.98 dB). On the sharper targets the mean gradient error falls from 1,129 to 1,066 DN16. On procedural sharp targets it falls from 885 to 857 DN16 despite the lower PSNR. Compared with the balanced parent, the release loses 1.47 dB on the historical fresh-photo target. [Same-input optical comparisons](../../results/spectral-ca-radiance-v1/optical.json) · [Paired effects](../../results/spectral-ca-radiance-v1/paired-optics.json)

Restoring **unclipped radiance** as the sharp target reverses the release/parent ranking on those same camera observations. The re-evaluation checks identical input pixels, equality of the in-range target and reproduction of the original geometric Quality control for every source. The sharper direct-model comparison also becomes available here.

| Sharp target, 128 photos | Quality + geometric CA | Standalone Direct CA | Balanced parent | Spectral CA |
| --- | ---: | ---: | ---: | ---: |
| Clipped linear PSNR (dB) | 34.30 | **38.14** | 36.42 | 35.03 |
| Unclipped linear PSNR (dB) | 34.67 | 34.69 | 34.33 | **35.15** |
| Rendered sRGB PSNR (dB) | 29.86 | **31.18** | 30.46 | 30.97 |
| Linear PSNR where all true channels are below 0.98 | 36.38 | **37.82** | 36.94 | 36.94 |

The continuation gains 0.81 dB on unclipped targets and 0.51 dB in rendered color over its parent. Below saturation the two models differ by less than 0.001 dB. On the 48 procedural scenes, Spectral CA gains 0.44 dB of unclipped linear PSNR over the parent, while geometric Quality still leads 57.78 to 55.11 dB. [Source-bound observations, target definitions and per-method results](../../results/spectral-ca-radiance-v1/physical-optics.json) · [Replay](../../../scripts/evaluate_ca_radiance.py)

![Flower at native resolution, with noisy input, Quality plus geometric CA, Spectral CA and the exact target](../../results/spectral-ca-radiance-v1/target-1.png)

![Window at native resolution with the same four panels](../../results/spectral-ca-radiance-v1/target-2.png)

Each panel is a 96×96 native RGGB crop at sensor origin (16, 16), rendered at 0 EV with the same white balance and matrix. The flower source ROI is (197, 93, 308, 308), with shot/read 5.3734e−5 / 6.0262e−9. The window source ROI is (222, 90, 308, 308), with 8.4652e−6 / 5.2034e−10. The smallest seeds still merge, and some high-contrast frame edges retain color. The flower is by Laitche (public domain). The window is cropped, optically simulated and reconstructed from a photograph by Stephan van Helden (CC BY-SA 4.0). [Flower](https://commons.wikimedia.org/wiki/File:Venidium_fastuosum_-_White.jpg) · [Window](https://commons.wikimedia.org/wiki/File:D-6-74-163-119_Ehemaliges_Pfarrhaus.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0/)

On 96 other held-out QI photographs, mean rendered PSNR at 1×, 2.5× and 6× exposure is **41.77 / 41.91 / 41.08 dB**. The balanced parent gives 41.41 / 35.61 / 29.58 dB and Quality gives 42.04 / 42.17 / 41.28 dB. On colored highlights at 6×, mean absolute error falls from 10.54 to 7.49 display codes, versus 6.91 for Quality. The 96 sources are disjoint from the optical photo panel. [Photos, input hashes and exposure results](../../results/spectral-ca-radiance-v1/headroom.json)

On LineSet37, Spectral CA reaches **27.93 dB**, ahead of Quality (27.65), the balanced parent (27.23) and Direct CA (20.68). False chroma MAE is 0.01660, 0.01653, 0.01933 and 0.03391 respectively. We used noiseless 16-bit Bayer samples, all four patterns, zero lens displacement and the same 8-pixel border. [Per-pattern results](../../results/spectral-ca-radiance-v1/lineset.json)

On 96 independently seeded dark wire fields with known interruptions, Spectral CA recovers **57.1%** of the true wire modulation, versus 19.4% for Quality, 3.4% for Direct CA and 57.0% for the parent. Whole-field error is **38.20 vs 43.21 DN16** for Quality. In the known gaps the false periodic response is **7.13% vs 1.55%**, and on paired noisy blanks the error is **5.96 vs 3.34 DN16**. The parent gives 7.15% and 6.23 DN16. Some wires continue across an actual interruption. This diagnostic excludes full-frame smooth-region fitting for every method. [All 96 wire/blank pairs](../../results/spectral-ca-radiance-v1/wires.json)

A separate test paired **96 new interrupted fields with new noisy exposures of the same intact geometry**. With known wire shape and optical blur, the raw CFA measurements in the central 12×12, 24×24 and 36×36 pixels separate the two cases by a median 1.97, 3.92 and 5.85 standard deviations after fitting a separate background level per Bayer phase. Spectral CA ranks the intact observation higher in 94/96 matched pairs at 12×12 and 95/96 at 36×36. At 36×36, mean signed modulation is 79.2% for intact wires and 6.6% inside the interruptions. At the very center (12×12) it is 78.4% and 0.4%. Quality gives 20.1% and 0.1% at 36×36. The model uses surrounding samples, and the growth in residual modulation toward the gap boundary locates a weakness that full-crop contrast misses. [Interrupted and intact pairs, raw detectability and per-seed scores](../../results/spectral-ca-radiance-v1/interruptions.json)

## Native review of the radiance endpoint

- **Ochanomizu platform.** The +2 EV overcast sky differs from Quality by **0.045 of one 8-bit display code RMS**. Linear sky high-pass RMS is 0.39 DN16, versus 0.33 for Quality and 17.30 for standalone Direct CA. Some coarse fence openings have alternating dark centers. Quality better matches the ISO 100 wire shape there. Fine foliage still merges. Building brackets retain their outlines without the first spectral model’s rectangular oscillations. [Platform fence, sky, building, foliage and separate ISO 100 reference](../../results/spectral-ca-radiance-v1/platform.png)
- **Guangzhou IFC.** At +4 EV the helipad rim reads best at conditioning ISO 700. The open sky looks smooth at 700, 1600 and 2500. With shifted tile origins the RMS changes are 3.96, 4.62 and 4.62 DN16, compared with 4.35, 5.52 and 5.70 for Quality. The camera JPEG has stronger local contrast. [ISO 700](../../results/spectral-ca-radiance-v1/ifc-iso700.png) · [ISO 1600](../../results/spectral-ca-radiance-v1/ifc-iso1600.png) · [ISO 2500](../../results/spectral-ca-radiance-v1/ifc-iso2500.png)
- **Bark, fur, Almaty and Handorf.** Spectral CA scores 29.99, 33.89, 27.94 and 27.49 dB in native sRGB versus 30.06, 33.94, 27.96 and 27.58 for Quality. The major bark cracks and timber lines remain distinct, while the finest hairs and roof features soften. [Exact targets, parent, Fast and Quality](../../results/spectral-ca-radiance-v1/exact-targets.png)
- **Union Pacific plaque.** On row 3601 the stars retain embossed shading. Mean RGB transition width is **3.81 pixels** versus 3.91 for the balanced parent, 4.19 for Quality with post-demosaic CA correction and 3.22 for Direct CA. Residual R/G and B/G displacement across the plaque is 0.041 and 0.073 pixel. Peak bright/dark shoulder excursions are 2.39% and 0.74%. The JPEG still resolves stronger texture in the wreath and lettering. [Native sign and same-exposure camera JPEG](../../results/spectral-ca-radiance-v1/plaque.png) · [RGB row profiles](../../results/spectral-ca-radiance-v1/stars.png) · [Five-row checks and sky](../../results/spectral-ca-radiance-v1/native-checks.json)

The fixed replay covers 37 cases, with frozen inputs, coordinates, noise priors and display transforms. The Q2/Sony/GFX50R gallery retains its previous checkpoint coverage. [All native outputs and measured differences](../../results/spectral-ca-radiance-v1/fixed.json) · [Inference policies and checksums](../../results/spectral-ca-radiance-v1/fixed-run.json) · [Platform history](../../gfx-qualitative.md) · [Cab history](../../gfx-green-mesh.md)

## Whole-file inference and reproducibility

On the 101.996 MP DSCF3842 RAF, median wall time was **29.09 seconds for Spectral CA and 31.16 seconds for Quality** on one NVIDIA GB10. The balanced parent took 29.29 seconds. Each mode ran in three separate processes with cached weights and local RAW storage. Run order was counterbalanced across three blocks. Timings include decode, calibration for the CA models, network loading, inference and 16-bit TIFF writing. Ranges were 29.01–29.21 s for Spectral CA, 30.95–35.00 s for Quality and 29.06–41.67 s for the parent. The release processed 113.25 MP in 768-pixel tiles at 32-pixel overlap and batch size two, versus 136.31 MP for Quality. Peak CUDA allocation was 2.31 and 2.29 GB. [All nine exports and per-stage timings](../../results/spectral-ca-radiance-v1/timings.json) · [Benchmark and wheel-verification sources](../../results/spectral-ca-radiance-v1/release-verification-source.tar.xz)

Two additional 102 MP RAWs gave median whole-file times of **30.27 s vs 30.44 s** on the Union Pacific plaque and **29.57 s vs 31.25 s** on Guangzhou IFC (Spectral CA vs Quality, three independent processes per mode and capture). A small export pays proportionally more for fitting the lens across the sensor and evaluating the intersecting full-grid tiles. The 475×244 plaque ROI took **5.89 s vs 4.54 s**, a 1.35 s increase. [Full captures and crop timing receipts](../../results/spectral-ca-radiance-v1/timing-captures.json)

An independent replay through the public mode reproduced all 77 native images and linear arrays across the 37 fixed cases. A separately built wheel reproduced every 16-bit TIFF value on the plaque and left cab ROI. The parent’s three-overlap control showed material tile sensitivity on the right-hand cab despite clearing 50% under all settings. [Fixed-mode replay](../../results/spectral-ca-radiance-v1/shipping-replay.json) · [Installed wheel and both TIFFs](../../results/spectral-ca-radiance-v1/distribution-replay.json) · [Parent overlap check](../../results/spectral-ca-balanced-v1/overlap-controls.json)

The [all-condition photo and camera comparison](README.md#standard-photos-and-measured-camera-panels) includes this exact trained checkpoint alongside its matched parent, the revised policy, Quality and Fast.

## Reproduction

For a calibrated RAW export, install the CA extra and use the public command below. The JSON sidecar records the lens correction, component and backbone identities. The research commands replay the fixed images and the last training stage in a checkout containing the pinned training banks, measured RAW pairs and Quality weights.

```sh
uv sync --locked --extra ca

.venv/bin/python scripts/fixed_qualitative.py render --mode spectral-ca --checkpoint src/demosaic/weights/spectral-ca-radiance.safetensors --label my-spectral-review
.venv/bin/python scripts/score_cab_contrast.py --run my-spectral-review --spatial-checks --output .cache/my-spectral-cab.json
.venv/bin/python scripts/train_balanced_ca.py --radiance --steps 2400 --parent src/demosaic/weights/spectral-ca-balanced.safetensors --output .cache/my-radiance-training
```

[Full inference options](../../usage.md) · [Fixed suite protocol](../../fixed-qualitative.md) · [Earlier spectral checkpoints](balanced.md) · [Standard PSNR history](../../performance-history.md)
