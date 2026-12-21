# Recovering Ochanomizu’s fine cab mesh from the ISO 6400 RAW

[Compare Spectral CA with Unified V7 and Stage 2](../unified-stage2/README.md#ochanomizu) under both cab noise profiles. This report documents the measured Spectral CA release.

At nominal ISO 6400, **Spectral CA recovers 71% and 66% of the independent ISO 100 wire contrast in the left crop and 93% and 90% in the right crop**. Quality recovers 6–19% on the same four measurements. The released model preserves the smooth overcast sky. Some wire openings remain too round, particularly on the right. Quality remains the general photographic recommendation.

![Native 160×160 left and right crops from Quality, standalone Direct CA, Spectral CA and the independent ISO 100 reference](../../results/spectral-ca-measured-v1/cab-native.png)

Controlled occlusions subsequently showed that this released model can continue a pattern beyond its physical boundary. The follow-up measures the false signal against matched detector observations. [Boundary tests and later research endpoints](../spectral-support/README.md)

## How much of each wire is present?

Each row below gives signed green-channel modulation at the two observed wire frequencies. Normalizing each exposure by its local mean gives photographic contrast. A common translation estimated once from the noisy RAW and ISO 100 reference is used for every reconstruction. The signed projection rewards both the correct phase and amplitude. DSCF3842 was exposed for 1/300 s at ISO 6400 and f/1.7. DSCF3835 was a separate 2.5 s exposure at ISO 100 and f/5.6, taken 46 s earlier. It was independently demosaiced with AHD. The RAW panels use +4 EV and both camera JPEGs retain their original rendering. [Exact crops, both noise profiles and both JPEGs](../../results/spectral-ca-measured-v1/cab.png) · [Source coordinates and camera settings](../../../configs/gfx-green-mesh-20231231.json)

| Model and supplied noise | Left direction 1 | Left direction 2 | Right direction 1 | Right direction 2 |
| --- | ---: | ---: | ---: | ---: |
| Quality, nominal | 6.0% | 7.6% | 18.8% | 12.4% |
| Standalone Direct CA, nominal | 0.5% | 1.9% | 0.3% | 1.7% |
| Trained parent, nominal | 71.3% | 66.1% | 92.6% | 90.1% |
| **Spectral CA, nominal** | **71.4%** | **66.2%** | **92.6%** | **90.1%** |
| Quality, transferred station fit | 15.0% | 16.6% | 24.3% | 19.9% |
| Standalone Direct CA, transferred | 2.5% | 4.6% | 3.5% | 6.4% |
| Trained parent, transferred | 67.2% | 59.9% | 86.4% | 84.4% |
| **Spectral CA, transferred** | **67.3%** | **60.0%** | **86.4%** | **84.4%** |

Both directions exceed 50% under both profiles when measured over either 160×160 ROI. In overlapping 64×64 windows, each direction reaches 50% in **11/16 left and 16/16 right windows** under either prior. Nominal amplitudes in absolute linear sensor units are **44.8%, 41.6%, 59.0% and 57.4%**. The two photographs have different brightness. The noisy RAW origins are (806, 6489) and (1026, 6449). Both ISO 100 crops start one column earlier. [Signed contrast, absolute modulation, local windows and hashes](../../results/spectral-ca-measured-v1/cab-contrast.json) · [Metric](../../../scripts/score_cab_contrast.py)

![Registered two-dimensional crossing shape pooled over all repeated cells, showing noisy RAW, Quality, Spectral CA and ISO 100](../../results/spectral-ca-measured-v1/wire-crossings.png)

The figure groups the green measurements by both wire phases using the same 12×12 bins, alignment and exposure normalization. The right-hand image recovers a crossing with recognizable arms, but its dark corners are too pronounced. Relative RMS error of the complete crossing cell is 0.483 left and 0.368 right, versus 0.935 and 0.851 for Quality. Removing the two additive wire profiles leaves a smaller improvement in the crossing itself (0.882 and 0.813 vs 0.928 and 0.828). On the right, strength at twice the fundamental is roughly 15% of the reference for one direction and 150% for the other. [Crossing estimates](../../results/spectral-ca-measured-v1/wire-crossings.json) · [One-dimensional profiles](../../results/spectral-ca-measured-v1/wire-profiles.png)

We also tested whether the high-ISO measurements alone predict finer shape. One green lattice supplied two dominant periods. Different subsets of the opposite lattice fitted and scored the additional harmonics. All 12,800 measured green sites in each frozen crop were checked against the original RAF. On the right, higher harmonics reduced held-out squared error by 1,478 and 1,158 DN16² when swapping lattices. On the left the changes were +170 and −5 DN16². These observations support further right-hand detail. The left is less certain. [RAW-only test](../../results/spectral-ca-radiance-v1/raw-waveform.json) · [Implementation](../../../scripts/probe_cab_waveform.py)

Fitting a higher-order waveform directly to the two RAW lattices also gives a useful control. On the right it lowers the pooled crossing-interaction error to 0.690, but the complete cell error rises to 0.575 (Spectral CA 0.813 and 0.368 respectively). Across 32 independent synthetic scenes, adding the harmonics worsens median held-out prediction error by 19 DN16² on continuous wires, 35 in fields with a gap, and 19 on blanks. This tradeoff kept the direct waveform fit out of the released model. [Synthetic control and registered cell shapes](../../results/spectral-ca-measured-v1/raw-cell-control.json)

## Training and the color estimate

The optical estimator rectifies red and blue on their respective CFA lattices with distinct displacements at every absolute sensor position. It uses cross-power of the two green phases to separate locally repeating structure from noise. A learned optical inverse and the Quality restoration backbone reconstruct the residual mosaic, then restore modulation supported by the original measurements. Inference uses no stored shape, wire angle, reference image or crop coordinates. [Joint reconstruction](../../../src/demosaic/spectral_ca.py)

Training included all **90,778** QI training photos, **18,156** procedural sources, additional synthetic wire/blank observations and measured RawNIND CFA pairs. The simulator applies lens blur and displacement before finite-area Bayer sampling, noise, ADC clipping and quantization. The sharp target uses **max(0, σ − 0.45 sensor pixel)** for the shared Gaussian and integrates over each pixel. The last training stage retained highlight radiance above the ADC ceiling and trained against rendered color with a lower-bound sensor loss at saturation. It took 651.09 s, 2,400 updates and 19,800 examples. The four stages together took 35 min 11 s on the GB10. The fixed real photographs, JPEGs and siblings were excluded from training. [First three stages, budgets and checkpoints](balanced.md) · [Fourth stage, physical controls and unclipped targets](radiance.md) · [Frozen training sources](../../results/spectral-ca-radiance-v1/training-source.tar.xz)

The final policy corrects a variance error in the estimate of broad color bias. Repeating the same boundary pixel gave it several votes and underestimated the noise. We now sum distinct, unsaturated photosites and propagate the variance of their average. The estimate also excludes near-saturation samples whose observed color would be biased downward by clipping. On 576 fresh training-bank draws, this improved rendered PSNR by 0.77 dB on ideal-lens crops and 0.66 dB with simulated optics. Interpolating the decoder weights toward the original Quality model improved the ideal case but weakened optical reconstruction. The final choice preserves **all 13 trained tensors exactly**. These development draws are separate from the reported held-out panels. [Development color ablation](../../results/spectral-ca-measured-v1/coverage-ablation.json) · [Decoder control](../../results/spectral-ca-measured-v1/decoder-ablation.json)

The bundled component SHA256 is `bb8498ee6278e68a84a0e87d9c9ac5f1b65b07aa10dcf94c4b87f10b9d582a8b`. It records the inference policy in the file metadata. Its EMA tensors are identical to trained component `e6eedfff776f3c0a534a4ddc49708a3ee292d8e0c237cc36eeaf653efed8e97c` and use Quality backbone `9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09`. [Policy binding](../../results/spectral-ca-measured-v1/policy.json) · [Parent training receipt](../../results/spectral-ca-radiance-v1/training.json) · [Training optics provenance](../../results/spectral-ca-radiance-v1/training-provenance.json)

## Sharpness against exact targets

![Native flower, showing noisy CFA, Quality with geometric CA correction, Spectral CA and exact target](../../results/spectral-ca-measured-v1/target-1.png)

![Native window, showing noisy CFA, Quality with geometric CA correction, Spectral CA and exact target](../../results/spectral-ca-measured-v1/target-2.png)

Each image contains 96×96 native RGGB pixels at sensor origin (16, 16), using the same white balance, camera matrix and 0 EV display. The flower source ROI is (197, 93, 308, 308), with shot/read 5.3734e−5 / 6.0262e−9. The window source ROI is (222, 90, 308, 308), with 8.4652e−6 / 5.2034e−10. The smallest seeds still merge, and the finest roof and window structures remain softer than their targets. The flower is by Laitche (public domain). The window is cropped, optically simulated and reconstructed from Stephan van Helden’s CC BY-SA 4.0 photograph. [Flower](https://commons.wikimedia.org/wiki/File:Venidium_fastuosum_-_White.jpg) · [Window](https://commons.wikimedia.org/wiki/File:D-6-74-163-119_Ehemaliges_Pfarrhaus.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0/)

| Bounded linear camera PSNR (dB) | Quality + geometric CA | Standalone Direct CA | Trained parent | Spectral CA |
| --- | ---: | ---: | ---: | ---: |
| 32 historical photos | 32.07 | 34.21 | 33.08 | 33.08 |
| 128 fresh photos | 35.53 | 39.57 | 36.31 | 36.33 |
| 48 procedural scenes | 57.66 | 56.06 | 55.50 | 56.82 |
| Same 128 photos, sharper target | 34.30 | 38.14 | 35.03 | 35.05 |
| Same 48 procedural scenes, sharper target | 57.33 | 55.71 | 55.15 | 56.46 |

On the 128 sharp photo targets the mean gradient error is **1,066 DN16 vs 1,129 for geometrically corrected Quality**. On the sharp procedural scenes it is 857 vs 885 DN16. The corrected color fit gains 1.31 dB over the parent on the procedural targets, with little change to the spatial derivatives. [Source rows and sharper-target controls](../../results/spectral-ca-measured-v1/optical.json) · [Paired bootstrap](../../results/spectral-ca-measured-v1/paired-optics.json)

Against geometrically corrected Quality, Spectral CA wins on 115 of 128 sharper photo targets, with a mean gain of 0.75 dB (95% paired source bootstrap 0.58 to 0.94). Keeping the same mosaic and allowing the sharp target to exceed the ADC ceiling gives **35.17 vs 34.67 dB** in linear camera RGB (107/128 wins, mean difference 0.50 dB, 95% interval 0.32 to 0.69). The trained parent scores 35.15 dB and standalone Direct CA scores 34.69. After rendering, the release gives 31.08 dB versus 29.86 for Quality with geometric correction and 31.18 for standalone Direct CA. On the 48 unclipped procedural targets Quality still leads, 57.78 vs 56.42 dB. [Identical observations and headroom-preserving targets](../../results/spectral-ca-measured-v1/physical-optics.json) · [Paired optical comparisons](../../results/spectral-ca-measured-v1/physical-effects.json)

The frequency comparison measures signed contrast that agrees in phase with the known sharp target. A value of one recovers the target amplitude. The second number in each table cell is relative error RMS, where zero is ideal. Extra noise or misplaced detail increases this error. Each photograph contributes one observation at each eligible band (at least one 16-bit code RMS in the exact target). All methods use the identical native green channel and window. Applying the Quality backbone directly to pre-rectified Bayer phases provides a second geometric control. It scores 35.08 dB linear and 30.93 dB rendered on the 128 unclipped photo targets. [Matched control and all source scores](../../results/spectral-ca-measured-v1/physical-frequency-control.json)

![Frequency-dependent transfer and error against sharp photographic targets](../../results/spectral-ca-measured-v1/frequency-transfer.png)

| Cycles per sensor pixel | Photos | Quality + geometric CA | Quality on rectified CFA | Standalone Direct CA | Spectral CA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.05–0.125 | 128 | 0.913/0.137 | 0.932/0.128 | 0.969/0.121 | 0.954/0.120 |
| 0.125–0.25 | 128 | 0.656/0.418 | 0.684/0.389 | 0.850/0.289 | 0.721/0.366 |
| 0.25–0.375 | 128 | 0.318/0.751 | 0.308/0.749 | 0.547/0.583 | 0.356/0.724 |
| 0.375–0.5 | 128 | 0.106/0.944 | 0.098/0.940 | 0.198/0.859 | 0.112/0.931 |

For detail repeating every four to eight pixels, median recovered amplitude rises from 65.6% with post-demosaic correction and 68.4% with pre-rectified Quality to 72.1% with Spectral CA. The standalone direct model reaches 85.0% here. The advantage over geometrically corrected Quality narrows near Nyquist. Pre-rectifying the CFA accounts for much of the unclipped linear PSNR gain. The additional difference between Spectral CA and pre-rectified Quality is +0.09 dB (95% paired interval -0.02 to +0.20, 99/128 photos). [Paired pre-rectification control](../../results/spectral-ca-measured-v1/rectified-control-effects.json)

[Source medians, paired differences, 95% intervals and procedural controls](../../results/spectral-ca-measured-v1/frequency-transfer.json) · [Metric and noise floor](../../../scripts/score_ca_transfer.py)

On 96 other held-out QI photos at 1×, 2.5× and 6× exposure, rendered PSNR is **42.06 / 42.15 / 41.22 dB**. The parent gives 41.77 / 41.91 / 41.08 and Quality gives 42.04 / 42.17 / 41.28. At 6×, colored-highlight MAE is 7.44 display codes versus 7.49 for the parent and 6.91 for Quality. On noiseless LineSet37 the release reaches **27.98 dB** versus Quality’s 27.65, and slightly lowers false chroma MAE from 0.01653 to 0.01648. The parent gives 27.93 dB / 0.01660. [Exposure and color controls](../../results/spectral-ca-measured-v1/headroom.json) · [Per-pattern LineSet37 measurements](../../results/spectral-ca-measured-v1/lineset.json)

On 96 independent dark wire fields, the model recovers **57.1% of the true wire modulation**, versus 19.4% for Quality and 3.4% for standalone Direct CA. Whole-field error is **37.80 vs 43.21 DN16** for Quality. In known gaps it leaves **7.13% false modulation**, versus 1.55% for Quality. Blank-field error is **5.47 DN16** (parent 5.96, Quality 3.34). The stronger wire response still comes at the cost of some inferred continuation and residual noise. This control omits full-frame smooth-region fitting for all methods. [Wire, interruption and blank measurements](../../results/spectral-ca-measured-v1/wires.json)

A second test paired interrupted and continuous fields of the same geometry with independent noise. Over the central 12×12 pixels, Spectral CA recovered 78.4% of the intact modulation and 0.4% inside the interruption. Over 36×36 that grew to 79.2% and 6.6%, compared with 20.1% and 0.1% for Quality. Spectral CA ranked the intact field higher in 95/96 matched pairs at 36×36. Its residual modulation is larger toward the boundary of a gap. [Known geometry, measurement detectability and paired outputs](../../results/spectral-ca-measured-v1/interruptions.json)

## Native review of the released endpoint

- **Ochanomizu platform.** In the overcast sky at +2 EV the release differs from Quality by **0.040 of one 8-bit display code RMS**. Linear high-pass RMS is 0.390 DN16 versus 0.331 for Quality and 17.30 for standalone Direct CA. The sky looks smooth. The building brackets retain their structure, some foliage still merges, and the coarser fence shows alternating dark openings that Quality renders more faithfully. [Fence, sky, building and foliage](../../results/spectral-ca-measured-v1/platform.png) · [Sky measurements](../../results/spectral-ca-measured-v1/native-checks.json)
- **Guangzhou IFC.** At +4 EV the helipad’s outer rim reads most clearly at conditioning ISO 700. The open sky looks smooth at ISO 700, 1600 and 2500. Shifting the tile grid changes the output by 3.92, 4.61 and 4.64 DN16 RMS, compared with 4.35, 5.52 and 5.70 for Quality. [ISO 700](../../results/spectral-ca-measured-v1/ifc-iso700.png) · [ISO 1600](../../results/spectral-ca-measured-v1/ifc-iso1600.png) · [ISO 2500](../../results/spectral-ca-measured-v1/ifc-iso2500.png)
- **Exact photographic targets.** Native sRGB PSNR is 29.99 dB on bark, 33.89 on fur, 27.94 on Almaty and 27.49 on Handorf, versus 30.06, 33.94, 27.96 and 27.58 for Quality. The finest fur and roof features merge. The color-policy change moves all four scores by less than 0.001 dB. [Exact target crops, Fast, Quality and the matched parent](../../results/spectral-ca-measured-v1/exact-targets.png)
- **Union Pacific plaque.** The remaining whole-plaque R/G and B/G displacements are 0.040 and 0.072 pixel. The stars retain shading and span a mean 3.81 pixels per RGB transition on row 3601. Geometrically corrected Quality gives 4.19 and standalone Direct CA 3.22. Peak bright/dark shoulder excursions are 2.39% and 0.74%. The camera JPEG retains stronger texture in the wreath and stronger contrast in the lettering. [Plaque, border, wreath and matched camera JPEG](../../results/spectral-ca-measured-v1/plaque.png) · [Row profiles](../../results/spectral-ca-measured-v1/stars.png)

The review covers 37 fixed cases. The Q2/Sony/GFX50R cross-camera gallery retains its previous checkpoint coverage. [Frozen inputs and complete native measurements](../../results/spectral-ca-measured-v1/fixed.json) · [Native run receipt](../../results/spectral-ca-measured-v1/fixed-run.json) · [Platform review history](../../gfx-qualitative.md) · [Cab review history](../../gfx-green-mesh.md)

## Standard photos and measured-camera panels

The standard evaluation supplies zero lateral displacement and uses IEEE FP32. The 427-photo mean gives each source equal weight across seven conditions and four Bayer patterns (11,956 measurements). The 72 known-camera and 90 unseen-camera measurements use the measured CFA sites of separate registered clean references. The full-file speed and calibrated optical measurements use their own documented policies.

| Model | 427-photo sRGB PSNR | Known CFA PSNR | Unseen CFA PSNR | Photo wins vs Quality / 427 | Mean photo difference vs Quality, 95% interval (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quality | 37.247 | 54.337 | 53.978 | — | — |
| Fast | 36.633 | 54.126 | 53.920 | — | — |
| Standalone Direct CA | 33.292 | 52.774 | 51.813 | — | — |
| [First corpus pass](../../results/spectral-ca-v1/primary.json) | 34.548 | 53.246 | 52.654 | 0 | -2.808 to -2.591 |
| [Calibrated modulation](../../results/spectral-ca-detail-v1/primary.json) | 36.275 | 53.607 | 52.862 | 0 | -1.028 to -0.917 |
| [Balanced decoder](../../results/spectral-ca-balanced-v1/primary.json) | 36.583 | 54.168 | 53.795 | 0 | -0.749 to -0.593 |
| [Radiance decoder](../../results/spectral-ca-radiance-v1/primary.json) | 37.024 | 54.198 | 53.753 | 5 | -0.252 to -0.199 |
| [Released Spectral CA (same EMA, measured color)](../../results/spectral-ca-measured-v1/primary.json) | 37.094 | 54.194 | 53.767 | 9 | -0.169 to -0.139 |

The release scores **37.094 dB** on the 427-photo panel. Changing the color estimate on the same trained tensors changes it by **+0.070 dB**, with 417/427 source wins. The general photo mean, measured camera-panel scores and simulated optics scores use different observations. [Paired source comparisons with Quality](../../results/spectral-ca-measured-v1/against-quality.json) · [Paired comparisons through the training lineage](../../results/spectral-ca-measured-v1/against-parents.json) · [All architectural families and full history](../../performance-history.md)

| Release minus Quality, dB | ADC only | ISO 100 | ISO 1600 | ISO 12800 | Shadows | Highlights | Legacy noise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 427-photo mean within condition | -0.03 | -0.28 | -0.15 | -0.10 | -0.07 | -0.35 | -0.10 |

The largest differences from Quality on this panel are the highlights (−0.35 dB) and ISO 100 (−0.28 dB). ADC-only is the closest (−0.03 dB). The two final variants share the trained tensors. We checked that their shared forward pass reproduced each independently loaded model’s float32 pixels exactly in all 25 panel conditions, and validated the stored observation hashes before aggregating the rows. [Independent forward checks and shared batches](../../results/spectral-ca-measured-v1/shared-primary-replay.json) · [Canonical rows](../../results/spectral-ca-measured-v1/primary-rows.jsonl.gz)

## Whole-file inference and reproducibility

The full-frame GPU path uses 768-pixel tiles, a 32-pixel overlap and two tiles per batch. The balanced parent’s earlier tile experiment met the whole-ROI contrast target at 32, 40 and 48 pixels of overlap, but right-hand contrast changed appreciably with grid placement. The final path fits independent patches of the radial calibration in parallel and collects them in the original order. All 37 fixed calibration records match those from the previous policy exactly. [Tile sensitivity controls](../../results/spectral-ca-balanced-v1/overlap-controls.json) · [Calibration parity](../../results/spectral-ca-measured-v1/calibration-parity.json)

We timed three fresh CLI processes per mode and capture, alternating launch order on the same NVIDIA GB10 with warm input storage. Wall time includes model loading, RAF decoding, calibration, reconstruction and writing the linear 16-bit TIFF and JSON. The three full-frame exports are faster with Spectral CA on this machine. A small ROI pays a fixed cost for the full-sensor lens fit. [All 24 timings, capture identifiers and inference receipts](../../results/spectral-ca-measured-v1/timings.json) · [Isolated radial-fit timing](../../results/spectral-ca-measured-v1/lens-fit-timings.json)

| Wall time, median (range), seconds | Quality | Spectral CA | Spectral / Quality |
| --- | ---: | ---: | ---: |
| Cab, full 102 MP | 30.82 (30.81–30.86) | 28.86 (28.77–29.45) | 0.94× |
| Plaque, full 102 MP | 30.51 (30.41–30.66) | 28.59 (28.50–28.67) | 0.94× |
| IFC, full 102 MP | 31.20 (31.09–31.21) | 29.36 (29.18–29.37) | 0.94× |
| Plaque, 475×244 ROI | 4.63 (4.51–4.65) | 5.43 (5.42–5.54) | 1.17× |

The default mode reproduced all **77 native PNG and linear-array outputs** for the 37 registered cases byte for byte. A separately built wheel, imported in an isolated interpreter, reproduced every uint16 value in the left cab mesh and celebration plaque TIFFs. [Native replay](../../results/spectral-ca-measured-v1/shipping-replay.json) · [Installed-wheel check](../../results/spectral-ca-measured-v1/distribution-replay.json) · [Evaluation sources and hashes](../../results/spectral-ca-measured-v1/evaluation-sources.json)


```sh
uv sync --locked --extra ca
.venv/bin/demosaic infer input.raf output.tiff --mode spectral-ca
.venv/bin/python scripts/fixed_qualitative.py render --mode spectral-ca --label my-spectral-review
.venv/bin/python scripts/score_cab_contrast.py --run my-spectral-review --spatial-checks --output .cache/my-spectral-cab.json
```

[RAW inference and 16-bit TIFFs](../../usage.md) · [Training recipe and reproduction](radiance.md#reproduction) · [Fixed suite protocol](../../fixed-qualitative.md) · [Standard PSNR history](../../performance-history.md)
