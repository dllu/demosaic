# Joint lens training, sensor radiance and cab-mesh transfer

The camera-initialized unified decoder at 2,000 updates improved mean sensor-radiance SNR over Quality by 0.17, 0.11 and 0.07 dB at low, middle and high noise. Only the low-noise interval excludes zero. Its nominal Ochanomizu cab contrast reached 48/37% and 56/49% of the two directions in the independent ISO 100 exposures. It still draws extra texture inside the larger platform fence. The packaged 64k Unified model still renders the celebration plaque more sharply. [Paired radiance analysis](../../results/paired-lens-2000/reference-domain-analysis.json) · [Cab measurements](../../results/paired-lens-2000/cab-contrast.json) · [Current models](../../current-model.md)

## Photo and camera performance

| Single-exposure model | 427 photos, sRGB dB | Known cameras, CFA dB | Unseen cameras, CFA dB | Optical 128, supplied / blind, linear dB | Fixed 512 SNR vs Quality, low / middle / high dB |
| --- | ---: | ---: | ---: | --- | --- |
| Quality | 37.247 | 54.337 | 53.978 | 35.533 after geometric CA / 34.547 without correction | Reference |
| Unified V7, 64k | 36.805 | 53.132 | 52.832 | 36.73 supplied | −0.81 / −0.57 / −0.40 |
| Color-risk training, 2.5k | 37.125 | **54.370** | 53.610 | 35.525 / 34.069 | −0.381 / −0.365 / −0.310 |
| Paired lens training, 2k | 37.207 | 54.370 | 53.784 | 35.610 / 34.193 | −0.228 / −0.264 / −0.235 |
| Packed NAF, scalar detector gain, 15k | 34.238 | 53.645 | 52.899 | 35.049 / 34.669 | −2.654 / −2.034 / −1.820 |

The 2k paired model trails Quality by 0.041 dB on photos and 0.194 dB on unseen cameras. Its known-camera mean is 0.032 dB higher. The paired model gains 0.082 dB on photos and 0.174 dB on unseen cameras over the 2.5k color recipe. [Canonical rows and paired intervals](../../results/paired-lens-2000/paired-primary.json)

The 2.5k color model wins 28 of 427 photos and two of four known-camera scenes against Quality. Its +0.033 dB known-camera mean has a source-paired 95% interval of −0.090 to +0.155 dB. All five unseen-camera scenes favor Quality. The original packed model improved 1.195 dB on photos and 0.271/0.288 dB on known/unseen cameras between 7.5k and 15k updates. Quality leads on all 427 photos at the later checkpoint. Both 2k–2.5k camera-initialized runs use the full Quality RGB trunk at initialization and one trainable signed-GAT decoder at inference. The packed control learns the restoration trunk from scratch with distillation. [Color training and source-paired comparisons](../../results/color-risk-2500/paired-primary.json) · [Packed comparison](../../results/packed-sensor-15000/paired-primary.json) · [Matched 7.5k prefix](../../results/packed-parent-7500/primary.json) · [V7](README.md)

The camera-initialized models have a common Quality donor and a trained lens initializer. The 2.5k run trains color interventions and comparisons against a frozen teacher on 20,000 examples in 3,045.47 s (1,500 updates on A100, 1,000 on L4). The 2k paired-lens model adds ordinary photos/registered cameras to the physics batches and simulates two lens observations of one radiance target. It used 16,000 examples in 2,696.02 s (500 updates on GB10, 1,500 on A100). The 15k control used 240,000 examples in 13,404.00 s on L4. Durations cover training. All columns above use the source-bound EMA weights. Canonical tests use blind optics, identical Bayer observations and IEEE FP32. The real crops use the repository's tiled FP16 policy, the embedded GFX prior and aperture-dependent PSF unless a fitted prior is explicitly labeled. [Color recipe and weights](../../results/color-risk-2500/checkpoint.json) · [Paired recipe and weights](../../results/paired-lens-2000/checkpoint.json) · [Packed recipe and weights](../../results/packed-sensor-15000/checkpoint.json)

On the development subset, the 2k paired continuation gains 0.074 dB on photos, 0.081 dB on known cameras and 0.134 dB on unseen cameras over its 500-update parent. Its highlight subset improves by 0.202 dB. The parent has development and independent-noise results only. [Matched checkpoint scores](../../results/paired-lens-2000/matched-prefix.json)

## What changes when the reference retains highlight radiance

The 512-source experiment has six independent noisy Bayer readings of each scene at each noise level. The evaluation reproduced every original observation hash and Quality score. Its historical target projects exposed linear sRGB to [0,1], then maps it back into camera RGB. The same simulator also provides the integrated camera radiance that generated the measurements. The following values compare exactly the same two predictions under three references. Parentheses give 95% paired bootstrap intervals over 512 source photographs. [Evaluation program](../../results/paired-lens-2000/reference-domain-evaluation.py) · [Compressed source measurements](../../results/paired-lens-2000/reference-domain-rows.json.gz) · [Bootstrap and 144/368 source split](../../results/paired-lens-2000/reference-domain-analysis.json)

| Paired lens 2k minus Quality, dB | Low | Middle | High |
| --- | ---: | ---: | ---: |
| Historical clipped reference, both original outputs | −0.228 (−0.294, −0.163) | −0.264 (−0.329, −0.202) | −0.235 (−0.292, −0.181) |
| Integrated sensor radiance, both original outputs | +0.169 (+0.037, +0.297) | +0.110 (−0.005, +0.223) | +0.070 (−0.028, +0.166) |
| Identical reference-white conversion of both outputs | −0.002 (−0.039, +0.037) | −0.046 (−0.068, −0.024) | −0.042 (−0.059, −0.026) |

On the 144 photographs containing over-range reference values, the mean sensor-radiance advantages are +0.563/+0.384/+0.291 dB. On the other 368 they are +0.015/+0.002/−0.017 dB. The model has gained highlight radiance fidelity. The in-range comparison still identifies a high-noise denoising deficit. Independent repeat SNR, canonical display PSNR and camera CFA measurements remain separate in the history. [Historical SNR receipt](../../results/paired-lens-2000/confirm-snr.json) · [Experiments](../../experiments.md)

## Full-frame red and blue registration

The fitted-prior comparison uses the same 219 red and 215 blue high-confidence CFA patch measurements as the Quality geometric baseline. The fit uses the full sensor, independently of ROI, and feeds a spatially varying two-channel radial field into the unified model before demosaicing. The neural weights, sensor inputs, ISO conditioning and output transfer remain fixed. Both wire directions in each of the two Ochanomizu crops change by only a few percentage points. The registered plaque improved considerably more. Median 10–90% width, median RGB midpoint separation and maximum bright overshoot are measured across the six central-row star edges. [All five rows, 2k fitted](../../results/paired-lens-2000/matched-field-paired/plaque-profiles.json) · [All five rows, V7 fitted](../../results/paired-lens-2000/matched-field-v7/plaque-profiles.json) · [Crop coordinates and hashes](../../results/paired-lens-2000/matched-field-board.json)

| Same weights and sensor crop | Width, native px | RGB midpoint spread, px | Bright overshoot |
| --- | ---: | ---: | ---: |
| Quality + embedded geometric CA | 4.133 | 0.604 | 0.57% |
| Quality + fitted geometric CA | 4.125 | 0.150 | 0.68% |
| Paired lens 2k, embedded | 4.095 | 0.656 | 0.72% |
| Paired lens 2k, fitted | 3.972 | 0.102 | 1.40% |
| Unified V7, embedded | 2.675 | 0.060 | 0.00% |
| Unified V7, fitted | 2.439 | 0.025 | 0.47% |

![Native plaque crops with a fixed RAW display exposure of +2 EV and the registered camera JPEG](../../results/paired-lens-2000/matched-field-plaque.png)

The warm fringe along the date and poleward side of the white border diminishes with the fitted 2k prior. The date, shield and wreath remain softer than V7. V7 with the same field reaches 59% of the geometric baseline width and has a small bright shoulder. The JPEG shows dark relief around the lettering and stars. Its tone curve, sharpening and noise reduction make it a photographic reference. The training targets come from photographic surfaces, with simulated PSF, sample integration and sensor noise. [Fitted 2k date, wreath, lettering, rim and stars](../../results/paired-lens-2000/matched-field-paired/plaque-detail.json) · [Fitted V7 regions](../../results/paired-lens-2000/matched-field-v7/plaque-detail.json)

## Native mesh, texture boundaries and sky

| Model | Left nominal / station-fit, direction 1/2 | Right nominal / station-fit, direction 1/2 | Flat-field green/chroma HP, DN16 | p95 transfer 6–12 px beyond isolated/crossing wires |
| --- | --- | --- | ---: | ---: |
| Quality | 6/8% · 15/17% | 19/12% · 24/20% | 3.91 / 3.75 | 5.63 / 4.53% |
| Paired lens 2k | 48/37% · 43/37% | 56/49% · 52/44% | 4.30 / 4.26 | 13.46 / 18.42% |
| Color risk 2.5k | 50/39% · 45/39% | 59/52% · 55/47% | 4.26 / 4.27 | 14.27 / 19.33% |
| Packed NAF 15k | 30/22% · 50/47% | 53/54% · 66/67% | 28.00 / 30.65 | 19.70 / 20.09% |

The ISO 6400 and ISO 100 cab frames have different apertures, exposures and moving subjects. The cameras' two JPEGs are independent references. At +4 EV the 2k model recovers both right wire families. Their intersections are softer than its 500-update prefix, which reached 63/56% on the right and 54/42% on the left. The dark pit near the cab post survives in both the paired and the color model. The separately tested calibrated read likelihood removes it. The 15k packed output has colored grain on the rail and in the spaces between wires. Its station-fit right contrast overstates the visible recovery. [2k cab and both JPEGs](../../results/paired-lens-2000/cab-native.png) · [2.5k cab](../../results/color-risk-2500/cab-native.png) · [15k cab](../../results/packed-sensor-15000/cab-native.png) · [Sub-black measurement test](read-likelihood.md)

At the larger DSCF3879 fence the two camera-initialized models retain the wire outlines and introduce dark diamonds within cells. Those diamonds are absent from the ISO 100 reference. Both have even overcast sky, reasonably continuous building bracing and softer leaf interiors than ISO 100. The packed model leaves grain on the platform fence, mottled brick and some sky specks. At Guangzhou IFC +4 EV the 2k and 2.5k rims at ISO 700 are easier to follow than Quality's. At ISO 2500 the shaft and lower rim fade. The packed model has more mottling along the edge at ISO 700. The Sony airplane windows and GFX 50R wall seams persist in the two camera models. The packed model adds grain to those surfaces and colored residue to the Q2 rocks. [Paired platform](../../results/paired-lens-2000/platform.png) · [Color platform](../../results/color-risk-2500/platform.png) · [Packed platform](../../results/packed-sensor-15000/platform.png) · [IFC 700](../../results/paired-lens-2000/ifc-iso700.png) · [1600](../../results/paired-lens-2000/ifc-iso1600.png) · [2500](../../results/paired-lens-2000/ifc-iso2500.png) · [Three-camera boards for paired](../../results/paired-lens-2000/three-cameras.png), [color](../../results/color-risk-2500/three-cameras.png) and [packed](../../results/packed-sensor-15000/three-cameras.png)

### Native exact targets

Each board uses the same 96×96 detector pixels, WB, color matrix and 0 EV display across its columns. The columns show noisy CFA with Malvar interpolation, Quality plus geometric CA, unified restoration and exact integrated RGB. The camera-initialized models retain the broad sunflower outline but miss individual seeds. Window mullions and roof tiles remain soft. The held-out bark, fur, Almaty roof and Handorf façade use their fixed native ROIs and exposures. [Registered targets for paired](../../results/paired-lens-2000/exact-targets.png), [color](../../results/color-risk-2500/exact-targets.png) and [packed](../../results/packed-sensor-15000/exact-targets.png)

**Paired lens 2k.** [Sources, detector coordinates, shot/read variance and checkpoint](../../results/paired-lens-2000/triplets.json)

![2k paired model on native sunflower](../../results/paired-lens-2000/target-1.png)
![2k paired model on native dormer](../../results/paired-lens-2000/target-2.png)

**Color risk 2.5k.** [Sources, detector coordinates, shot/read variance and checkpoint](../../results/color-risk-2500/triplets.json)

![2.5k color model on native sunflower](../../results/color-risk-2500/target-1.png)
![2.5k color model on native dormer](../../results/color-risk-2500/target-2.png)

**Packed 15k.** [Sources, detector coordinates, shot/read variance and checkpoint](../../results/packed-sensor-15000/triplets.json)

![15k packed model on native sunflower](../../results/packed-sensor-15000/target-1.png)
![15k packed model on native dormer](../../results/packed-sensor-15000/target-2.png)
