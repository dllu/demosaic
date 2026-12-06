# Longer paired-optics training, sub-black reads and optical conditioning

The paired-optics 8k endpoint reaches **37.242 dB** on 427 photographs. Its difference from Quality is −0.005 dB (95% paired interval −0.016 to +0.005). Extending the 2k checkpoint gains 0.035 dB on photos but loses 0.328 dB on unseen cameras and weakens both Ochanomizu wire directions. The optical encoder has the highest known-camera mean of the three runs at 54.421 dB. [Source-paired photo and camera results](../../results/paired-lens-8000/paired-primary.json) · [Longer training against its 2k checkpoint](../../results/paired-lens-8000/paired-training-control.json) · [PSNR history](../../performance-history.md)

| Model | 427 photos | Known cameras | Unseen cameras | Optical 128, supplied / blind | Independent SNR minus Quality, low / middle / high |
| --- | ---: | ---: | ---: | --- | --- |
| Quality | 37.247 | 54.337 | 53.978 | 35.533 with geometric CA / 34.547 | reference |
| [Paired optics 2k](../../results/paired-lens-2000/primary.json) | 37.207 | 54.370 | 53.784 | 35.610 / 34.193 | −0.228 / −0.264 / −0.235 |
| [Paired optics 8k](../../results/paired-lens-8000/primary.json) | 37.242 | 54.399 | 53.456 | 35.567 / 34.176 | −0.156 / −0.226 / −0.195 |
| [Read likelihood 2k](../../results/read-likelihood-2000/primary.json) | 37.207 | 54.397 | 53.772 | 35.592 / 34.179 | −0.231 / −0.267 / −0.235 |
| [Optical encoder 4k](../../results/optical-encoder-4000/primary.json) | 37.224 | 54.421 | 53.626 | 35.471 / 34.100 | −0.235 / −0.284 / −0.243 |

The 427-photo panel scores rendered sRGB. The camera panels score registered, measured CFA sites and give each scene equal weight. The optical panel has exact integrated RGB targets, and the independent 512-photo, six-repeat SNR panel uses its historical reference-white conversion. The 8k model wins on 226 of 427 photos and loses on every unseen-camera scene. Independently varying electronic noise isolates part of that loss. [Read noise, native crops and camera controls](electronic-read-noise.md) · [Two linear reference domains](paired-optics.md)

## Meshes, plaque and artifacts

| Model | Nominal ISO 6400 left · right (%) | Station fit left · right (%) | Star width / RGB midpoint spread (px) | Bright overshoot | Flat green / chroma RMS (DN16) | Crossing transfer 6–12 px, p95 |
| --- | --- | --- | --- | ---: | --- | ---: |
| [Paired optics 8k](../../results/paired-lens-8000/cab-native.png) | 41/29 · 47/39 | 39/30 · 44/37 | 4.090 / 0.658 | 0.67% | 4.00 / 4.10 | 16.19% |
| [Read likelihood 2k](../../results/read-likelihood-2000/cab-native.png) | 51/36 · 56/51 | 47/37 · 54/48 | 4.090 / 0.656 | 0.72% | 4.30 / 4.26 | 18.49% |
| [Optical encoder 4k](../../results/optical-encoder-4000/cab-native.png) | 47/32 · 51/45 | 43/34 · 48/42 | 4.070 / 0.661 | 0.76% | 4.25 / 4.16 | 14.17% |

Both independent ISO 100 frames differ from their ISO 6400 counterparts in aperture, shutter time and local contrast. The left cab wire remains below 50% under both profiles. At +4 EV the 8k model retains a dark pit beside the pale cab post. The read-likelihood and optical-encoder runs replace the pit with a faint diagonal segment. The larger platform fence shows dark diamonds within the openings on all three models. These diamonds lack a corresponding structure in the ISO 100 crop. Platform sky is visually even and fine foliage still merges into larger leaf clusters. [Cab exposures, camera JPEGs and both noise profiles](../../gfx-green-mesh.md) · [Platform sky, building, foliage and fence](../../gfx-qualitative.md)

On the Union Pacific plaque, the embossed highlights remain rounded. The embedded table leaves warm outlines along the stars. The date and gold lettering remain visibly softer than the camera JPEG. Full-frame radial registration improves alignment in a separate fixed-weight comparison. At IFC, the pad rim and some diagonal supports survive at ISO 700. Dark bracing softens as conditioning rises to ISO 2500. The open sky shows no obvious repeating texture at any of the three settings. The independent Q2, Sony and GFX 50R comparisons retain shadow grooves, aircraft windows and wall seams. [Registered plaque and camera JPEG](full-sensor-registration.md) · [IFC and fixed native replay protocol](../../fixed-qualitative.md)

## Training and exact targets

The paired-optics trajectory starts with the Quality RGB trunk, lens initialization and measured spectral decomposition, then trains one 33M-parameter decoder end to end. Its first 500 updates ran on GB10. The read-likelihood and optical-encoder runs fork the same 500-update optimizer. Read likelihood estimates the probability of a sub-black measurement outlier. The optical encoder also conditions detail in two encoder stages on displacement and blur. The read-likelihood model has a matched unmodified 2k result. The longer models have different update budgets. Each training receipt binds its input banks, recipe, source and cumulative time. Canonical scoring uses blind optics and IEEE FP32. Native replays use tiled FP16 convolutions, the registered priors and FP32 sensor operations. No full-frame timing was collected for these three endpoints.

### Paired optics 8k

8,000 cumulative updates and 64,000 examples took 7,433.63 training seconds on GB10 and Colab A100. EMA SHA256 `b7dc51eafb851e3902d0c3e5e3fbedf3979c3a04cfd6c5fadf2283efe82e4c40`. [Recipe](../../results/paired-lens-8000/training.json) · [Weights and frozen source](../../results/paired-lens-8000/checkpoint.json) · [Ground-truth crop coordinates and noise](../../results/paired-lens-8000/triplets.json) · [Bark, fur, Almaty and Handorf](../../results/paired-lens-8000/exact-targets.png) · [Plaque](../../results/paired-lens-8000/plaque.png) · [Cab](../../results/paired-lens-8000/cab-native.png) · [Platform](../../results/paired-lens-8000/platform.png) · [Q2, Sony and GFX 50R](../../results/paired-lens-8000/three-cameras.png) · [IFC 700](../../results/paired-lens-8000/ifc-iso700.png) · [1600](../../results/paired-lens-8000/ifc-iso1600.png) · [2500](../../results/paired-lens-8000/ifc-iso2500.png)

![Paired optics 8k, sunflower, registered native noisy, Quality plus geometric correction, unified and exact target](../../results/paired-lens-8000/target-1.png)

![Paired optics 8k, dormer, registered native noisy, Quality plus geometric correction, unified and exact target](../../results/paired-lens-8000/target-2.png)

### Read likelihood 2k

2,000 cumulative updates and 16,000 examples took 8,565.06 training seconds on GB10. The fork consumed 1,500 updates and 7,266.16 seconds. EMA SHA256 `df677d99641ecb4843943f3c0c6ab71a691e3e93809e0e322f6ceca100b09096`. [Recipe](../../results/read-likelihood-2000/training.json) · [Weights and frozen source](../../results/read-likelihood-2000/checkpoint.json) · [Ground-truth crop coordinates and noise](../../results/read-likelihood-2000/triplets.json) · [Bark, fur, Almaty and Handorf](../../results/read-likelihood-2000/exact-targets.png) · [Plaque](../../results/read-likelihood-2000/plaque.png) · [Cab](../../results/read-likelihood-2000/cab-native.png) · [Platform](../../results/read-likelihood-2000/platform.png) · [Q2, Sony and GFX 50R](../../results/read-likelihood-2000/three-cameras.png) · [IFC 700](../../results/read-likelihood-2000/ifc-iso700.png) · [1600](../../results/read-likelihood-2000/ifc-iso1600.png) · [2500](../../results/read-likelihood-2000/ifc-iso2500.png)

![Read likelihood 2k, sunflower, registered native noisy, Quality plus geometric correction, unified and exact target](../../results/read-likelihood-2000/target-1.png)

![Read likelihood 2k, dormer, registered native noisy, Quality plus geometric correction, unified and exact target](../../results/read-likelihood-2000/target-2.png)

### Optical encoder 4k

4,000 cumulative updates and 32,000 examples took 8,122.09 training seconds on GB10 and Colab L4. The fork consumed 3,500 updates and 6,823.18 seconds. EMA SHA256 `9235f3b3ccb96190b6b9ec4f203d5748dc6107169e2eb58a1efa9b47ab13f5dd`. [Recipe](../../results/optical-encoder-4000/training.json) · [Weights and frozen source](../../results/optical-encoder-4000/checkpoint.json) · [Ground-truth crop coordinates and noise](../../results/optical-encoder-4000/triplets.json) · [Bark, fur, Almaty and Handorf](../../results/optical-encoder-4000/exact-targets.png) · [Plaque](../../results/optical-encoder-4000/plaque.png) · [Cab](../../results/optical-encoder-4000/cab-native.png) · [Platform](../../results/optical-encoder-4000/platform.png) · [Q2, Sony and GFX 50R](../../results/optical-encoder-4000/three-cameras.png) · [IFC 700](../../results/optical-encoder-4000/ifc-iso700.png) · [1600](../../results/optical-encoder-4000/ifc-iso1600.png) · [2500](../../results/optical-encoder-4000/ifc-iso2500.png)

![Optical encoder 4k, sunflower, registered native noisy, Quality plus geometric correction, unified and exact target](../../results/optical-encoder-4000/target-1.png)

![Optical encoder 4k, dormer, registered native noisy, Quality plus geometric correction, unified and exact target](../../results/optical-encoder-4000/target-2.png)

All triplets use the identical 96 × 96 sensor pixels at 0 EV and the same view transform. Individual sunflower seeds, dormer roof tiles and some fine brick joints merge in the reconstructions. Bark fissures, the direction of the fur and the Almaty clock remain recognizable.
