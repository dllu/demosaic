# Camera-source sampling and photographic detail in the unified decoder

After 8,000 updates, training on camera-balanced RAW pairs and native radiance reaches 37.2438 dB on 427 photographs. Its difference from Quality is −0.0037 dB. It wins on 227 images, but the 95% source-paired interval includes zero. Its unseen-camera mean remains 0.411 dB below Quality. Extending the same trajectory from 6k to 8k gains 0.010 dB on photographs and weakens the dark left cab wire from 29% to 27% of the independent ISO 100 contrast. [Paired differences against Quality](../../results/source-radiance-8000/paired-primary.json) · [Same-trajectory and equal-budget controls](../../results/source-radiance-8000/paired-training-control.json)

| EMA model | 427 photos | Known / unseen cameras | 128 optical photos, supplied / blind | Independent SNR Δ vs Quality, low / medium / high |
| --- | ---: | ---: | ---: | ---: |
| Quality | 37.247 | 54.337 / 53.978 | 35.533 with geometric CA / 34.547 | reference |
| [Noise floor 4k](../../results/local-risk-floor-4000/primary.json) | 37.229 | 54.423 / 53.587 | 35.477 / 34.107 | −0.234 / −0.279 / −0.239 |
| [Camera sampling 6k](../../results/source-radiance-6000/primary.json) | 37.234 | 54.402 / 53.581 | 35.579 / 34.181 | −0.206 / −0.250 / −0.207 |
| [Photographic surfaces 6k](../../results/photographic-surfaces-6000/primary.json) | 37.235 | 54.397 / 53.625 | 35.863 / 34.183 | −0.202 / −0.246 / −0.206 |
| [Camera sampling 8k](../../results/source-radiance-8000/primary.json) | 37.244 | 54.361 / 53.567 | 35.502 / 34.135 | −0.206 / −0.248 / −0.222 |

The camera panels average registered CFA error within each scene. Synthetic optical exposures have exact integrated RGB targets. The independent SNR panel uses six redraws on each of 512 sources and the historical reference-white conversion. Canonical scoring uses blind optics and CUDA IEEE FP32. The fixed native review uses tiled inference with recorded per-capture conditioning. [PSNR history](../../performance-history.md) · [Reference domains](paired-optics.md)

## Matched training comparisons

The 4k noise-floor experiment uses the photon/read variance of the local color estimate when comparing errors against the teacher. It forks the optical encoder at 1k. Camera-source sampling starts from the 2k paired-lens optimizer and draws real registered camera pairs and low-ISO camera radiance from an admitted source bank. It also includes an optical encoder, separately occluded synthetic materials and exposure-bracket supervision. Its 8k comparison against the 8k paired-lens run measures their combined effect. [4k noise-floor comparison](../../results/local-risk-floor-4000/paired-training-control.json) · [Camera sampling recipe](../../results/source-radiance-6000/training.json)

Photographic surfaces and the 6k camera-sampling control share the same 4k optimizer. The new recipe incorporates texture from admitted photographs and green-guided interpolation of signed color differences. It gains 0.28 dB on the 128 supplied-optics photographs and 0.044 dB on unseen cameras. The fixed photo difference is +0.0015 dB. In the independent optical-motion test, high-noise photographs containing two texture directions recover 32.6% of the true displacement response, up from 32.1%. [Matched 6k comparisons](../../results/photographic-surfaces-6000/paired-training-control.json) · [Held-out photographic motion, sensor noise and optical width](photographic-response.md)

## Native structure and flat regions

| Model | Nominal left · right (%) | Station fit left · right (%) | Star 10–90% / RGB spread (px) | Bright overshoot | Flat green / chroma (DN16) | Crossing transfer p95, 6–12 px |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Noise floor 4k](../../results/local-risk-floor-4000/cab-native.png) | 47/33 · 51/46 | 44/35 · 49/43 | 4.08 / 0.66 | 0.75% | 4.30 / 4.22 | 14.48% |
| [Camera sampling 6k](../../results/source-radiance-6000/cab-native.png) | 44/29 · 48/42 | 42/34 · 46/41 | 4.02 / 0.65 | 0.74% | 4.07 / 4.10 | 16.02% |
| [Photographic surfaces 6k](../../results/photographic-surfaces-6000/cab-native.png) | 43/28 · 47/41 | 41/33 · 46/40 | 4.05 / 0.68 | 0.66% | 4.03 / 4.09 | 15.44% |
| [Camera sampling 8k](../../results/source-radiance-8000/cab-native.png) | 41/27 · 45/41 | 40/35 · 45/42 | 3.98 / 0.65 | 0.68% | 4.02 / 4.08 | 16.98% |

The registered +4 EV Ochanomizu crops preserve several right-hand crossings. The left wire is pale, with a short diagonal trace near the cab post. The larger platform fence shows some dark diamonds inside its openings. They have no matching structure in the independent lower-ISO exposure. Foliage forms clumps while the building frame and window boundaries stay legible. Overcast sky appears even. Both scenes use independently exposed, differently apertured ISO 100 references. The cab comparison also includes both straight-out-of-camera JPEGs. [Cab references under both conditioning profiles](../../gfx-green-mesh.md) · [Main platform fence, foliage, sky and building](../../gfx-qualitative.md)

The plaque stars have rounded highlights and a warm outline with the embedded lens table. The raised date, gold lettering and wreath are softer than in the camera JPEG. The table uses the fixed row across the three stars. The separately fitted full-frame CA field changes both width and registration. IFC at +4 EV retains more dark helipad bracing with ISO 700 conditioning than with 2500. Open sky has low-frequency shading and no obvious repeating mesh. On the independent cameras, the Q2 rock ridges and Sony windows soften, while the GFX 50R wall seams remain visible. [Fitted full-frame field](full-sensor-registration.md) · [Native replay inputs](../../fixed-qualitative.md)

## Training and native exact targets

Each row below uses the same 96 × 96 native coordinates, 0 EV display exposure and color transform across noisy Malvar, geometric Quality, unified and exact simulated target. Sunflower seeds blend into broader shapes, and dormer roof tiles and mortar joints soften. The registered bark retains deep grooves, while fur, the Almaty clock and the Handorf façade lose fine detail. Training times include the inherited trajectory. Full-frame inference timing for these specific weights is unmeasured.

### Noise floor 4k

4,000 updates, 32,000 examples and 8,323.68 training seconds on GB10 and Colab L4. The branch adds 3,000 updates in 5,964.30 seconds. EMA SHA256 `c280837f3bddac51efcd764b2cf2b47375a10051a76ab1dda96867f309a08ee4`. [Recipe and banks](../../results/local-risk-floor-4000/training.json) · [Checkpoint and frozen source](../../results/local-risk-floor-4000/checkpoint.json) · [Exact coordinates, exposure and noise](../../results/local-risk-floor-4000/triplets.json) · [Bark, fur and façades](../../results/local-risk-floor-4000/exact-targets.png) · [Main platform](../../results/local-risk-floor-4000/platform.png) · [Cab and camera JPEGs](../../results/local-risk-floor-4000/cab.png) · [Plaque](../../results/local-risk-floor-4000/plaque.png) · [Q2, Sony and GFX 50R](../../results/local-risk-floor-4000/three-cameras.png) · [IFC 700](../../results/local-risk-floor-4000/ifc-iso700.png) · [1600](../../results/local-risk-floor-4000/ifc-iso1600.png) · [2500](../../results/local-risk-floor-4000/ifc-iso2500.png) · [Tile-grid checks](../../results/local-risk-floor-4000/grid.json) · [Sky transfer](../../results/local-risk-floor-4000/real-sky-transfer.json)

![Noise floor 4k, sunflower, native noisy, geometric Quality, unified and exact target](../../results/local-risk-floor-4000/target-1.png)

![Noise floor 4k, dormer, native noisy, geometric Quality, unified and exact target](../../results/local-risk-floor-4000/target-2.png)

### Camera sampling 6k

6,000 updates, 48,000 examples and 5,517.37 training seconds on GB10 and Colab A100. The branch adds 4,000 updates in 2,821.35 seconds. EMA SHA256 `6fa4c62c461145c55bbba9e740bd8a698d16dbdc3c56b05771747cd5217914d9`. [Recipe and banks](../../results/source-radiance-6000/training.json) · [Checkpoint and frozen source](../../results/source-radiance-6000/checkpoint.json) · [Exact coordinates, exposure and noise](../../results/source-radiance-6000/triplets.json) · [Bark, fur and façades](../../results/source-radiance-6000/exact-targets.png) · [Main platform](../../results/source-radiance-6000/platform.png) · [Cab and camera JPEGs](../../results/source-radiance-6000/cab.png) · [Plaque](../../results/source-radiance-6000/plaque.png) · [Q2, Sony and GFX 50R](../../results/source-radiance-6000/three-cameras.png) · [IFC 700](../../results/source-radiance-6000/ifc-iso700.png) · [1600](../../results/source-radiance-6000/ifc-iso1600.png) · [2500](../../results/source-radiance-6000/ifc-iso2500.png) · [Tile-grid checks](../../results/source-radiance-6000/grid.json) · [Sky transfer](../../results/source-radiance-6000/real-sky-transfer.json)

![Camera sampling 6k, sunflower, native noisy, geometric Quality, unified and exact target](../../results/source-radiance-6000/target-1.png)

![Camera sampling 6k, dormer, native noisy, geometric Quality, unified and exact target](../../results/source-radiance-6000/target-2.png)

### Photographic surfaces 6k

6,000 updates, 48,000 examples and 6,004.19 training seconds on GB10 and Colab A100. The branch adds 2,000 updates in 1,621.38 seconds. EMA SHA256 `e1e45207276dfaa7ae4b00cb047034a4f225936fcddadb4997ae091407e646c6`. [Recipe and banks](../../results/photographic-surfaces-6000/training.json) · [Checkpoint and frozen source](../../results/photographic-surfaces-6000/checkpoint.json) · [Exact coordinates, exposure and noise](../../results/photographic-surfaces-6000/triplets.json) · [Bark, fur and façades](../../results/photographic-surfaces-6000/exact-targets.png) · [Main platform](../../results/photographic-surfaces-6000/platform.png) · [Cab and camera JPEGs](../../results/photographic-surfaces-6000/cab.png) · [Plaque](../../results/photographic-surfaces-6000/plaque.png) · [Q2, Sony and GFX 50R](../../results/photographic-surfaces-6000/three-cameras.png) · [IFC 700](../../results/photographic-surfaces-6000/ifc-iso700.png) · [1600](../../results/photographic-surfaces-6000/ifc-iso1600.png) · [2500](../../results/photographic-surfaces-6000/ifc-iso2500.png) · [Tile-grid checks](../../results/photographic-surfaces-6000/grid.json) · [Sky transfer](../../results/photographic-surfaces-6000/real-sky-transfer.json)

![Photographic surfaces 6k, sunflower, native noisy, geometric Quality, unified and exact target](../../results/photographic-surfaces-6000/target-1.png)

![Photographic surfaces 6k, dormer, native noisy, geometric Quality, unified and exact target](../../results/photographic-surfaces-6000/target-2.png)

### Camera sampling 8k

8,000 updates, 64,000 examples and 6,997.18 training seconds on GB10 and Colab A100. The branch adds 6,000 updates in 4,301.16 seconds. EMA SHA256 `53a08993b68a46f209b46cbe14cd29983de51628caf039af741f63b14c0c9e34`. [Recipe and banks](../../results/source-radiance-8000/training.json) · [Checkpoint and frozen source](../../results/source-radiance-8000/checkpoint.json) · [Exact coordinates, exposure and noise](../../results/source-radiance-8000/triplets.json) · [Bark, fur and façades](../../results/source-radiance-8000/exact-targets.png) · [Main platform](../../results/source-radiance-8000/platform.png) · [Cab and camera JPEGs](../../results/source-radiance-8000/cab.png) · [Plaque](../../results/source-radiance-8000/plaque.png) · [Q2, Sony and GFX 50R](../../results/source-radiance-8000/three-cameras.png) · [IFC 700](../../results/source-radiance-8000/ifc-iso700.png) · [1600](../../results/source-radiance-8000/ifc-iso1600.png) · [2500](../../results/source-radiance-8000/ifc-iso2500.png) · [Tile-grid checks](../../results/source-radiance-8000/grid.json) · [Sky transfer](../../results/source-radiance-8000/real-sky-transfer.json)

![Camera sampling 8k, sunflower, native noisy, geometric Quality, unified and exact target](../../results/source-radiance-8000/target-1.png)

![Camera sampling 8k, dormer, native noisy, geometric Quality, unified and exact target](../../results/source-radiance-8000/target-2.png)
