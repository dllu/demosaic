# Training the optical teacher and the sensor noise model

Supplying the correct blur to the training teacher and sampling a continuous range of detector noise both bring the 427-photo score close to Quality. The held-out camera scenes and six-repeat SNR panel still favor Quality overall. The median width of the stars depends strongly on the supplied lens calibration. All main benchmark results below use a single blind forward pass. [Longer training and optical teacher comparisons](optical-teacher-controls.md) [Full-frame fitted lens experiment](optical-response.md) · [Independent read-noise transfer](photographic-response.md#how-much-electronic-noise-passes-through-the-trained-model)

## Fixed panels

| Single EMA | 427 photos | Known / unseen CFA | 128 optical, supplied CA / blind | 512 photos, total SNR Δ vs Quality at low / middle / high gain |
| --- | --- | --- | --- | --- |
| Quality | 37.247 | 54.337 / 53.978 | 35.533 geometric / 34.547 | reference |
| [Optical teacher, 8k](../../results/psf-teaching-control-8000/primary.json) | 37.245 | 54.358 / 53.579 | 35.494 / 34.130 | −0.206 / −0.246 / −0.219 |
| [Continuous sensor noise, 8k](../../results/continuous-sensor-8000/primary.json) | 37.243 | 54.342 / 53.606 | 35.513 / 34.153 | −0.206 / −0.247 / −0.225 |
| [Continuous sensor noise, 10k](../../results/continuous-long-10000/primary.json) | 37.248 | 54.335 / 53.579 | 35.454 / 34.125 | −0.208 / −0.245 / −0.237 |
| [Continuous sensor noise, 12k](../../results/continuous-long-12000/primary.json) | 37.256 | 54.314 / 53.607 | 35.419 / 34.091 | −0.193 / −0.243 / −0.238 |
| [Block color risk, 10k](../../results/block-color-10000/primary.json) | 37.247 | 54.316 / 53.566 | 35.458 / 34.126 | −0.214 / −0.252 / −0.241 |
| [Identifiable PSF, 12k](../../results/identifiable-psf-12000/primary.json) | 37.255 | 54.300 / 53.587 | 35.412 / 34.098 | −0.187 / −0.246 / −0.245 |
| [Camera-source sampling, 16k](../../results/source-radiance-16000/primary.json) | 37.259 | 54.317 / 53.540 | 35.540 / 34.169 | −0.187 / −0.239 / −0.225 |
| [Independent electronic readouts, 4k](../../results/paired-read-4000/primary.json) | 37.221 | 54.416 / 53.623 | 35.513 / 34.132 | −0.231 / −0.275 / −0.238 |
| [Optical profile fit, 8.8k](../../results/profile-psf-8800/primary.json) | 37.243 | 54.341 / 53.608 | 35.515 / 34.154 | −0.206 / −0.247 / −0.225 |
| [Blind optics, 12k](../../results/blind-optics-12000/primary.json) | 37.032 | 54.189 / 53.297 | 35.461 / 34.879 | −0.691 / −0.467 / −0.301 |
| [Blind optical presence, 12k](../../results/blind-presence-12000/primary.json) | 37.236 | 54.243 / 53.382 | 35.461 / 34.904 | −0.349 / −0.300 / −0.248 |
| [Packed camera anchor, 7.5k](../../results/packed-camera-anchor-7500/primary.json) | 32.756 | 53.084 / 52.533 | 34.536 / 34.208 | −4.152 / −3.253 / −2.837 |

The 427-photo scores average the frozen exposures for each photograph. The camera panel averages four known or five unseen scenes. The separate SNR test repeats each noise draw six times on 512 independent photographs. [Score history and source registry](../../performance-history.md)

## Native Bayer detail

| Single EMA | Nominal left · right, two wire directions each | Station fit, left · right | Star width / RGB spread (px) | Bright overshoot | Flat green / chroma RMS (DN16) | Crossing leakage p95 |
| --- | --- | --- | --- | --- | --- | --- |
| [Optical teacher, 8k](../../results/psf-teaching-control-8000/cab-native.png) | 41%/27% · 46%/41% | 40%/35% · 45%/42% | 3.98 / 0.65 | 0.68% | 4.02 / 4.08 | 16.9% |
| [Continuous sensor noise, 8k](../../results/continuous-sensor-8000/cab-native.png) | 42%/27% · 46%/41% | 39%/31% · 44%/40% | 3.99 / 0.65 | 0.66% | 4.02 / 4.07 | 16.9% |
| [Continuous sensor noise, 10k](../../results/continuous-long-10000/cab-native.png) | 41%/26% · 46%/41% | 39%/32% · 45%/42% | 3.94 / 0.66 | 0.65% | 3.94 / 4.05 | 15.6% |
| [Continuous sensor noise, 12k](../../results/continuous-long-12000/cab-native.png) | 39%/25% · 44%/40% | 38%/32% · 45%/41% | 3.90 / 0.66 | 0.60% | 3.94 / 4.02 | 14.4% |
| [Block color risk, 10k](../../results/block-color-10000/cab-native.png) | 41%/27% · 46%/42% | 40%/35% · 46%/44% | 3.94 / 0.66 | 0.67% | 3.98 / 4.07 | 16.4% |
| [Identifiable PSF, 12k](../../results/identifiable-psf-12000/cab-native.png) | 39%/25% · 44%/40% | 38%/33% · 45%/43% | 3.93 / 0.66 | 0.62% | 3.96 / 4.03 | 15.2% |
| [Camera-source sampling, 16k](../../results/source-radiance-16000/cab-native.png) | 37%/25% · 42%/41% | 36%/34% · 42%/41% | 3.84 / 0.64 | 0.60% | 3.89 / 3.95 | 13.7% |
| [Independent electronic readouts, 4k](../../results/paired-read-4000/cab-native.png) | 46%/32% · 51%/45% | 43%/34% · 48%/42% | 4.08 / 0.66 | 0.76% | 4.28 / 4.18 | 13.9% |
| [Optical profile fit, 8.8k](../../results/profile-psf-8800/cab-native.png) | 42%/27% · 46%/41% | 39%/31% · 44%/40% | 3.87 / 0.64 | 0.69% | 4.02 / 4.07 | 16.9% |
| [Blind optics, 12k](../../results/blind-optics-12000/cab-native.png) | 42%/27% · 46%/41% | 39%/31% · 44%/40% | 3.98 / 0.65 | 0.66% | 5.08 / 4.35 | 15.3% |
| [Blind optical presence, 12k](../../results/blind-presence-12000/cab-native.png) | 42%/27% · 46%/41% | 39%/31% · 44%/40% | 3.98 / 0.65 | 0.66% | 4.50 / 4.20 | 15.6% |
| [Packed camera anchor, 7.5k](../../results/packed-camera-anchor-7500/cab-native.png) | 28%/26% · 52%/55% | 56%/60% · 68%/73% | 3.49 / 0.33 | 8.10% | 47.96 / 54.37 | 22.5% |

The camera-stem models show both wire directions on the right cab. The weaker left diagonal fades beneath the crossbar. Several openings in the larger station fence fill with dark diamonds. Foliage loses fine leaf tips while the overcast sky looks smooth. The low-ISO references use a different aperture and exposure time. [Station and foliage](../../gfx-qualitative.md) · [Cab references and camera JPEGs](../../gfx-green-mesh.md)

The plaque rows use the embedded CA table at +2 EV. Red and blue remain displaced at fine edges, and the raised date and gold lettering are soft. The fitted-field V7 comparison resolves smaller details. On the IFC at +4 EV, ISO 700 conditioning retains more helipad structure than 2500. The open sky shows a broad gradient. The six cross-camera crops retain the large GFX wall seam and soften the Sony window detail. [Fitted star profiles](full-sensor-registration.md) · [Fixed sensor coordinates and exposure](../../fixed-qualitative.md)

## Matched comparisons and exact native targets

The two strips for each endpoint show noisy Malvar, geometric Quality, the candidate and the exact integrated target at the same native 96 × 96 coordinates and 0 EV. Individual sunflower seeds and dormer tiles merge in the reconstructions. The 37-case replay also includes bark, fur, the Almaty rooftop and the Handorf façade. Times below measure training. An isolated timed full-frame inference comparison is pending.

### Optical teacher, 8k

The teacher receives the simulated PSF and the same lateral displacement used to form the detector observations. On the 427 photos its difference from Quality is −0.003 dB (paired 95% interval −0.011 to 0.005). Differences from source-radiance-8000 are 0.001 / −0.003 / 0.012 dB on the three primary panels. [Matched source intervals](../../results/psf-teaching-control-8000/matched-sensor-training.json) · [Quality comparison](../../results/psf-teaching-control-8000/paired-primary.json)

EMA SHA256 `894b5a6a227807a3d9cdf05306d88c77b3eb95ff4526d8627f85825a460e341b`. The endpoint represents 8,000 updates, 64,000 examples and 7,952.46 training seconds on GB10 and Colab A100. [Recipe, update segments and parent](../../results/psf-teaching-control-8000/training.json) · [Checkpoint and source archive](../../results/psf-teaching-control-8000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/psf-teaching-control-8000/triplets.json)

[37 native cases](../../results/psf-teaching-control-8000/fixed-run.json) · [Cab with both JPEG references](../../results/psf-teaching-control-8000/cab.png) · [Station](../../results/psf-teaching-control-8000/platform.png) · [Plaque](../../results/psf-teaching-control-8000/plaque.png) · [Exact targets](../../results/psf-teaching-control-8000/exact-targets.png) · [IFC 700](../../results/psf-teaching-control-8000/ifc-iso700.png) · [1600](../../results/psf-teaching-control-8000/ifc-iso1600.png) · [2500](../../results/psf-teaching-control-8000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/psf-teaching-control-8000/three-cameras.png) · [Tile sensitivity](../../results/psf-teaching-control-8000/grid.json) · [Sky](../../results/psf-teaching-control-8000/real-sky-transfer.json) · [Texture leakage](../../results/psf-teaching-control-8000/photographic-leakage.json)

![Optical teacher, 8k, native noisy, geometric Quality, unified and exact sunflower target](../../results/psf-teaching-control-8000/target-1.png)

![Optical teacher, 8k, native noisy, geometric Quality, unified and exact dormer target](../../results/psf-teaching-control-8000/target-2.png)

### Continuous sensor noise, 8k

Continuously sampled gain and electronic read noise replace the fixed noise table on two thirds of eligible draws. The optical teacher uses the simulated PSF. On the 427 photos its difference from Quality is −0.004 dB (paired 95% interval −0.012 to 0.004). Differences from psf-teaching-control-8000 are −0.001 / −0.016 / 0.027 dB on the three primary panels. [Matched source intervals](../../results/continuous-sensor-8000/matched-sensor-training.json) · [Quality comparison](../../results/continuous-sensor-8000/paired-primary.json)

EMA SHA256 `e6bb7fd3fb519dc99a298880a0e9ba97997abc665fb8cc42f2723f17fd815477`. The endpoint represents 8,000 updates, 64,000 examples and 7,938.35 training seconds on GB10 and Colab A100. [Recipe, update segments and parent](../../results/continuous-sensor-8000/training.json) · [Checkpoint and source archive](../../results/continuous-sensor-8000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/continuous-sensor-8000/triplets.json)

[37 native cases](../../results/continuous-sensor-8000/fixed-run.json) · [Cab with both JPEG references](../../results/continuous-sensor-8000/cab.png) · [Station](../../results/continuous-sensor-8000/platform.png) · [Plaque](../../results/continuous-sensor-8000/plaque.png) · [Exact targets](../../results/continuous-sensor-8000/exact-targets.png) · [IFC 700](../../results/continuous-sensor-8000/ifc-iso700.png) · [1600](../../results/continuous-sensor-8000/ifc-iso1600.png) · [2500](../../results/continuous-sensor-8000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/continuous-sensor-8000/three-cameras.png) · [Tile sensitivity](../../results/continuous-sensor-8000/grid.json) · [Sky](../../results/continuous-sensor-8000/real-sky-transfer.json) · [Texture leakage](../../results/continuous-sensor-8000/photographic-leakage.json)

![Continuous sensor noise, 8k, native noisy, geometric Quality, unified and exact sunflower target](../../results/continuous-sensor-8000/target-1.png)

![Continuous sensor noise, 8k, native noisy, geometric Quality, unified and exact dormer target](../../results/continuous-sensor-8000/target-2.png)

### Continuous sensor noise, 10k

The 8k model continues on the same sensor mixture. On the 427 photos its difference from Quality is 0.000 dB (paired 95% interval −0.009 to 0.010). Differences from continuous-sensor-8000 are 0.005 / −0.007 / −0.028 dB on the three primary panels. [Matched source intervals](../../results/continuous-long-10000/matched-sensor-training.json) · [Quality comparison](../../results/continuous-long-10000/paired-primary.json)

EMA SHA256 `1f887728ab3f0ee09ad11f0b04750fdd8c045d45632b40358cff42b489bc4155`. The endpoint represents 10,000 updates, 80,000 examples and 10,448.42 training seconds on GB10 and Colab A100. [Recipe, update segments and parent](../../results/continuous-long-10000/training.json) · [Checkpoint and source archive](../../results/continuous-long-10000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/continuous-long-10000/triplets.json)

[37 native cases](../../results/continuous-long-10000/fixed-run.json) · [Cab with both JPEG references](../../results/continuous-long-10000/cab.png) · [Station](../../results/continuous-long-10000/platform.png) · [Plaque](../../results/continuous-long-10000/plaque.png) · [Exact targets](../../results/continuous-long-10000/exact-targets.png) · [IFC 700](../../results/continuous-long-10000/ifc-iso700.png) · [1600](../../results/continuous-long-10000/ifc-iso1600.png) · [2500](../../results/continuous-long-10000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/continuous-long-10000/three-cameras.png) · [Tile sensitivity](../../results/continuous-long-10000/grid.json) · [Sky](../../results/continuous-long-10000/real-sky-transfer.json) · [Texture leakage](../../results/continuous-long-10000/photographic-leakage.json)

![Continuous sensor noise, 10k, native noisy, geometric Quality, unified and exact sunflower target](../../results/continuous-long-10000/target-1.png)

![Continuous sensor noise, 10k, native noisy, geometric Quality, unified and exact dormer target](../../results/continuous-long-10000/target-2.png)

### Continuous sensor noise, 12k

The same training continuation reaches 12,000 updates. On the 427 photos its difference from Quality is 0.008 dB (paired 95% interval −0.002 to 0.019). Differences from continuous-long-10000 are 0.008 / −0.020 / 0.028 dB on the three primary panels. [Matched source intervals](../../results/continuous-long-12000/matched-sensor-training.json) · [Quality comparison](../../results/continuous-long-12000/paired-primary.json)

EMA SHA256 `ab4342172a70a0d3c6290f3929536680cebc235e08ff42e1b086dd874a8d59bb`. The endpoint represents 12,000 updates, 96,000 examples and 13,293.41 training seconds on GB10 and Colab A100. [Recipe, update segments and parent](../../results/continuous-long-12000/training.json) · [Checkpoint and source archive](../../results/continuous-long-12000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/continuous-long-12000/triplets.json)

[37 native cases](../../results/continuous-long-12000/fixed-run.json) · [Cab with both JPEG references](../../results/continuous-long-12000/cab.png) · [Station](../../results/continuous-long-12000/platform.png) · [Plaque](../../results/continuous-long-12000/plaque.png) · [Exact targets](../../results/continuous-long-12000/exact-targets.png) · [IFC 700](../../results/continuous-long-12000/ifc-iso700.png) · [1600](../../results/continuous-long-12000/ifc-iso1600.png) · [2500](../../results/continuous-long-12000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/continuous-long-12000/three-cameras.png) · [Tile sensitivity](../../results/continuous-long-12000/grid.json) · [Sky](../../results/continuous-long-12000/real-sky-transfer.json) · [Texture leakage](../../results/continuous-long-12000/photographic-leakage.json)

![Continuous sensor noise, 12k, native noisy, geometric Quality, unified and exact sunflower target](../../results/continuous-long-12000/target-1.png)

![Continuous sensor noise, 12k, native noisy, geometric Quality, unified and exact dormer target](../../results/continuous-long-12000/target-2.png)

### Block color risk, 10k

Spatially pooled color supervision operates on the signed detector coordinates. On the 427 photos its difference from Quality is −0.000 dB (paired 95% interval −0.009 to 0.009). Differences from continuous-long-10000 are −0.000 / −0.019 / −0.013 dB on the three primary panels. [Matched source intervals](../../results/block-color-10000/matched-sensor-training.json) · [Quality comparison](../../results/block-color-10000/paired-primary.json)

EMA SHA256 `58c6b64d10b6cfa94cf81e0c381c5d9ec334c57106f639aac9076466a8c85a15`. The endpoint represents 10,000 updates, 80,000 examples and 10,902.47 training seconds on GB10 and Colab A100. [Recipe, update segments and parent](../../results/block-color-10000/training.json) · [Checkpoint and source archive](../../results/block-color-10000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/block-color-10000/triplets.json)

[37 native cases](../../results/block-color-10000/fixed-run.json) · [Cab with both JPEG references](../../results/block-color-10000/cab.png) · [Station](../../results/block-color-10000/platform.png) · [Plaque](../../results/block-color-10000/plaque.png) · [Exact targets](../../results/block-color-10000/exact-targets.png) · [IFC 700](../../results/block-color-10000/ifc-iso700.png) · [1600](../../results/block-color-10000/ifc-iso1600.png) · [2500](../../results/block-color-10000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/block-color-10000/three-cameras.png) · [Tile sensitivity](../../results/block-color-10000/grid.json) · [Sky](../../results/block-color-10000/real-sky-transfer.json) · [Texture leakage](../../results/block-color-10000/photographic-leakage.json)

![Block color risk, 10k, native noisy, geometric Quality, unified and exact sunflower target](../../results/block-color-10000/target-1.png)

![Block color risk, 10k, native noisy, geometric Quality, unified and exact dormer target](../../results/block-color-10000/target-2.png)

### Identifiable PSF, 12k

Matched simulated optical observations teach distinct integrated sharp and blurred targets. On the 427 photos its difference from Quality is 0.008 dB (paired 95% interval −0.002 to 0.017). Differences from continuous-long-12000 are −0.001 / −0.014 / −0.020 dB on the three primary panels. [Matched source intervals](../../results/identifiable-psf-12000/matched-sensor-training.json) · [Quality comparison](../../results/identifiable-psf-12000/paired-primary.json)

EMA SHA256 `9234a2f3df7d8bbc2b5d3f934b33ea8b32e2cf1377f1114a4033fefec4455eca`. The endpoint represents 12,000 updates, 96,000 examples and 13,478.27 training seconds on GB10 and Colab A100. [Recipe, update segments and parent](../../results/identifiable-psf-12000/training.json) · [Checkpoint and source archive](../../results/identifiable-psf-12000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/identifiable-psf-12000/triplets.json)

[37 native cases](../../results/identifiable-psf-12000/fixed-run.json) · [Cab with both JPEG references](../../results/identifiable-psf-12000/cab.png) · [Station](../../results/identifiable-psf-12000/platform.png) · [Plaque](../../results/identifiable-psf-12000/plaque.png) · [Exact targets](../../results/identifiable-psf-12000/exact-targets.png) · [IFC 700](../../results/identifiable-psf-12000/ifc-iso700.png) · [1600](../../results/identifiable-psf-12000/ifc-iso1600.png) · [2500](../../results/identifiable-psf-12000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/identifiable-psf-12000/three-cameras.png) · [Tile sensitivity](../../results/identifiable-psf-12000/grid.json) · [Sky](../../results/identifiable-psf-12000/real-sky-transfer.json) · [Texture leakage](../../results/identifiable-psf-12000/photographic-leakage.json)

![Identifiable PSF, 12k, native noisy, geometric Quality, unified and exact sunflower target](../../results/identifiable-psf-12000/target-1.png)

![Identifiable PSF, 12k, native noisy, geometric Quality, unified and exact dormer target](../../results/identifiable-psf-12000/target-2.png)

### Camera-source sampling, 16k

Training continues with the original calibrated camera sampling and read profiles. On the 427 photos its difference from Quality is 0.011 dB (paired 95% interval 0.000 to 0.022). Differences from source-radiance-8000 are 0.015 / −0.045 / −0.027 dB on the three primary panels. [Matched source intervals](../../results/source-radiance-16000/matched-sensor-training.json) · [Quality comparison](../../results/source-radiance-16000/paired-primary.json)

EMA SHA256 `47177474172c6d11602457dca804df1fc314e73d1d05e0c5e61218e8ec00987f`. The endpoint represents 16,000 updates, 128,000 examples and 16,667.00 training seconds on GB10 and Colab A100. [Recipe, update segments and parent](../../results/source-radiance-16000/training.json) · [Checkpoint and source archive](../../results/source-radiance-16000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/source-radiance-16000/triplets.json)

[37 native cases](../../results/source-radiance-16000/fixed-run.json) · [Cab with both JPEG references](../../results/source-radiance-16000/cab.png) · [Station](../../results/source-radiance-16000/platform.png) · [Plaque](../../results/source-radiance-16000/plaque.png) · [Exact targets](../../results/source-radiance-16000/exact-targets.png) · [IFC 700](../../results/source-radiance-16000/ifc-iso700.png) · [1600](../../results/source-radiance-16000/ifc-iso1600.png) · [2500](../../results/source-radiance-16000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/source-radiance-16000/three-cameras.png) · [Tile sensitivity](../../results/source-radiance-16000/grid.json) · [Sky](../../results/source-radiance-16000/real-sky-transfer.json) · [Texture leakage](../../results/source-radiance-16000/photographic-leakage.json)

![Camera-source sampling, 16k, native noisy, geometric Quality, unified and exact sunflower target](../../results/source-radiance-16000/target-1.png)

![Camera-source sampling, 16k, native noisy, geometric Quality, unified and exact dormer target](../../results/source-radiance-16000/target-2.png)

### Independent electronic readouts, 4k

The model sees two independent electronic readouts of the same fixed photoelectrons. The camera and clean integrated target match across each pair. On the 427 photos its difference from Quality is −0.027 dB (paired 95% interval −0.034 to −0.020). Differences from optical-encoder-4000 are −0.003 / −0.005 / −0.004 dB on the three primary panels. [Matched source intervals](../../results/paired-read-4000/matched-sensor-training.json) · [Quality comparison](../../results/paired-read-4000/paired-primary.json)

EMA SHA256 `5229d087f1718e4965962a974a5e6c0b86ef98357a511365dc20661227b88122`. The endpoint represents 4,000 updates, 32,000 examples and 7,224.61 training seconds on GB10 and Colab L4. [Recipe, update segments and parent](../../results/paired-read-4000/training.json) · [Checkpoint and source archive](../../results/paired-read-4000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/paired-read-4000/triplets.json)

[37 native cases](../../results/paired-read-4000/fixed-run.json) · [Cab with both JPEG references](../../results/paired-read-4000/cab.png) · [Station](../../results/paired-read-4000/platform.png) · [Plaque](../../results/paired-read-4000/plaque.png) · [Exact targets](../../results/paired-read-4000/exact-targets.png) · [IFC 700](../../results/paired-read-4000/ifc-iso700.png) · [1600](../../results/paired-read-4000/ifc-iso1600.png) · [2500](../../results/paired-read-4000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/paired-read-4000/three-cameras.png) · [Tile sensitivity](../../results/paired-read-4000/grid.json) · [Sky](../../results/paired-read-4000/real-sky-transfer.json) · [Texture leakage](../../results/paired-read-4000/photographic-leakage.json)

![Independent electronic readouts, 4k, native noisy, geometric Quality, unified and exact sunflower target](../../results/paired-read-4000/target-1.png)

![Independent electronic readouts, 4k, native noisy, geometric Quality, unified and exact dormer target](../../results/paired-read-4000/target-2.png)

### Optical profile fit, 8.8k

A curvature penalty on natural edge profiles regularizes the fit of 1,152 PSF input coefficients. On the 427 photos its difference from Quality is −0.004 dB (paired 95% interval −0.012 to 0.004). Differences from psf-channel-8800 are 0.000 / −0.001 / −0.005 dB on the three primary panels. [Matched source intervals](../../results/profile-psf-8800/matched-sensor-training.json) · [Quality comparison](../../results/profile-psf-8800/paired-primary.json)

EMA SHA256 `3d8b8684147e827230aac7cf3201e047d3a70dcd06c76cfcad100f94b7c2fa5f`. The endpoint represents 8,800 updates, 67,200 examples and 8,453.99 training seconds on GB10, Colab A100 and L4. [Recipe, update segments and parent](../../results/profile-psf-8800/training.json) · [Checkpoint and source archive](../../results/profile-psf-8800/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/profile-psf-8800/triplets.json)

[37 native cases](../../results/profile-psf-8800/fixed-run.json) · [Cab with both JPEG references](../../results/profile-psf-8800/cab.png) · [Station](../../results/profile-psf-8800/platform.png) · [Plaque](../../results/profile-psf-8800/plaque.png) · [Exact targets](../../results/profile-psf-8800/exact-targets.png) · [IFC 700](../../results/profile-psf-8800/ifc-iso700.png) · [1600](../../results/profile-psf-8800/ifc-iso1600.png) · [2500](../../results/profile-psf-8800/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/profile-psf-8800/three-cameras.png) · [Tile sensitivity](../../results/profile-psf-8800/grid.json) · [Sky](../../results/profile-psf-8800/real-sky-transfer.json) · [Texture leakage](../../results/profile-psf-8800/photographic-leakage.json)

![Optical profile fit, 8.8k, native noisy, geometric Quality, unified and exact sunflower target](../../results/profile-psf-8800/target-1.png)

![Optical profile fit, 8.8k, native noisy, geometric Quality, unified and exact dormer target](../../results/profile-psf-8800/target-2.png)

### Blind optics, 12k

The blind lens estimator learns from crossed ideal, lateral-CA, blur and joint optical states. On the 427 photos its difference from Quality is −0.216 dB (paired 95% interval −0.238 to −0.194). Differences from continuous-long-12000 are −0.224 / −0.126 / −0.310 dB on the three primary panels. [Matched source intervals](../../results/blind-optics-12000/matched-sensor-training.json) · [Quality comparison](../../results/blind-optics-12000/paired-primary.json)

EMA SHA256 `0dc1216f156926a95d1e426888f6c237665097cb83dd1885b33bd10b83403455`. The endpoint represents 12,000 updates, 112,000 examples and 8,880.72 training seconds on GB10, Colab A100 and L4. [Recipe, update segments and parent](../../results/blind-optics-12000/training.json) · [Checkpoint and source archive](../../results/blind-optics-12000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/blind-optics-12000/triplets.json)

[37 native cases](../../results/blind-optics-12000/fixed-run.json) · [Cab with both JPEG references](../../results/blind-optics-12000/cab.png) · [Station](../../results/blind-optics-12000/platform.png) · [Plaque](../../results/blind-optics-12000/plaque.png) · [Exact targets](../../results/blind-optics-12000/exact-targets.png) · [IFC 700](../../results/blind-optics-12000/ifc-iso700.png) · [1600](../../results/blind-optics-12000/ifc-iso1600.png) · [2500](../../results/blind-optics-12000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/blind-optics-12000/three-cameras.png) · [Tile sensitivity](../../results/blind-optics-12000/grid.json) · [Sky](../../results/blind-optics-12000/real-sky-transfer.json) · [Texture leakage](../../results/blind-optics-12000/photographic-leakage.json)

![Blind optics, 12k, native noisy, geometric Quality, unified and exact sunflower target](../../results/blind-optics-12000/target-1.png)

![Blind optics, 12k, native noisy, geometric Quality, unified and exact dormer target](../../results/blind-optics-12000/target-2.png)

### Blind optical presence, 12k

Three logistic probabilities calibrated on separate training observations use sensor evidence before full-frame fitting. Explicitly supplied priors bypass the blind estimates. On the 427 photos its difference from Quality is −0.011 dB (paired 95% interval −0.021 to −0.002). Differences from blind-optics-12000 are 0.204 / 0.054 / 0.085 dB on the three primary panels. [Matched source intervals](../../results/blind-presence-12000/matched-sensor-training.json) · [Quality comparison](../../results/blind-presence-12000/paired-primary.json)

EMA SHA256 `e2f054f8c232fcdbde37b80d09068ca951a89c06e29d09e4fcd0e6caf93cb79b`. The endpoint represents 12,000 updates, 119,680 examples and 9,179.30 training seconds on GB10, Colab L4 and A100, plus CPU calibration. [Recipe, update segments and parent](../../results/blind-presence-12000/training.json) · [Checkpoint and source archive](../../results/blind-presence-12000/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/blind-presence-12000/triplets.json)

[37 native cases](../../results/blind-presence-12000/fixed-run.json) · [Cab with both JPEG references](../../results/blind-presence-12000/cab.png) · [Station](../../results/blind-presence-12000/platform.png) · [Plaque](../../results/blind-presence-12000/plaque.png) · [Exact targets](../../results/blind-presence-12000/exact-targets.png) · [IFC 700](../../results/blind-presence-12000/ifc-iso700.png) · [1600](../../results/blind-presence-12000/ifc-iso1600.png) · [2500](../../results/blind-presence-12000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/blind-presence-12000/three-cameras.png) · [Tile sensitivity](../../results/blind-presence-12000/grid.json) · [Sky](../../results/blind-presence-12000/real-sky-transfer.json) · [Texture leakage](../../results/blind-presence-12000/photographic-leakage.json)

![Blind optical presence, 12k, native noisy, geometric Quality, unified and exact sunflower target](../../results/blind-presence-12000/target-1.png)

![Blind optical presence, 12k, native noisy, geometric Quality, unified and exact dormer target](../../results/blind-presence-12000/target-2.png)

### Packed camera anchor, 7.5k

The packed NAF training branch uses a measured-site camera anchor. On the 427 photos its difference from Quality is −4.491 dB (paired 95% interval −4.608 to −4.374). Differences from packed-prox-7500 are −0.304 / −0.042 / −0.015 dB on the three primary panels. [Matched source intervals](../../results/packed-camera-anchor-7500/matched-sensor-training.json) · [Quality comparison](../../results/packed-camera-anchor-7500/paired-primary.json)

EMA SHA256 `dc6f71ea0aa1385bb94c388884aa0232603fcb3dc63ba7b90de3e37ba528d28f`. The endpoint represents 7,500 updates, 120,000 examples and 18,818.47 training seconds on GB10. [Recipe, update segments and parent](../../results/packed-camera-anchor-7500/training.json) · [Checkpoint and source archive](../../results/packed-camera-anchor-7500/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/packed-camera-anchor-7500/triplets.json)

The packed model leaves colored speckles in the foliage, around the wire crossings and in smooth regions. At ISO 700 the open IFC sky contains colored dots. Its helipad ring stays soft.

[37 native cases](../../results/packed-camera-anchor-7500/fixed-run.json) · [Cab with both JPEG references](../../results/packed-camera-anchor-7500/cab.png) · [Station](../../results/packed-camera-anchor-7500/platform.png) · [Plaque](../../results/packed-camera-anchor-7500/plaque.png) · [Exact targets](../../results/packed-camera-anchor-7500/exact-targets.png) · [IFC 700](../../results/packed-camera-anchor-7500/ifc-iso700.png) · [1600](../../results/packed-camera-anchor-7500/ifc-iso1600.png) · [2500](../../results/packed-camera-anchor-7500/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/packed-camera-anchor-7500/three-cameras.png) · [Tile sensitivity](../../results/packed-camera-anchor-7500/grid.json) · [Sky](../../results/packed-camera-anchor-7500/real-sky-transfer.json) · [Texture leakage](../../results/packed-camera-anchor-7500/photographic-leakage.json)

![Packed camera anchor, 7.5k, native noisy, geometric Quality, unified and exact sunflower target](../../results/packed-camera-anchor-7500/target-1.png)

![Packed camera anchor, 7.5k, native noisy, geometric Quality, unified and exact dormer target](../../results/packed-camera-anchor-7500/target-2.png)
