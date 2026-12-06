# Training the optical teacher and the sensor noise model

Supplying the correct blur to the training teacher and sampling a continuous range of detector noise both bring the 427-photo score close to Quality. The held-out camera scenes and six-repeat SNR panel still favor Quality overall. The median width of the stars depends strongly on the supplied lens calibration. All main benchmark results below use a single blind forward pass. [Full-frame fitted lens experiment](optical-response.md) · [Independent read-noise transfer](photographic-response.md#how-much-electronic-noise-passes-through-the-trained-model)

## Fixed panels

| Single EMA | 427 photos | Known / unseen CFA | 128 optical, supplied CA / blind | 512 photos, total SNR Δ vs Quality at low / middle / high gain |
| --- | --- | --- | --- | --- |
| Quality | 37.247 | 54.337 / 53.978 | 35.533 geometric / 34.547 | reference |
| [Optical teacher, 8k](../../results/psf-teaching-control-8000/primary.json) | 37.245 | 54.358 / 53.579 | 35.494 / 34.130 | −0.206 / −0.246 / −0.219 |
| [Continuous sensor noise, 8k](../../results/continuous-sensor-8000/primary.json) | 37.243 | 54.342 / 53.606 | 35.513 / 34.153 | −0.206 / −0.247 / −0.225 |
| [Continuous sensor noise, 10k](../../results/continuous-long-10000/primary.json) | 37.248 | 54.335 / 53.579 | 35.454 / 34.125 | −0.208 / −0.245 / −0.237 |
| [Optical profile fit, 8.8k](../../results/profile-psf-8800/primary.json) | 37.243 | 54.341 / 53.608 | 35.515 / 34.154 | −0.206 / −0.247 / −0.225 |

The 427-photo scores average the frozen exposures for each photograph. The camera panel averages four known or five unseen scenes. The separate SNR test repeats each noise draw six times on 512 independent photographs. [Score history and source registry](../../performance-history.md)

## Native Bayer detail

| Single EMA | Nominal left · right, two wire directions each | Station fit, left · right | Star width / RGB spread (px) | Bright overshoot | Flat green / chroma RMS (DN16) | Crossing leakage p95 |
| --- | --- | --- | --- | --- | --- | --- |
| [Optical teacher, 8k](../../results/psf-teaching-control-8000/cab-native.png) | 41%/27% · 46%/41% | 40%/35% · 45%/42% | 3.98 / 0.65 | 0.68% | 4.02 / 4.08 | 16.9% |
| [Continuous sensor noise, 8k](../../results/continuous-sensor-8000/cab-native.png) | 42%/27% · 46%/41% | 39%/31% · 44%/40% | 3.99 / 0.65 | 0.66% | 4.02 / 4.07 | 16.9% |
| [Continuous sensor noise, 10k](../../results/continuous-long-10000/cab-native.png) | 41%/26% · 46%/41% | 39%/32% · 45%/42% | 3.94 / 0.66 | 0.65% | 3.94 / 4.05 | 15.6% |
| [Optical profile fit, 8.8k](../../results/profile-psf-8800/cab-native.png) | 42%/27% · 46%/41% | 39%/31% · 44%/40% | 3.87 / 0.64 | 0.69% | 4.02 / 4.07 | 16.9% |

The right cab mesh shows both wire directions. The weaker left diagonal fades beneath the crossbar. Several openings in the larger station fence fill with dark diamonds. Foliage loses fine leaf tips while the overcast sky looks smooth. The low-ISO references use a different aperture and exposure time. [Station and foliage](../../gfx-qualitative.md) · [Cab references and camera JPEGs](../../gfx-green-mesh.md)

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

### Optical profile fit, 8.8k

A curvature penalty on natural edge profiles regularizes the fit of 1,152 PSF input coefficients. On the 427 photos its difference from Quality is −0.004 dB (paired 95% interval −0.012 to 0.004). Differences from psf-channel-8800 are 0.000 / −0.001 / −0.005 dB on the three primary panels. [Matched source intervals](../../results/profile-psf-8800/matched-sensor-training.json) · [Quality comparison](../../results/profile-psf-8800/paired-primary.json)

EMA SHA256 `3d8b8684147e827230aac7cf3201e047d3a70dcd06c76cfcad100f94b7c2fa5f`. The endpoint represents 8,800 updates, 67,200 examples and 8,453.99 training seconds on GB10, Colab A100 and L4. [Recipe, update segments and parent](../../results/profile-psf-8800/training.json) · [Checkpoint and source archive](../../results/profile-psf-8800/checkpoint.json) · [Exact coordinates, conditioning and source IDs](../../results/profile-psf-8800/triplets.json)

[37 native cases](../../results/profile-psf-8800/fixed-run.json) · [Cab with both JPEG references](../../results/profile-psf-8800/cab.png) · [Station](../../results/profile-psf-8800/platform.png) · [Plaque](../../results/profile-psf-8800/plaque.png) · [Exact targets](../../results/profile-psf-8800/exact-targets.png) · [IFC 700](../../results/profile-psf-8800/ifc-iso700.png) · [1600](../../results/profile-psf-8800/ifc-iso1600.png) · [2500](../../results/profile-psf-8800/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/profile-psf-8800/three-cameras.png) · [Tile sensitivity](../../results/profile-psf-8800/grid.json) · [Sky](../../results/profile-psf-8800/real-sky-transfer.json) · [Texture leakage](../../results/profile-psf-8800/photographic-leakage.json)

![Optical profile fit, 8.8k, native noisy, geometric Quality, unified and exact sunflower target](../../results/profile-psf-8800/target-1.png)

![Optical profile fit, 8.8k, native noisy, geometric Quality, unified and exact dormer target](../../results/profile-psf-8800/target-2.png)
