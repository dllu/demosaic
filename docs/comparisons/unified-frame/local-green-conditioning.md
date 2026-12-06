# Conditioning the existing decoder on exposure and local green agreement

Two small fits adjust the preactivations of the first full-resolution encoder and decoder residual blocks in the circular-pupil network. An exposure-only fit uses a constant plus the electronic noise at black and 18% gray. The second adds measured local intensity, the electronic share of detector variance and signed fine- and mid-band covariance between the two Bayer green lattices. The fitted shift acts inside the decoder. The models use exactly one restoration forward pass.

Each fit used 384 AdamW updates on the same 2,262 training examples. The three-input fit trained 384 table entries, and the seven-input fit trained 896. The paired training ran for 1,693 seconds on GB10. The reported weights are the EMA tables, composed with the full circular-pupil parent `037b600b2847`. Their SHA256 prefixes are `a80092cea7b2` and `40154b2ba538`. The replay checks the parent and calibration source. [Exposure-only training](../../results/exposure-conditioned-384/training.json) · [Local green training](../../results/green-evidence-384/training.json) · [Measured green coordinates](../../results/unified-local-evidence/conditioning.py) · [Composition and inference](../../results/unified-local-evidence/replay.py)

Across all 427 photos, exposure-only conditioning scores 37.224 dB and local green conditioning scores 37.195 dB. Compared with the parent these are losses of 0.044 and 0.073 dB. Both retain positive mean total physical SNR against Quality, while repeat-only SNR remains lower. Known-camera means move by +0.001 and +0.005 dB from the parent. Neither fit improves the overall photographic result. [Exposure-only paired parent](../../results/exposure-conditioned-384/matched-sensor-training.json) · [Local green paired parent](../../results/green-evidence-384/matched-sensor-training.json)

## Photographs and controlled texture

The nominal ISO 6400 cab’s faint left diagonal rises from 29.0% of independent ISO 100 contrast to 29.8% with exposure conditioning and 29.5% with local green evidence. The right diagonal reaches 50.6% and 50.5%. The left crossings beneath the crossbar remain incomplete. On the main station shot, the overcast sky stays visually smooth and dark points remain inside the fence. The calibrated plaque width falls from 3.12 px to 3.10 and 3.08 px. The JPEG preserves more relief on the embossed date. [Exposure-conditioned cab, both noise profiles and camera JPEGs](../../results/exposure-conditioned-384/cab.png) · [Local green cab](../../results/green-evidence-384/cab.png) · [Local green calibrated star curve](../../results/green-evidence-384/calibrated-star-row.png)

On 96 interrupted crossings, the 95th percentile of absolute transfer 6–12 pixels past the real wire end is 20.76% for the parent, 20.71% with exposure conditioning and 20.67% with local green evidence. Quality measures 4.53%. The mean high-pass green/chroma residual on 96 flat surfaces is 3.91/3.75 DN16 for Quality, 3.91/3.95 for the parent, 3.95/3.96 with exposure conditioning and 3.95/3.98 with local green evidence. The amplified flat residuals agree with the visual impression of the station sky, but faint continued strands remain visible when the background changes to a different texture. [Per-crossing observations](../../results/unified-local-evidence/crossing.json) · [Flat residuals](../../results/unified-local-evidence/flat.json)

![Wire endings, a continuing second wire and a different background](../../results/unified-local-evidence/crossing.png)

## Native photographic references

The +4 EV IFC western sky retains broad shading. Raising conditioning from ISO 700 to 2500 weakens the helipad truss. Fine foliage and the rooftop ornament stay softer than their respective independent ISO 100 and exact photographic references. The Handorf beams remain visible. The additional Leica crop retains a smooth dark gradient, the Sony aircraft has a clipped bright fuselage, and the GFX 50R wall retains fine grain. [ISO 700](../../results/green-evidence-384/ifc-iso700.png) · [ISO 1600](../../results/green-evidence-384/ifc-iso1600.png) · [ISO 2500](../../results/green-evidence-384/ifc-iso2500.png) · [Three other cameras](../../results/green-evidence-384/three-cameras.png) · [Exposure-only station](../../results/exposure-conditioned-384/platform.png) · [Local green station](../../results/green-evidence-384/platform.png)

All four native boards below use 160 × 160 exact QI targets at +3 EV. From left to right they show the noisy Bayer observation, Quality, the parent, the fitted model and the clean target. [Exposure-only inputs and native coordinates](../../results/exposure-conditioned-384/fixed-triplets.json) · [Local green inputs and native coordinates](../../results/green-evidence-384/fixed-triplets.json)

![Exposure conditioning, Almaty](../../results/exposure-conditioned-384/fixed-triplet-1.png)
![Exposure conditioning, Handorf](../../results/exposure-conditioned-384/fixed-triplet-2.png)
![Local green conditioning, Almaty](../../results/green-evidence-384/fixed-triplet-1.png)
![Local green conditioning, Handorf](../../results/green-evidence-384/fixed-triplet-2.png)

Across 144 fresh acquisitions, local green conditioning gains 0.014 dB on the 36 photographed multi-direction surfaces and 0.027 dB on 18 single-direction surfaces versus the frozen parent. The exposure-only fit changes the same scores by −0.012 and −0.006 dB. On the multi-direction surfaces, repeat-only SNR falls by 0.070 dB for local green and 0.104 dB for exposure alone. The two fits also trade in opposite directions on 12 exact flat draws, with sensor PSNR changes of +0.129 and −0.130 dB. [Per-group summary](../../results/unified-local-evidence/summary.json) · [All independent acquisitions](../../results/unified-local-evidence/heldout.json.gz)

## Full photographic, camera and repeat-noise panels

All photo differences average paired results over the same 427 source images and all four Bayer patterns. The six-noisy column omits the ADC-only observation. The known and unseen camera columns use the frozen 72 and 90 measurements. In the two SNR columns that use physical radiance, total error includes bias and repeat noise, and repeat-only SNR measures variation over six independent exposures. Each triplet gives the differences from Quality at low, middle and high noise in dB. The historical total SNR uses the reference-white target. The photo and camera observations and the SNR panel use blind optics. The plaque scores use the calibrated f/9 diffraction width and refined radial CA.

| Model | All 427, dB | Difference from Quality [paired 95% interval] | Six noisy conditions, difference | Known / unseen camera PSNR |
| --- | ---: | --- | ---: | --- |
| Quality | 37.247 | Reference | Reference | 54.337 / 53.978 |
| [Circular-pupil parent](../../results/circular-pupil-576/paired-primary.json) | 37.268 | +0.020 [+0.009, +0.031] | −0.021 | 54.295 / 53.893 |
| [Exposure conditioning](../../results/exposure-conditioned-384/paired-primary.json) | 37.224 | −0.023 [−0.036, −0.010] | −0.031 | 54.295 / 53.859 |
| [Exposure and local green](../../results/green-evidence-384/paired-primary.json) | 37.195 | −0.053 [−0.066, −0.040] | −0.042 | 54.300 / 53.889 |

| Model | Nominal left | Nominal right | Station-fit left | Station-fit right |
| --- | ---: | ---: | ---: | ---: |
| Quality | 6.0 / 7.6% | 18.8 / 12.4% | 15.0 / 16.6% | 24.3 / 19.9% |
| [Circular-pupil parent](../../results/circular-pupil-576/cab.png) | 49.6 / 29.0% | 58.8 / 49.8% | 46.7 / 37.5% | 56.4 / 48.9% |
| [Exposure conditioning](../../results/exposure-conditioned-384/cab.png) | 49.9 / 29.8% | 59.2 / 50.6% | 47.2 / 38.8% | 57.1 / 49.8% |
| [Exposure and local green](../../results/green-evidence-384/cab.png) | 49.7 / 29.5% | 59.0 / 50.5% | 46.7 / 38.1% | 56.5 / 49.3% |

| Model | Historical total SNR | Sensor radiance total SNR | Sensor radiance repeat-only SNR |
| --- | --- | --- | --- |
| [Circular-pupil parent](../../results/circular-pupil-576/target-domains.json) | −0.198 / −0.253 / −0.247 | +0.330 / +0.207 / +0.158 | −0.248 / −0.251 / −0.260 |
| [Exposure conditioning](../../results/exposure-conditioned-384/target-domains.json) | −0.208 / −0.255 / −0.251 | +0.322 / +0.206 / +0.152 | −0.414 / −0.242 / −0.267 |
| [Exposure and local green](../../results/green-evidence-384/target-domains.json) | −0.239 / −0.257 / −0.255 | +0.275 / +0.201 / +0.146 | −0.271 / −0.223 / −0.261 |

| Model | Star width, px | RGB midpoint spread, px | Dark undershoot | Bright overshoot | Direction reversal |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Circular-pupil parent](../../results/circular-pupil-576/calibrated-plaque-camera.json) | 3.121 | 0.100 | 1.32% | 1.48% | 0.00% |
| [Exposure conditioning](../../results/exposure-conditioned-384/calibrated-plaque-camera.json) | 3.104 | 0.095 | 1.40% | 1.56% | 0.00% |
| [Exposure and local green](../../results/green-evidence-384/calibrated-plaque-camera.json) | 3.076 | 0.095 | 1.18% | 1.55% | 0.00% |
