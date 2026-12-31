# Gentle28 at 12,000 updates

December 31, 2026. Training, all three numerical panels and [native review](review.json) are complete. Halving the peak learning rate helped photo PSNR and both camera means. The dim left mesh is still incomplete and the calibrated star edges are slightly wider. Keep [Quality 2](../../current-model.md) for general use.

## Training and evaluation

Experiment `native-nafnet-gentle28-012000` starts independently from [Directional 24k](../native-nafnet-directional-024000/report.md). The [matched General28 trial](../native-nafnet-general28-012000/report.md) used a peak rate of 0.00006, Gentle28 used 0.00003. Both use 28 blocks, 96/32 channel pooling, sensor conditioning, a training-only Bayer loss and the same teacher fade. Batches of 24 use 256 px crops through 10k, then 320 px. Both schedules have 3,944 corpus v2 photo updates alongside measured pairs, camera-linear data, PixelShift, repeated reads, flats, wires and optical simulations.

[Frozen training source](training-source.tar.xz) · [Update log](updates.jsonl.gz) · [EMA binding](checkpoint.json) · [History](../../performance-history.md)

The 12,000-update EMA used 288,000 examples in 9.78 active training hours. The separate primary evaluation took 13.5 minutes. Checkpoint SHA256 `f39e8da319c8544eed86f9baf58c87e8c49b2e0ef7c3530566eeb7ad0480b0ca`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.379 | +0.132 [+0.112, +0.151] | 337/427 | -0.165 |
| Known cameras | 54.045 | -0.292 [-0.781, +0.134] | 2/4 | +0.320 |
| Unseen cameras | 53.826 | -0.152 [-0.328, +0.024] | 1/5 | +0.186 |

The five ordinary-noise conditions average -0.050 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.887 |
| iso100-prior | +0.255 |
| iso1600-prior | +0.019 |
| iso12800-prior | -0.197 |
| shadows | -0.221 |
| highlights | +0.287 |
| legacy-noise | -0.108 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

### What the lower learning rate changed

The [paired comparison](paired-general28.json) matches Bayer inputs and aggregates by source. These numerical panels use CUDA IEEE FP32 with zero lens prior. Quality is the benchmark control. The fitted Quality 2 inference policy lacks matching broad-panel scores.

| Panel | General28 | Gentle28 | Δ dB (paired 95% interval) | Wins |
| --- | ---: | ---: | ---: | ---: |
| All seven | 37.3648 | 37.3793 | +0.0146 [+0.0093, +0.0209] | 320/427 |
| Five ordinary | 37.3877 | 37.3945 | +0.0067 [+0.0028, +0.0126] | 267/427 |
| Known | 54.0039 | 54.0453 | +0.0414 [+0.0213, +0.0614] | 4/4 |
| Unseen | 53.7506 | 53.8260 | +0.0753 [+0.0051, +0.1450] | 4/5 |

The largest gains came from highlights (+0.0350 dB) and ADC-only (+0.0334). The camera panels are small. ISO 12800 gained 0.00027 dB and shadows lost 0.00085. This tiny loss excludes the lower rate from the [predefined combination rule](../nafnet-refinement/report.md#conditional-training). The [development subset](../nafnet-depth/report.md#development-previews) peaked at 6k for both schedules. Full evaluations of those earlier weights are queued.

On [512 high-noise repeats](confirm-snr.json), Gentle28 trails Quality by 1.28 dB in repeat SNR and 0.39 dB in total SNR. Eight source means improved on repeat SNR. On [96 flat surfaces](flat-nulls.json) high-pass green and chroma RMS reach 10.28 and 10.99 DN16 versus 10.40 and 10.70 for General28 and 3.91 and 3.75 for Quality. The lower rate leaves the main dark-region problem unresolved.

## Native comparisons

I inspected [all 37 registered cases](fixed-run.json) against General28, Directional, Fast, Quality and fitted Quality 2. The Gentle28 replay used CUDA FP16 with 512 px tiles, 128 px overlap, batch two and embedded lens data. [Review bindings](review.json) identify each policy, including Quality 2 on CPU. Coordinates, noise conditioning and display exposure match within each row. The separate Leica, Sony and GFX50R gallery is unchanged.

### Ochanomizu fences

On [DSCF3879 at +2 EV](platform-comparison.png) the sky stays even and the beam and cables remain distinct. Fine braces and shaded leaves soften. The chain links merge near the bottom and a green speck remains. Quality separates more of those diamonds.

On [DSCF3842 at +4 EV](cab-comparison.png) the right mesh shows more diagonal structure than Fast. Crossings still disappear left of the post, especially near the top. The station fit brings out some strands along with patchy green and purple color. A blue point remains even though the [four speck checks](shadow-specks/cab-specks.json) flagged zero components. The ISO 100 DSCF3880 and DSCF3835 photographs and [both cab JPEGs](cab.png) are qualitative references. Aperture, exposure time and moving subjects differ.

[Coherent contrast](cab-contrast.json) in each wire direction is expressed as a percentage of the independent reference. The 160 px left and right crops begin at (806, 6489) and (1026, 6449). Right contrast improves under both profiles, while nominal left contrast drops.

| Profile and region | General28 | Gentle28 |
| --- | ---: | ---: |
| ISO 6400 left | 14.68 / 16.15 | 14.38 / 15.64 |
| ISO 6400 right | 33.70 / 31.59 | 34.87 / 33.85 |
| Station fit left | 18.29 / 19.18 | 18.59 / 20.46 |
| Station fit right | 34.39 / 33.58 | 34.51 / 34.14 |

Across [96 simulated crossings](crossing-leakage.json), RMS response 48–96 px from an edit fell from 1.022 to 0.961 DN16. Directional measured 3.348.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) retains distinct white tips with less red and cyan fringing than Fast. Fine lettering remains softer than in the camera JPEG. With [embedded calibration](embedded-plaque/plaque-profiles.json), median central width and RGB midpoint spread increase from 2.516 / 0.087 px to 2.605 / 0.144 px against General28. Worst bright overshoot across five rows falls from 4.23% to 3.85%.

With the [fixed calibrated field](calibrated-plaque.png), the central width grows from 2.436 to 2.470 px and spread from 0.052 to 0.066 px. [Row 60](calibrated-star-row.png) peaks at 1.42%, but the second red edge on row 62 reaches 7.20% versus 6.86% for General28. Directional has wider edges (2.680 px) and a smaller worst peak (5.44%).

### Guangzhou IFC and exact targets

At +4 EV the faint helipad arcs are clearer than in Fast and harder to follow at ISO 2500 than 700. The camera JPEG is much darker. Some blue fringes persist around the tower lights. I saw no obvious wide halo, grid seam or organized swirls across the four sky regions at ISO 700, 1600 or 2500. Changing tile placement gave up to [15.40 DN16 RMS on the helipad](grid.json) and [0.94 in open sky](open-sky-grid.json).

On the [exact targets](exact-comparison.png), both 28-block models keep bark fissures and timber edges. Wispy hairs merge along the silhouette. Small Almaty roof spokes fade and Handorf brick courses lose definition. See the [registry](../../../configs/fixed-qualitative.json) for coordinates and exposures.

The two 100% examples below show noisy Malvar, Quality with geometric CA, Gentle28 (labeled “Unified GAT” by the renderer) and exact GT. The [triplet receipt](triplets.json) binds the third column to the EMA above. All columns share the same white balance, matrix and sRGB transfer.

The targets integrate held-out photographs over the simulated sensor.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## 102 MP export

On GB10, the [384/32 TensorRT FP16 engine](local32-engine.json) used 850 tiles per image. With optical CUDA Graph replay, two exports per scene averaged [29.385 s for the cab](local32-graph-cab.json) and [29.412 s for the platform](local32-graph-platform.json) including CLI startup and exit. The inner times were 28.856 and 28.885 s. Without replay the CLI averaged [32.289 s](local32-cab.json) and [32.117 s](local32-platform.json). All four files per scene had identical RGB16 TIFF hashes.

The two graph averages beat the 30 s target in this session. General28 took 31.19 and 31.17 s, but the Quality controls also fell from 32.68 and 32.58 s to 31.25 and 31.24 s. The sessions do not isolate a speed effect of training. The [context probes](context.json) cover tile offsets and lamp transfer. The 37-case review above covers 512/128 only. Image quality at the timed layout still needs separate validation.
