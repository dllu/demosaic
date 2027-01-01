# Pairs28 at 12,000 updates

January 1, 2027. Training, the three numerical panels and both 37-case replays are complete. Pairs28 reduces distant responses to edited wires, but all eight measured Ochanomizu contrasts fall versus General28. Neither timed scene meets 30 seconds. Keep [Quality 2](../../current-model.md) for general use.

## Training and evaluation

Experiment `native-nafnet-pairs28-012000` and [General28](../native-nafnet-general28-012000/report.md) independently start from [Directional 24k](../native-nafnet-directional-024000/report.md). The 28-block student uses 96/32 channel pooling, the same peak learning rate of 0.00006 and 24 examples per update. Crops grow from 256 to 320 px after 10k. The mixture includes 94,656 corpus-v2 photo examples plus optical simulations, measured pairs, PixelShift, camera-linear data, repeated reads, strands and flats. The change on strand batches pairs two states of a background with two independent reads each. Noise is coupled between states. The loss adds within-state repeat risk at weight 0.12. This also reduces the number of independent backgrounds.

[Frozen source](training-source.tar.xz) · [Training log](updates.jsonl.gz) · [EMA identity](checkpoint.json) · [PSNR history](../../performance-history.md)

The 12,000-update EMA used 288,000 examples in 9.01 active training hours. The separate primary evaluation took 14.3 minutes. Checkpoint SHA256 `a18e61887bc5472f3a958576200d0c8f6fc67e24b285b0b50a55a71dd1d3f3da`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.363 | +0.116 [+0.091, +0.138] | 331/427 | -0.182 |
| Known cameras | 54.036 | -0.301 [-0.768, +0.095] | 2/4 | +0.311 |
| Unseen cameras | 53.764 | -0.214 [-0.434, +0.006] | 2/5 | +0.125 |

The five ordinary-noise conditions average -0.058 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.854 |
| iso100-prior | +0.238 |
| iso1600-prior | +0.005 |
| iso12800-prior | -0.196 |
| shadows | -0.218 |
| highlights | +0.246 |
| legacy-noise | -0.118 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

### Matched 12k comparison

The [paired photo and camera observations](../nafnet-refinement/pairs28-vs-general28.json) use CUDA IEEE FP32 with zero lens prior. The fitted Quality 2 policy has no matched full-panel score. The intervals resample sources or camera scenes. They omit training-seed variation.

| Panel | General28 | Pairs28 | Change and paired 95% interval (dB) | Wins |
| --- | ---: | ---: | ---: | ---: |
| Seven conditions | 37.3648 | 37.3632 | −0.0016 [−0.0074, +0.0025] | 239/427 |
| Ordinary noise | 37.3877 | 37.3868 | −0.0009 [−0.0076, +0.0031] | 244/427 |
| Known cameras | 54.0039 | 54.0365 | +0.0325 [+0.0031, +0.0648] | 3/4 |
| Unseen cameras | 53.7506 | 53.7642 | +0.0136 [−0.0067, +0.0307] | 4/5 |

At high noise, [repeat SNR](confirm-snr.json) gains 0.043 dB against General28 and trails Quality by 1.266 dB. Only 9/512 source means beat Quality. [Random variance](repeat-bins.json) exceeds Quality by 13% on dark flat pixels and 24% on dim flat pixels. Flat high-pass green and chroma RMS are 10.26 and 10.57 DN16 versus General28’s 10.40 and 10.70 and Quality’s 3.91 and 3.75.

## Native comparisons

I inspected all 37 registered cases at both [96/32](fixed-run.json) and [128/32](../nafnet-refinement/nafnet-pairs28-012000/pool128/fixed-run.json) channel pooling. Both use the same EMA, CUDA FP16, batch two, 512 px tiles with 128 px overlap and the automatic lens prior using embedded data where available. [Review bindings](review.json) identify the controls including the fitted Quality 2 CPU replay. Across [37 pairs](../nafnet-refinement/nafnet-pairs28-012000/pool128/vs-96.json) the median linear change is 2.17 DN16 RMS and median display change 0.28 code RMS. The largest linear difference occurs on the ISO 2500 helipad. The wider pool is an inference diagnostic. The broad panels, leakage and timings use the original pool. The Leica, Sony and GFX50R gallery is unchanged.

### Ochanomizu fences

[DSCF3879 at +2 EV](platform-comparison.png) has a smooth overcast sky with no conspicuous blotches. The main beam and cables separate, while the small truss openings and shaded leaf edges soften. A green point remains near the lower chain links. Quality preserves more consistent diamonds there. The ISO 100 DSCF3880 frame differs in aperture and exposure.

On [DSCF3842 at +4 EV](cab-comparison.png), the right lattice remains more visible than in Quality. The upper left crossings disappear near the post. A blue point survives on the left despite zero flagged specks, and the station fit shows patches of color. Wider pooling trades right contrast for left without visibly repairing the missing crossings. The two [camera JPEGs](cab.png) and the independent ISO 100 DSCF3835 frame are qualitative references. Aperture, exposure time and moving subjects differ.

[Coherent contrast](../nafnet-refinement/nafnet-pairs28-012000/pool128/cab-contrast.json) is reported as a percentage of the ISO 100 reference in both wire directions. The left and right 160 px crops begin at (806, 6489) and (1026, 6449). [General28 controls](../native-nafnet-general28-012000/cab-contrast.json)

| Profile and region | General28 | Pairs28 | Pairs28 wider pool |
| --- | ---: | ---: | ---: |
| ISO 6400 left | 14.68 / 16.15 | 14.12 / 15.39 | 15.08 / 16.57 |
| ISO 6400 right | 33.70 / 31.59 | 32.34 / 29.94 | 31.53 / 28.82 |
| Station fit left | 18.29 / 19.18 | 17.12 / 18.84 | 17.82 / 19.76 |
| Station fit right | 34.39 / 33.58 | 32.53 / 33.04 | 31.56 / 32.48 |

Across [96 simulated crossings](crossing-leakage.json), RMS response 48–96 px from the edited segment fell from [1.022](../native-nafnet-general28-012000/crossing-leakage.json) to 0.896 DN16, a 12.3% reduction. Signed transfer on the intact wire also fell from 0.519 to 0.512. Mean cab contrast fell from 25.19% to 24.16%. This change fails both contrast criteria for the combination trial.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) shows cleaner star outlines than Quality and legible numerals. Small shield lettering remains softer than in the camera JPEG. [Embedded profiles](embedded-plaque/plaque-profiles.json) give 2.503 px median width, 0.097 px RGB midpoint spread and 3.73% worst overshoot.

The separate [frozen calibration](calibrated-plaque.png) gives width 2.408 px and spread 0.052 px, versus General28 at 2.436 and 0.052. [Central overshoot](calibrated-star-row.png) is 1.04% but [row 62](calibrated-plaque.json) still reaches 6.55%, down from 6.86%. Directional has wider transitions at 2.680 px and a lower worst peak of 5.44%.

### Guangzhou IFC and exact targets

DSCF5964 at +4 EV retains faint outer helipad arcs at ISO 700 that fade toward 1600 and 2500. The camera JPEG is darker. Tiny blue-white lights remain at the tower edge. I saw faint texture in the ISO 700 sky, no organized swirls in the four open-sky areas and no conspicuous broad halo or grid seam at either pooling width. With the trained pooling, moving the tile grid gave up to [14.31 DN16 RMS at the helipad](grid.json) and [0.95 in open sky](open-sky-grid.json).

On the [exact targets](exact-comparison.png), bark fissures and the dark Handorf beams survive. Fine fur merges along the silhouette, Almaty roof spokes fade and brick courses ripple. The [triplet receipt](triplets.json) identifies the third column below, labeled “Unified GAT”, as Pairs28. The columns share white balance, matrix and sRGB transfer.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## 102 MP export

The GB10 [384/32 TensorRT FP16 engine](local32-engine.json) with optical CUDA Graph replay averaged [32.43 s on the cab](local32-graph-cab.json) and [31.16 s on the platform](local32-graph-platform.json) over two CLI exports each. Inner times averaged 31.72 and 30.58 s. All four CLI exports exceeded 30 seconds. Interleaved controls for Quality averaged 33.58 and 32.53 s.

Without graph replay the CLI averaged [35.94 s](local32-cab.json) and [34.98 s](local32-platform.json). The TIFF hashes match across both paths within each scene. Control times vary between sessions, so these runs provide little evidence of a speed difference caused by the training loss. The [engine context checks](context.json) are separate from the 512/128 review. The timed layout still needs its own native inspection.
