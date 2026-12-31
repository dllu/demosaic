# Gentle28 at 6,000 updates

December 31, 2026. Best seven-condition photo and unseen-camera means of the 28-block snapshots. The photo interval against 12k includes zero. All five unseen scenes favor this earlier EMA. All three numerical panels and [native inspection](review.json) are complete. Keep [Quality 2](../../current-model.md) for general use.

## Training and evaluation

Experiment `native-nafnet-gentle28-006000` starts from [Directional 24k](../native-nafnet-directional-024000/report.md). This is an intermediate EMA from the [12k schedule](../native-nafnet-gentle28-012000/report.md). The 28-block student uses five scales. All updates through this snapshot used 256 px crops. Training continued to 12k. The peak learning rate was 0.00003. Training used batches of 24, 96/32 channel pooling, sensor conditioning, a Bayer loss and teacher distillation. The 1,984 corpus v2 photo updates are mixed with measured pairs, camera-linear data, PixelShift, repeated reads, flats, wires and optical simulations.

[Frozen source](training-source.tar.xz) · [Training log](updates.jsonl.gz) · [EMA identity](checkpoint.json) · [PSNR history](../../performance-history.md)

The 6,000-update EMA used 144,000 examples in 4.51 active training hours. The separate primary evaluation took 12.7 minutes. Checkpoint SHA256 `3e133a3a838bcfeb3119b0b050cbea4d26f1790d14a54d409af9644756776999`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.386 | +0.139 [+0.117, +0.160] | 344/427 | -0.159 |
| Known cameras | 54.165 | -0.172 [-0.558, +0.162] | 2/4 | +0.440 |
| Unseen cameras | 53.934 | -0.044 [-0.215, +0.126] | 3/5 | +0.294 |

The five ordinary-noise conditions average -0.049 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.911 |
| iso100-prior | +0.258 |
| iso1600-prior | +0.020 |
| iso12800-prior | -0.196 |
| shadows | -0.218 |
| highlights | +0.302 |
| legacy-noise | -0.106 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

The [comparison with Gentle28 12k](../nafnet-refinement/gentle28-curve.json) matches inputs by hash. The full-panel change was +0.0068 dB with a paired 95% interval of [-0.0020, +0.0139] and 308/427 wins. The five ordinary conditions reached 37.3961 dB (+0.0017, 281/427 wins). These are CUDA IEEE FP32 results with zero lens prior. The fitted Quality 2 policy lacks a matched broad-panel score.

High-noise [repeat SNR](confirm-snr.json) trails Quality by 1.24 dB on 512 sources. On 96 flat surfaces high-pass green and chroma RMS measure 10.00 and 10.84 DN16 against Quality’s 3.91 and 3.75.

## Native comparisons

I inspected [all 37 cases](fixed-run.json) at 100% against Directional and the public modes, including fitted Quality 2 on CPU. This EMA used embedded lens data, CUDA FP16, 512 px tiles, 128 px overlap and batch two. See the [shared review](../nafnet-refinement/report.md#native-comparisons) for matched checkpoints. The separate Leica, Sony and GFX50R panel is unchanged.

### Ochanomizu fences

[DSCF3879 at +2 EV](../nafnet-refinement/platform-comparison.png) keeps the sky smooth and beam visible. Diagonal braces and shaded leaves soften. Lower fence diamonds merge near a green speck. In [DSCF3842 at +4 EV](../nafnet-refinement/cab-comparison.png) the left mesh has broken crossings, patchy color and a blue point under both profiles. Distant leakage is lowest among the six snapshots, but nominal left contrast is weak. The right pattern is clearer below the horizontal strand. The [four speck checks](shadow-specks/cab-specks.json) flagged zero components.

[Coherent contrast](cab-contrast.json) is given as a percentage of the independent reference in two wire directions. The 160 px left and right crops start at (806, 6489) and (1026, 6449). Both [camera JPEGs](cab.png) and the ISO 100 DSCF3835 and DSCF3880 photographs are qualitative references. Aperture, exposure time and moving subjects differ.

| Noise profile | Left | Right |
| --- | ---: | ---: |
| ISO 6400 | 14.04 / 16.21 | 34.49 / 35.54 |
| Station fit | 18.02 / 20.41 | 33.85 / 34.69 |

On [synthetic crossings](crossing-leakage.json) the RMS response 48–96 px from an edit was 0.785 DN16. Directional measured 3.348.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) has less red and cyan separation than Fast, but small lettering remains less distinct than the JPEG. With the [embedded lens data](embedded-plaque/plaque-profiles.json), median central star width and RGB midpoint spread were 2.625 and 0.155 px. Worst bright overshoot across five rows was 4.05%. With the [fixed calibrated field](calibrated-plaque.png) width and spread measured 2.513 and 0.081 px. Worst overshoot reached 6.68% on row 62 versus 5.44% for Directional. The [central row](calibrated-star-row.png) alone understates ringing.

### Guangzhou IFC and exact targets

At +4 EV the helipad arcs are easier to trace than in the dark JPEG. They fade as conditioning increases from ISO 700 to 1600 and 2500. The tower lights have blue rims. I saw no clear broad halo, grid seam or repeating swirl in the four sky regions. Varying tile placement changed the [helipad](grid.json) by up to 15.45 DN16 RMS and [open sky](open-sky-grid.json) by 0.95.

The [exact targets](../nafnet-refinement/exact-comparison.png) retain bark furrows and timber edges. Individual hairs merge at the outer boundary, small Almaty spokes fade and Handorf brick courses lose separation. The [triplet receipt](triplets.json) binds the third column below, labeled “Unified GAT”, to this EMA. The other columns show noisy Malvar, Quality with geometric CA and exact integrated GT at the same scale and display transform.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

No separate CLI timing was taken for this intermediate EMA. [Deployment tests](../nafnet-refinement/report.md#deployment-tests-first) identify their own weights.
