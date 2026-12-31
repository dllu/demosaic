# General4 at 12,000 updates

December 31, 2026. Four scales save parameters but lose 0.501 dB against the five-scale teacher. Only one of 427 source means beats Generalbase over seven conditions. The platform CLI export exceeds 30 seconds. All three numerical panels and [native inspection](review.json) are complete. Keep [Quality 2](../../current-model.md) for general use.

## Training and evaluation

Experiment `native-nafnet-general4-012000` starts from [Directional 24k](../native-nafnet-directional-024000/report.md). The [four-scale trial](../nafnet-depth/report.md) uses 10.97M inference parameters with quarter-resolution feature distillation. It uses 256 px crops through 10k and 320 px for the final 2k. The peak learning rate was 0.00006. Training used batches of 24, 96/32 channel pooling, sensor conditioning, a Bayer loss and teacher distillation. The 3,944 corpus v2 photo updates are mixed with measured pairs, camera-linear data, PixelShift, repeated reads, flats, wires and optical simulations.

[Frozen source](training-source.tar.xz) · [Training log](updates.jsonl.gz) · [EMA identity](checkpoint.json) · [PSNR history](../../performance-history.md)

The 12,000-update EMA used 288,000 examples in 8.36 active training hours. The separate primary evaluation took 18.0 minutes. Checkpoint SHA256 `1b3411bff0c0805031cea0371bf3a34868c099ca0fd745f1b7a7fa95bc16378a`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.044 | -0.204 [-0.229, -0.181] | 60/427 | -0.501 |
| Known cameras | 54.034 | -0.303 [-0.628, +0.039] | 1/4 | +0.309 |
| Unseen cameras | 53.712 | -0.266 [-0.802, +0.318] | 2/5 | +0.073 |

The five ordinary-noise conditions average -0.331 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.399 |
| iso100-prior | -0.126 |
| iso1600-prior | -0.270 |
| iso12800-prior | -0.435 |
| shadows | -0.467 |
| highlights | -0.168 |
| legacy-noise | -0.357 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

The [comparison with Generalbase](paired-generalbase.json) matches inputs by hash. The full-panel change was -0.2835 dB with a paired 95% interval of [-0.2976, -0.2704] and 1/427 wins. The five ordinary conditions reached 37.1136 dB (-0.2442, 2/427 wins). These are CUDA IEEE FP32 results with zero lens prior. The fitted Quality 2 policy lacks a matched broad-panel score.

High-noise [repeat SNR](confirm-snr.json) trails Quality by 1.70 dB on 512 sources. On 96 flat surfaces high-pass green and chroma RMS measure 13.13 and 14.27 DN16 against Quality’s 3.91 and 3.75.

## Native comparisons

I inspected [all 37 cases](fixed-run.json) at 100% against Directional and the public modes, including fitted Quality 2 on CPU. This EMA used embedded lens data, CUDA FP16, 512 px tiles, 128 px overlap and batch two. See the [shared review](../nafnet-refinement/report.md#native-comparisons) for matched checkpoints. The separate Leica, Sony and GFX50R panel is unchanged.

### Ochanomizu fences

[DSCF3879 at +2 EV](../nafnet-refinement/platform-comparison.png) keeps the sky smooth and beam visible. Diagonal braces and shaded leaves soften. Lower fence diamonds merge near a green speck. In [DSCF3842 at +4 EV](../nafnet-refinement/cab-comparison.png) the left mesh has broken crossings, patchy color and a blue point under both profiles. The right lattice looks streakier and less regular than in Generalbase and the 28-block models. Muted crossings accompany the low distant leakage, so that number alone overstates the benefit. The [four speck checks](shadow-specks/cab-specks.json) flagged zero components.

[Coherent contrast](cab-contrast.json) is given as a percentage of the independent reference in two wire directions. The 160 px left and right crops start at (806, 6489) and (1026, 6449). Both [camera JPEGs](cab.png) and the ISO 100 DSCF3835 and DSCF3880 photographs are qualitative references. Aperture, exposure time and moving subjects differ.

| Noise profile | Left | Right |
| --- | ---: | ---: |
| ISO 6400 | 12.09 / 13.37 | 26.33 / 28.26 |
| Station fit | 15.04 / 16.31 | 27.87 / 32.51 |

On [synthetic crossings](crossing-leakage.json) the RMS response 48–96 px from an edit was 0.526 DN16. Directional measured 3.348.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) has less red and cyan separation than Fast, but small lettering remains less distinct than the JPEG. With the [embedded lens data](embedded-plaque/plaque-profiles.json), median central star width and RGB midpoint spread were 2.580 and 0.101 px. Worst bright overshoot across five rows was 7.32%. With the [fixed calibrated field](calibrated-plaque.png) width and spread measured 2.612 and 0.052 px. Worst overshoot reached 7.26% on row 62 versus 5.44% for Directional. The [central row](calibrated-star-row.png) alone understates ringing.

### Guangzhou IFC and exact targets

At +4 EV the helipad arcs are easier to trace than in the dark JPEG. They fade as conditioning increases from ISO 700 to 1600 and 2500. The tower lights have blue rims. I saw no clear broad halo, grid seam or repeating swirl in the four sky regions. Varying tile placement changed the [helipad](grid.json) by up to 14.73 DN16 RMS and [open sky](open-sky-grid.json) by 0.52.

The [exact targets](../nafnet-refinement/exact-comparison.png) retain bark furrows and timber edges. Individual hairs merge at the outer boundary, small Almaty spokes fade and Handorf brick courses lose separation. The [triplet receipt](triplets.json) binds the third column below, labeled “Unified GAT”, to this EMA. The other columns show noisy Malvar, Quality with geometric CA and exact integrated GT at the same scale and display transform.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## 102 MP exports

With the [TensorRT FP16 engine](local32-engine.json) at 384/32 and optical CUDA Graph replay on GB10, two CLI exports per scene averaged [29.30 s for the cab](local32-graph-cab.json) and [31.35 s for the platform](local32-graph-platform.json). Inner times were 28.75 and 30.77 s. Each scene’s TIFF hashes matched between graph and eager execution. The Quality controls averaged 32.82 and 34.56 s. Session load varied. The 512/128 visual review does not establish quality at the timed layout.
