# Anchor28 at 12,000 updates

January 1, 2027. Training, the three numerical panels and [native inspection](review.json) are complete. Keeping teacher supervision on ordinary photos recovered most of General28’s late photo loss. The camera scores remain below General28 at 6k, and dark-area noise and mesh gaps persist. Keep [Quality 2](../../current-model.md) for general use.

## Training and evaluation

Experiment `native-nafnet-anchor28-012000` and [General28](../native-nafnet-general28-012000/report.md) start independently from [Directional 24k](../native-nafnet-directional-024000/report.md). Both use 28 blocks, 96/32 channel pooling, sensor conditioning, a training-only Bayer loss and peak learning rate 0.00006. Teacher weights begin to fade at 4k. Only Anchor28 keeps half the original output and feature supervision on photo batches after 6k. Other non-optical batches finish fading at 8k. Optical batches have zero teacher weight.

Training used 24 examples per update, 256 px crops through 10k and 320 px thereafter. The 3,944 corpus v2 photo updates were mixed with measured pairs, camera-linear data, PixelShift, repeat reads, flats, synthetic strands and optical simulations.

[Frozen source](training-source.tar.xz) · [Training log](updates.jsonl.gz) · [EMA identity](checkpoint.json) · [PSNR history](../../performance-history.md)

The 12,000-update EMA used 288,000 examples in 9.51 active training hours. The separate primary evaluation took 13.4 minutes. Checkpoint SHA256 `6c9bb6555bb5b1cd9da8e0d5f230bdef7d78a9e32aede815d2b741af7f0ba649`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.377 | +0.130 [+0.107, +0.151] | 339/427 | -0.168 |
| Known cameras | 54.037 | -0.300 [-0.783, +0.091] | 2/4 | +0.312 |
| Unseen cameras | 53.746 | -0.232 [-0.483, +0.018] | 2/5 | +0.106 |

The five ordinary-noise conditions average -0.047 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.877 |
| iso100-prior | +0.257 |
| iso1600-prior | +0.020 |
| iso12800-prior | -0.192 |
| shadows | -0.215 |
| highlights | +0.268 |
| legacy-noise | -0.107 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

### Does continued teacher supervision help?

The [matched comparison](../nafnet-refinement/anchor28-vs-general28.json) pairs inputs by hash, then compares source or camera-scene means. These panels use CUDA IEEE FP32 with zero lens prior. The fitted Quality 2 policy has no matched broad-panel score.

| Panel | General28 12k | Anchor28 12k | Δ dB and paired 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: |
| All seven | 37.3648 | 37.3772 | +0.0124 [+0.0091, +0.0156] | 374/427 |
| Ordinary noise | 37.3877 | 37.3972 | +0.0095 [+0.0074, +0.0116] | 385/427 |
| Known | 54.0039 | 54.0372 | +0.0333 [−0.0005, +0.0671] | 3/4 |
| Unseen | 53.7506 | 53.7458 | −0.0049 [−0.0536, +0.0367] | 3/5 |

[General28 at 6k](../native-nafnet-general28-006000/report.md) reached 37.3799 on all seven conditions and 37.3992 on ordinary photos. Anchor28 recovered about 82% of the 6k to 12k loss in both means, qualifying this change under the [combination rule](../nafnet-refinement/report.md#conditional-training). It still trails the earlier General28 EMA by 0.142 dB known and 0.156 unseen. The intervals above measure source variation within these runs. Training seeds were not replicated.

ISO 12800 gained 0.0054 dB and shadows 0.0051 dB against General28 at 12k. High-noise [repeat SNR](confirm-snr.json) trails Quality by 1.309 dB, essentially identical to General28. Only 8/512 source means improved on Quality. [Repeat variance](repeat-bins.json) exceeds Quality by 18% on dark flat pixels and 29% on dim flat pixels. On 96 flat targets the high-pass green and chroma RMS are 10.46 / 10.55 DN16 versus 10.40 / 10.70 for General28 and 3.91 / 3.75 for Quality.

## Native comparisons

I inspected [all 37 registered cases](fixed-run.json) at native scale against General28, Directional and the public modes. Anchor28 used CUDA FP16, 512 px tiles, 128 px overlap, batch two and embedded lens data. [Review bindings](review.json) record the matching settings, including fitted Quality 2 on CPU. The separate Leica, Sony and GFX50R panel is unchanged.

### Ochanomizu fences

On [DSCF3879 at +2 EV](platform-comparison.png) the sky stays smooth. The beam and horizontal cables are distinct, but the thin truss braces soften and shaded leaves merge. Quality separates lower fence diamonds better. A green point remains by the rail.

On [DSCF3842 at +4 EV](cab-comparison.png) more right-hand mesh is visible than in Fast. The upper left crossings still break up near the post and patchy color is visible under the station fit. A blue point persists even though the [four speck checks](shadow-specks/cab-specks.json) flagged zero components. The ISO 100 DSCF3835 and DSCF3880 photographs and [both cab JPEGs](cab.png) are qualitative references. Aperture, exposure time and moving subjects differ.

[Contrast as a percentage of the independent reference](cab-contrast.json) uses both wire directions. The left and right 160 px crops begin at (806, 6489) and (1026, 6449). Both nominal left values fall. All four station-fit readings rise slightly.

| Profile and region | General28 12k | Anchor28 12k |
| --- | ---: | ---: |
| ISO 6400 left | 14.68 / 16.15 | 14.53 / 15.16 |
| ISO 6400 right | 33.70 / 31.59 | 34.89 / 30.51 |
| Station fit left | 18.29 / 19.18 | 19.07 / 19.69 |
| Station fit right | 34.39 / 33.58 | 35.21 / 33.68 |

Across [96 simulated crossings](crossing-leakage.json) the RMS response 48–96 px from an edit was 1.018 DN16 versus 1.022 for General28 and 3.348 for Directional.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) retains pointed tips with less red and cyan fringing than Fast. Small lettering remains softer than in the JPEG. The [embedded calibration](embedded-plaque/plaque-profiles.json) gives a median central width of 2.536 px, RGB midpoint spread of 0.087 px and worst bright overshoot of 4.27%.

With the [fixed calibrated field](calibrated-plaque.png), width and spread are 2.439 and 0.050 px versus 2.436 and 0.052 for General28. [Row 60](calibrated-star-row.png) peaks at 1.31%, while row 62 reaches 7.05% versus 6.86% for General28. Directional has wider transitions at 2.680 px with lower worst overshoot of 5.44%.

### Guangzhou IFC and exact targets

At +4 EV, the outer helipad arcs fade as conditioning rises from ISO 700 through 1600 to 2500. The camera JPEG is darker. Blue rims persist on the tower lights. I saw no broad halo, grid seam or organized swirl across the four sky regions. Varying tile placement gave up to [14.42 DN16 RMS on the helipad](grid.json) and [0.93 in open sky](open-sky-grid.json).

On the [exact targets](exact-comparison.png), bark cracks and timber edges remain clear. Wispy hairs merge at the silhouette, Almaty roof spokes fade and Handorf brick courses become uneven. The [triplet receipt](triplets.json) binds the third column below, labeled “Unified GAT”, to this EMA. All columns share white balance, matrix and sRGB transfer.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## 102 MP export

On GB10, the [384/32 TensorRT FP16 engine](local32-engine.json) used 850 tiles and optical CUDA Graph replay. Two CLI exports per scene averaged [29.29 s for the cab](local32-graph-cab.json) and [29.53 s for the platform](local32-graph-platform.json). Inner times were 28.77 and 29.00 s. Quality control times including CLI overhead were 31.03 and 31.15 s. All four Anchor28 CLI exports beat 30 s in this session.

Without replay the CLI averaged [31.57 s](local32-cab.json) and [31.41 s](local32-platform.json). TIFF hashes matched within each scene across both paths. Control speeds have varied across sessions. These timings do not establish that changing the training loss increased speed. The [context checks](context.json) are separate from the 512/128 native review above. The timed layout lacks its own full native inspection.
