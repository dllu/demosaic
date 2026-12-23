# NAFNet directional optical correction at 24k

Experiment `native-nafnet-directional-024000`. Reviewed December 22, 2026.

The 24,000-update EMA used 384,000 examples in 2.92 active training hours. The separate primary evaluation took 16.1 minutes. Checkpoint SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-detail` at 72,000 updates, SHA256 `feecb263be1092ca8764f5dbb2b5907f459c8c0ad3daece52503be6bfe6b21e8`.

The run froze [Detail 72k](../native-nafnet-detail-072000/report.md) and trained the two optical heads on paired sharp and blurred observations from the 117,213-photo corpus-v2 split. The [recipe](../../nafnet-detail.md#local-run) varies blur direction, pupil shape and color offsets and penalizes excess edge excursions. [Checkpoint](checkpoint.json) · [Frozen source](training-source.tar.xz)

**The useful change is in calibrated optics.** The three primary panels supply zero lens shift and blur. All 12,118 scored photo and camera observations match the parent on their respective PSNR metrics. Relative to the original Stage 2 the model keeps the detail pass’s small photo gains and its measured-camera losses. The [calibrated sharp-target test](optical.json) on 128 additional simulated photos rises from 34.661 to 34.852 dB linear PSNR. On 48 procedural targets it rises from 53.945 to 54.014 dB. These use supplied optics and separate targets.

## Matched numerical panels

The primary evaluation uses one exposure, zero lens prior and CUDA IEEE FP32. The comparison reference is the original Quality. The corrected Quality 2 policy has a [separate visual review](../quality2-preview/report.md) and no full-panel measurement. [PSNR history](../../performance-history.md)

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-detail-072000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.545 | +0.297 [+0.278, +0.318] | 416/427 | +0.000 |
| Known cameras | 53.725 | -0.612 [-1.316, -0.014] | 1/4 | +0.000 |
| Unseen cameras | 53.640 | -0.339 [-0.649, -0.029] | 2/5 | +0.000 |

The five ordinary-noise conditions average +0.088 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +1.147 |
| iso100-prior | +0.448 |
| iso1600-prior | +0.168 |
| iso12800-prior | -0.078 |
| shadows | -0.116 |
| highlights | +0.493 |
| legacy-noise | +0.020 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

## Native comparisons

Training, all three numerical panels and visual inspection of all 37 registered cases are complete. The [fixed replay](fixed-run.json) uses CUDA FP16, 512 px tiles, 128 px overlap, batch two and embedded lens data where available. The refined plaque uses a separate frozen full-frame calibration. The older [six-model gallery](../../comparisons/unified-stage2/README.md) identifies the original release controls.

### Union Pacific plaque

On the [refined replay](calibrated-plaque.png) of DSCF3689 at +2 EV, the star edges and date separate slightly better. Small shield lettering remains soft against the differently processed JPEG. With embedded calibration there are still colored outlines along the white border. The independent [Quality 2 fit](../quality2-preview/report.md#color-alignment) also suppresses those outlines. This comparison needs a consistent lens field to isolate training.

| Same refined field, six star edges on row 60 | Width (px) | RGB midpoint spread (px) | Bright overshoot | Worst of rows 58–62 |
| --- | ---: | ---: | ---: | ---: |
| [Stage 2](../native-nafnet-corpus-v2-optics-024000/calibrated-plaque.json) | 2.84 | 0.083 | 2.19% | 5.77% |
| [Detail 72k](../native-nafnet-detail-072000/calibrated-plaque.json) | 2.86 | 0.089 | 2.36% | 5.29% |
| [Directional 24k](calibrated-plaque.json) | 2.68 | 0.064 | 2.09% | 5.44% |

Width measures the median 10–90% transition in linear RGB. The worst adjacent row still exceeds the 1% goal. With the [embedded profile](embedded-plaque/plaque-profiles.json) alone, spread is 0.393 px versus 0.480 px for Detail. [Star profiles](calibrated-star-row.png)

### Native review

![Native cab fence at two noise settings, including Quality 2, Stage 2 and both new checkpoints](cab-comparison.png)

The 160×160 left and right crops start at (806, 6489) and (1026, 6449) on DSCF3842. RAW display is +4 EV. The first two rows use nominal ISO 6400, the last two the station fit. The [original Quality](../../current-model.md#checkpoints) and [Quality 2](../quality2-preview/review.json) columns use their own registered policies. Quality 2 uses CPU FP32 and a validated lens fit. Stage 2, Detail and Directional share CUDA FP16 and embedded calibration. [Profiles and coordinates](fixed-run.json) · [Reference hashes and both camera JPEGs](fixed.json) · [JPEG board](cab.png)

| Directional contrast relative to DSCF3835, two wire directions | [Stage 2](../native-nafnet-corpus-v2-optics-024000/cab-contrast.json) | [Detail](../native-nafnet-detail-072000/cab-contrast.json) | [Directional](cab-contrast.json) |
| --- | ---: | ---: | ---: |
| ISO 6400 left | 17.9 / 21.6% | 18.9 / 24.7% | 18.6 / 24.6% |
| ISO 6400 right | 31.1 / 31.4% | 33.3 / 37.2% | 32.9 / 36.9% |
| Station left | 19.4 / 22.9% | 23.4 / 27.1% | 23.0 / 26.9% |
| Station right | 29.0 / 30.9% | 32.7 / 37.5% | 32.3 / 37.1% |

The right-hand lattice is stronger than Stage 2 and remains slightly weaker than Detail. The left-hand wires still break up and isolated bright and colored points survive. Both new checkpoints match Quality 2’s zero flagged dark specks on these cases. The [gap test](crossing-leakage.json) retains the parent’s increased distant response of 3.35 DN16 RMS at 48–96 px.

The [platform fence](platform.png) retains broad diamonds with uneven crossings against the independent DSCF3880 view. The sky stays smooth. Leaves and diagonal truss detail still merge. On the [exact observations](exact-targets.png) the two new models have identical displayed PSNR. Bark cracks are visible, but fine hairs, the Almaty roof pattern and Handorf mortar remain incomplete. The optical triplets below show residual color at the dormer edges and unresolved flower seeds.

In DSCF5964 at +4 EV the helipad rim and braces are visible beside bright windows, strongest at ISO 700 and fainter at 1600 and 2500. The JPEG is darker. There is no obvious new tower halo or repeated sky swirl. The western sky has faint texture and scattered points at 700. Overlap changes from 128 to 144 and 160 give a maximum [helipad change](grid.json) of 64.50 DN16 RMS versus 0.76 in [open sky](open-sky-grid.json).

### 102 MP export

On GB10 the bounded TensorRT path took 64.55–65.33 s for an RGB16 TIFF ([cab](bounded-cab.json), [platform](bounded-platform.json)). The experimental single pass with 384 px tiles took 40.56–41.19 s ([cab](local-cab.json), [platform](local-platform.json)). Both ranges cover two runs per scene, including decode and write, excluding engine construction. The [isolated lamp test](context.json) found zero change in the far strip with either layout. Shifting the local tile origin still changes the interior by 2.38 DN16 RMS.

### Exact optical targets

The [native triplets](triplets.json) use exact integrated synthetic sensor targets. The Unified GAT column shows this endpoint. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)
