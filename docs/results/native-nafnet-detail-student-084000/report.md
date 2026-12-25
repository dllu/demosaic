# NAFNet student at 84k

Experiment `native-nafnet-detail-student-084000`. Training, all three panels and visual inspection of 37 registered cases completed December 25, 2026.

**The 18-block student met the speed target on two 102 MP photographs. Keep Quality 2 for restoration.** The student lost 1.010 dB across the seven photo conditions relative to its [Directional teacher](../native-nafnet-directional-024000/report.md) and erased fine mesh crossings. It reduced distant responses to changed wires and showed no flagged dark cab specks. The fast export and the quality checks used different inference settings.

## Training

The 84,000-update EMA used 2,016,000 examples in 47.75 active training hours. The separate primary evaluation took 9.4 minutes. Checkpoint SHA256 `b0c59f30453eef33a45afa09bfc61df3ead73abf738bb549f315f6ea9302c889`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

We retained half the residual blocks at each scale, using activation changes to select them. The [training recipe](../../nafnet-detail.md#local-run) combined supervision from the frozen Directional EMA and direct targets on 117,213 corpus-v2 photographs, 277 camera-linear caches, measured pairs, PixelShift, repeats, strands and flats. Every fourth batch used simulated optics. Training used 24 examples per step, with 256 px patches through 72k and 320 px thereafter. The [recovery](../../../diary/2026-12-24-19-12-36-student-optics-recovery.md) restored the 72k optimizer and redrew undersized optical sources. [Training segments and both frozen sources](training.json) · [EMA receipt](checkpoint.json)

## Matched numerical panels

The [primary evaluation](primary.json) used the standalone EMA, zero lens prior and CUDA IEEE FP32 across 12,118 matched observations. Quality is the original benchmark. The [preferred Quality 2 policy](../quality2-preview/report.md) has a separate native review and lacks comparable full-panel scores. [PSNR history](../../performance-history.md)


| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 36.535 | -0.712 [-0.750, -0.676] | 1/427 | -1.010 |
| Known cameras | 53.578 | -0.759 [-1.817, -0.057] | 1/4 | -0.147 |
| Unseen cameras | 53.548 | -0.430 [-0.790, -0.126] | 0/5 | -0.091 |

The five ordinary-noise conditions average 36.789 dB, down 0.655 dB from Quality and 0.744 dB from Directional. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | -0.928 |
| iso100-prior | -0.671 |
| iso1600-prior | -0.667 |
| iso12800-prior | -0.670 |
| shadows | -0.619 |
| highlights | -0.781 |
| legacy-noise | -0.650 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

With supplied optics, the separate sharp-target test improved from 34.852 to 34.994 dB linear PSNR on 128 simulated photographs. It fell from 54.014 to 53.301 dB on 48 procedural targets.

## 102 MP export

Mean seconds from GFX100S RAW through linear RGB16 TIFF on the GB10, including I/O with cached TensorRT engines. Each cell links both runs. Repeated exports of each scene under the same policy gave identical TIFF hashes.

| Tile size and overlap in pixels | Cab DSCF3842 | Platform DSCF3879 |
| --- | ---: | ---: |
| Single pass, 384 / 64 | [29.44](local-cab.json) | [29.35](local-platform.json) |
| Single pass, 1024 / 128 | [31.81](single-cab.json) | [31.21](single-platform.json) |
| Bounded, 1024 / 64 | [45.46](bounded-cab.json) | [45.42](bounded-platform.json) |

All four exports at 384 / 64 took less than 30 s, compared with 40.56–41.19 s for [Directional](../native-nafnet-directional-024000/report.md#102-mp-export). The 72k preview used 32 px overlap. Changing the tile origin by 128 px gave [interior RMS differences](context.json) of 2.55, 1.02 and 2.72 DN16 in table order. Only the 1024 px single pass responded in the distant strip of the lamp test (0.50 DN16 RMS). Full panels and native inspection at the fast export settings remain open.

## Native comparisons

We inspected all [37 registered cases](fixed-run.json) at native scale against Directional, original Stage 2, Quality 2, Quality and Fast. The student used the embedded camera profile where available, CUDA FP16, 512 px tiles, 128 px overlap and batch size two. [Quality 2](../quality2-preview/report.md) used the corrected sensor and fitted lens policy in CPU FP32. We matched the frozen observations, sensor rectangles, conditioning and display exposure across runs. [Reference and board hashes](fixed.json) · [Review record](review.json)

### Exact targets

On the [fixed exact targets](exact-targets.png), bark grooves survive at ISO 12800 and 0 EV, but the grain flattens and fine hairs blend together. At ISO 6400 and +3 EV the Almaty roofs keep their outlines while small repeating patterns disappear. The Handorf clock and dark beams remain clear, with noisy, irregular mortar. In the two [optical triplets](triplets.json) below, the student softens the seeds and loses fine tiles around the dormer. A narrow colored edge remains.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

### Ochanomizu fences

In the [DSCF3879 platform crops](platform.png) at ISO 6400 with the station fit and +2 EV, the student preserves the larger chain-link diamonds. Crossings along the bottom are uneven. Foliage merges and thin diagonal braces on the building soften. The overcast sky looks smooth apart from faint tonal variation.

The [cab comparison](cab-comparison.png) shows the two 160 × 160 crops of DSCF3842 at +4 EV, left at (806, 6489) and right at (1026, 6449). Many left openings vanish. The right lattice is easier to follow under station conditioning, but more crossings break than with Directional or Quality 2. A small bright blue point remains near the bottom of the left crop. The [dark-speck detector](shadow-specks/vs-80k.json) flagged zero in all four cases.

![Noisy cab, Quality, Quality 2, Fast, Directional, 84k student and independent ISO 100 reference](cab-comparison.png)

[Coherent contrast](cab-contrast.json) as a percentage of the independent ISO 100 mesh fell in both wire directions throughout. DSCF3835 and the platform reference DSCF3880 differ in aperture, exposure time and moving subjects. Use them and [both cab camera JPEGs](cab.png) for qualitative comparisons only.

| Cab profile and crop | Directional, two directions | Student, two directions |
| --- | ---: | ---: |
| ISO 6400 left | 18.64 / 24.56 | 7.64 / 9.70 |
| ISO 6400 right | 32.86 / 36.88 | 14.82 / 16.35 |
| Station fit left | 23.05 / 26.89 | 18.70 / 21.34 |
| Station fit right | 32.26 / 37.11 | 27.26 / 28.15 |

The [96 paired strand tests](crossing-leakage.json) help explain the tradeoff. At 48–96 px from an edit, false response fell from 3.35 DN16 RMS for Directional to 1.83 for the student. Quality reached 1.34. Intact wire transfer also fell from 0.545 to 0.455, below Quality’s 0.478.

### Union Pacific plaque

[DSCF3689 and the registered JPEG](plaque.png) at +2 EV for RAW show legible large letters and date, merged small shield lettering and thin colored rims around stars and the white border. The [embedded profile](embedded-plaque/plaque-profiles.json) leaves a 0.422 px median RGB midpoint spread versus 0.393 px for Directional. The JPEG retains its own processing.

With the [same refined field](calibrated-plaque.png), the median 10–90% transition across [six star edges](calibrated-star-row.png) at sensor row 3601 widens from 2.68 to 2.81 px and median RGB midpoint spread rises from 0.064 to 0.072 px. Maximum bright overshoot on that row improves from 2.09% to 1.82%, but the worst across rows 58–62 rises from 5.44% to 6.12%. This still exceeds the 1% goal. [Linear profiles](calibrated-plaque.json)

### Guangzhou IFC

At +4 EV on DSCF5964 the helipad rim and braces are faint even at [ISO 700](ifc-iso700.png) and weaken further at [1600](ifc-iso1600.png) and [2500](ifc-iso2500.png). Directional preserves more of the lines. The camera JPEG is darker. The four sky regions show faint mottling at 700, particularly to the west, and smooth out at higher conditioning. We saw no obvious repeating swirls or strong tower-edge halo. Changing overlap from 128 to 160 px produced a [peak helipad difference](grid.json) of 68.58 DN16 RMS at ISO 2500, versus at most [0.78 DN16 RMS in open sky](open-sky-grid.json).

The [separate Leica, Sony and GFX50R comparisons](../../cross-camera-qualitative.md) do not cover this student.
