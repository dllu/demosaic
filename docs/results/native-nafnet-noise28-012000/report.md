# Noise28 at 12,000 updates

January 1, 2027. Training, all three numerical panels and the 37-case native review are complete. **Noise28 barely changes the dark-area results.** It qualifies [Flat28](../nafnet-refinement/report.md#conditional-training) for training. Keep [Quality 2](../../current-model.md) for local use. Single-pass and narrow-overlap export measurements are still in progress.

## Training and evaluation

Experiment `native-nafnet-noise28-012000` and [General28](../native-nafnet-general28-012000/report.md) start independently from [Directional 24k](../native-nafnet-directional-024000/report.md). The 28-block student uses 96/32 channel pooling, peak learning rate 0.00006 and batches of 24. Patches grow from 256 to 320 px after 10k. The frozen corpus-v2 mix includes 94,656 photo examples, 33,936 repeated reads and 5,760 flats alongside optical simulations, strand edits, measured pairs, PixelShift and camera-linear samples. The only change from General28 is to split four-read supervision equally between the earlier loss and risk grouped by local brightness and texture. Exact flats still occupy 2% of updates.

[Frozen source](training-source.tar.xz) · [Updates](updates.jsonl.gz) · [EMA identity](checkpoint.json) · [PSNR history](../../performance-history.md)

The 12,000-update EMA used 288,000 examples in 9.28 active training hours. The separate primary evaluation took 13.6 minutes. Checkpoint SHA256 `7d555f1ac098353a21dc6f8ca545540b8c40c2aa9414685077891fccd8332c95`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.363 | +0.116 [+0.095, +0.136] | 333/427 | -0.181 |
| Known cameras | 54.015 | -0.322 [-0.792, +0.078] | 2/4 | +0.290 |
| Unseen cameras | 53.773 | -0.206 [-0.429, +0.017] | 2/5 | +0.133 |

The five ordinary-noise conditions average -0.056 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.852 |
| iso100-prior | +0.242 |
| iso1600-prior | +0.009 |
| iso12800-prior | -0.197 |
| shadows | -0.220 |
| highlights | +0.242 |
| legacy-noise | -0.115 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

### Matched 12k comparison

The [matched observations](../nafnet-refinement/noise28-vs-general28.json) use CUDA IEEE FP32 and zero lens field. All four paired intervals include zero. The 427-photo loss relative to the original Stage 2 benchmark is about 0.179 dB. That earlier score does not cover Quality 2’s current read correction and fitted lens policy.

| Panel | Noise28 | Change vs General28 | Paired 95% interval, dB | Wins |
| --- | ---: | ---: | ---: | ---: |
| Full427 | 37.36348 | −0.00130 | −0.00349 to +0.00098 | 188/427 |
| Five ordinary conditions | 37.3884 | +0.00062 | −0.00082 to +0.00240 | 196/427 |
| Known cameras | 54.0151 | +0.01117 | −0.01345 to +0.03818 | 2/4 |
| Unseen cameras | 53.7727 | +0.02205 | −0.01406 to +0.05816 | 3/5 |

ISO 12800 and shadows change by +0.00012 and +0.00025 dB. On the [512-source high-noise repeat test](confirm-snr.json), SNR rises from 31.625 to 31.642 dB. Quality scores 32.934 dB and Noise28 wins just 9/512. In [dark and dim flat bins](repeat-bins.json), the candidate has 14% and 25% higher random variance than Quality. MSE rises 4% and 5%. The [96 exact smooth surfaces](flat-nulls.json) show green and chroma high-pass RMS of 10.35 and 10.67 DN16 versus 10.40 and 10.70 for General28 and 3.91 and 3.75 for Quality.

## Native comparisons

I inspected the 37 cases at CUDA FP16, batch two, on the 512/128 sensor grid with the automatic lens prior. [Review bindings](review.json) identify the inputs, checkpoint hashes and comparison policies, including the fitted Quality 2 CPU replay. [The fixed receipt](fixed-run.json) records the native sensor coordinates, exposure, noise and linear output hashes. These comparisons leave the Leica, Sony and GFX50R gallery unchanged.

### Ochanomizu fences

On [DSCF3879 at +2 EV](platform-comparison.png) the sky is smooth and the support and wires remain distinct. Small truss openings soften and shaded leaves merge. Quality shows straighter, more continuous chain-link diamonds. The green point near the bottom of the fence persists. The DSCF3880 ISO 100 exposure differs in aperture and subject motion.

On [DSCF3842 at +4 EV](cab-comparison.png), the right lattice is stronger than in Quality, but many left crossings disappear near the post. A small blue point survives on the left despite [zero detections](shadow-specks/cab-specks.json) in all four crops. The station fit leaves mottled color. The [two camera JPEGs](cab.png) and DSCF3835 ISO 100 exposure provide qualitative references only. The left and right 160 px crops start at (806, 6489) and (1026, 6449).

| [Coherent contrast](cab-contrast.json) in both wire directions, % of reference | [General28](../native-nafnet-general28-012000/cab-contrast.json) | Noise28 |
| --- | ---: | ---: |
| ISO 6400 left | 14.68 / 16.15 | 14.76 / 16.33 |
| ISO 6400 right | 33.70 / 31.59 | 34.51 / 31.28 |
| Station fit left | 18.29 / 19.18 | 19.24 / 19.73 |
| Station fit right | 34.39 / 33.58 | 34.76 / 32.89 |

Two right-hand measurements fall. [Intact wire transfer](crossing-leakage.json) changes from 0.5194 to 0.5190 and the distant response at 48–96 px from 1.022 to 1.008 DN16. No clear recovery of lost crossings is visible.

### Stars, exact targets and Guangzhou IFC

The [calibrated DSCF3689 plaque](calibrated-plaque.png) shows less color separation than the Quality replay with embedded correction. Star tips still look rounder than in the camera JPEG. The [calibrated profile](calibrated-plaque.json) measures 2.433 px width and 0.053 px RGB midpoint spread. Peak overshoot for rows 58 through 62 is 1.30%, 1.11%, 1.20%, 4.51% and 6.87%. General28’s worst is 6.86%. The [embedded profile](embedded-plaque/plaque-profiles.json) is separate, with 2.522 px width and 0.154 px midpoint spread at row 60.

On the [exact targets](exact-comparison.png), bark fissures survive but the finest fur merges. The central Almaty roof keeps the broad radial shape and loses small spokes. Handorf’s timbers remain distinct while fine mortar and lettering smear. The two synthetic triplets below show similar losses in seed texture and tiles. The third column labeled Unified GAT uses this Noise28 EMA.

At +4 EV on DSCF5964, the outer helipad arcs remain faint at ISO 700 and soften toward ISO 2500. The camera JPEG is darker. Tiny colored tower lights persist. I saw slight texture at ISO 700, with no conspicuous organized swirls, broad halo or grid seam across the three settings. Peak grid-shift RMS measures [14.33 DN16 at the helipad](grid.json) and [0.93 DN16 in open sky](open-sky-grid.json). The matched General28 values are 15.09 and 0.95.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## Full-frame speed

The [bounded-context TensorRT control](bounded-engine.json) on GB10 averaged [58.35 s on the cab](bounded-cab.json) and [57.74 s on the platform](bounded-platform.json) over two full CLI exports per RAW. Interleaved Quality means were 34.58 and 33.11 s. These are 102 MP RGB16 wall times including startup and I/O. The service is still running the separate single-pass and local timings. The last completed 384/32 optical graph timing is [Pairs28](../native-nafnet-pairs28-012000/report.md), a different checkpoint. Noise28 has no 384/32 speed claim yet.
