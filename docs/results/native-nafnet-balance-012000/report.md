# Balance at 12,000 updates

December 28, 2026. Training, numerical evaluation and [native inspection](review.json) are complete. Compared with [Fade](../native-nafnet-fade-012000/report.md), Balance changes the peak rate to 6e−5, EMA decay to 0.999, repeat and paired losses, noise curriculum and sampling. It loses 0.1087, 0.0909 and 0.1084 dB on photos, known and unseen cameras. These changes are confounded. [Quality 2](../../current-model.md) remains preferred. Its full lens selection has no matched full-panel score.

## Training and evaluation

The [26-block student](training.json) starts independently from [Directional 24k](../native-nafnet-directional-024000/report.md). [Corpus v2 and the pilot recipe](../nafnet-pilots/report.md) combine 117,213 photos and 277 sensor targets with measured pairs, repeat reads, PixelShift, synthetic optical pairs, strands and flats. Ordinary photo batches fell from 3,944 in Fade to 1,154 of 12,000. Batch size is 24 with 256 px crops through 10k and 320 px afterwards. [Source](training-source.tar.xz) · [Updates](updates.jsonl.gz) · [EMA binding](checkpoint.json)

The [standalone primary panel](primary.json) uses zero lens prior and CUDA IEEE FP32 across 11,956 photo observations and 72 known and 90 unseen camera crops. [History](../../performance-history.md)

The 12,000-update EMA used 288,000 examples in 12.85 active training hours. The separate primary evaluation took 14.5 minutes. Checkpoint SHA256 `c1fb2a64f14d326d8f92cf975e653cb2ac95f23676a8c337cb07bbfdb9a39bdd`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.256 | +0.008 [-0.014, +0.029] | 244/427 | -0.289 |
| Known cameras | 54.072 | -0.265 [-0.814, +0.165] | 2/4 | +0.347 |
| Unseen cameras | 53.721 | -0.257 [-0.507, -0.007] | 1/5 | +0.082 |

The five ordinary-noise conditions average -0.130 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.642 |
| iso100-prior | +0.109 |
| iso1600-prior | -0.080 |
| iso12800-prior | -0.242 |
| shadows | -0.259 |
| highlights | +0.064 |
| legacy-noise | -0.177 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

## Native comparisons

The [37 registered cases](fixed-run.json) use 512 px tiles with 128 px overlap, batch two, CUDA FP16 and embedded optical metadata where available. [Run bindings](review.json) give the checkpoint hashes and rendering policies for the comparison columns. The separate Q2/Sony/GFX50R gallery keeps its earlier coverage.

### Ochanomizu fences

[DSCF3879 at +2 EV](../native-nafnet-film-012000/platform-comparison.png) retains smooth sky and the broad steelwork. Fine truss diagonals soften, foliage clumps and chain links merge by the lower rail. A small green point persists there across models. Against Fast the leaves have less granular texture. Quality shows stronger color at their edges. Neither pilot resolves the fine foliage of DSCF3880.

[DSCF3842 at +4 EV](../native-nafnet-film-012000/cab-comparison.png) retains more of the right mesh than Fast or Quality. Balance improves four of eight directions versus Fade. The left mesh is particularly difficult to follow above the horizontal wire. The left remains fragmented beside the post. A blue point persists below the wire despite zero flagged dark specks in both crops at both noise settings. The station fit shows green and violet mottling. The [two camera JPEGs](cab.png) are dark. Independent DSCF3835 and DSCF3880 ISO 100 exposures differ in aperture and subject motion.

[Coherent contrast](cab-contrast.json) in the two registered bands as percentages of the independent ISO 100 reference, left and right 160 px crops at (806, 6489) and (1026, 6449).

| Profile and crop | Fade | Balance | FiLM |
| --- | ---: | ---: | ---: |
| ISO 6400 left | 16.16 / 17.06 | 16.12 / 18.66 | 17.66 / 21.01 |
| ISO 6400 right | 30.61 / 30.84 | 30.77 / 30.27 | 31.08 / 31.85 |
| Station fit left | 20.87 / 23.98 | 21.00 / 23.48 | 21.11 / 24.09 |
| Station fit right | 33.34 / 36.65 | 33.84 / 35.70 | 33.60 / 36.11 |

On the 96 [paired crossings](crossing-leakage.json) intact transfer was 50.30% versus 49.99% for Fade and 47.79% for Quality. Response 48–96 px into the unchanged side reached 2.340 DN16 RMS versus 2.234 and 1.340 respectively.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) retains clear tips and date numerals with less red and cyan displacement than Quality. A faint colored outline persists. Shield lettering softens relative to the camera JPEG. With the [refined field](calibrated-plaque.png), [central transitions](calibrated-star-row.png) have median width 2.449 px, RGB midpoint spread 0.0537 px and 1.58% peak overshoot. [All five rows](calibrated-plaque.json) reach 7.82% overshoot, above Fade’s 7.26% and Directional’s 5.44%.

### Guangzhou IFC and exact targets

DSCF5964 at +4 EV shows rail arcs and braces at ISO 700. They fade at ISO 1600 and soften further at 2500. The camera JPEG is much darker. Small tower lights retain blue edging. No broad halo, swirl or repeating sky grid stands out. Changing overlap to 144 or 160 px gives up to [67.59 DN16 RMS on the ISO 2500 helipad](grid.json) and [under 0.65 on the twelve open sky crops](open-sky-grid.json).

[Exact targets](../native-nafnet-film-012000/exact-comparison.png) show distinct bark fissures, merged fine hairs and softened rooftop spokes in Almaty. Handorf keeps the round window and beams but loses fine lettering and mortar detail.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## 102 MP export

Two GB10 RAW-to-RGB16 exports per scene averaged [32.26 s on the cab](local32-cab.json) and [33.17 s on the platform](local32-platform.json) including I/O. Paired Quality averaged 31.55 and 31.10 s. The cached TensorRT engine uses 384 px tiles with 32 px overlap. The native comparisons above use a different tile grid.
