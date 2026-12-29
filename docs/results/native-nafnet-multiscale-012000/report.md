# Multiscale at 12,000 updates

December 29, 2026. Training, all three numerical panels and [native review](review.json) are complete. Experiment `native-nafnet-multiscale-012000` reduces distant response on synthetic crossings. Loss of left cab mesh contrast and lower camera scores limit that gain. [Quality 2](../../current-model.md) remains preferred. Its fitted inference policy has no matched full-panel measurement.

## Training and evaluation

Like [FiLM 12k](../native-nafnet-film-012000/report.md), this 26-block student starts from the [Directional 24k EMA](../native-nafnet-directional-024000/report.md). It changes the channel pooling widths to 64 px at the three highest resolutions, keeping 128 px deeper in the network. [Recipe](training.json) · [Frozen training source](training-source.tar.xz) · [Update log](updates.jsonl.gz) · [EMA binding](checkpoint.json)

The [pilot schedule](../nafnet-pilots/report.md) combines 117,213 corpus v2 photos, 277 approved sensor targets, measured pairs, PixelShift, repeats, synthetic strands, optical pairs and flats. There were 1,154 ordinary photo updates. Batches of 24 use 256 px through 10k and 320 px thereafter. The [primary panels](primary.json) use CUDA IEEE FP32 without a lens prior, with 11,956 photo observations and 72 known and 90 unseen camera crops. [History](../../performance-history.md)

Against FiLM, full427 gains 0.0076 dB while known and unseen cameras lose 0.0960 and 0.1247 dB. The unseen result reverses the small 6k preview. Camera evidence covers four known and five unseen scenes.

The 12,000-update EMA used 288,000 examples in 9.59 active training hours. The separate primary evaluation took 13.5 minutes. Checkpoint SHA256 `793fb2bdac3c4f32886f62f9958a62cc6ee18c7f3ee402ec8d32f28a3325d2a4`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.261 | +0.014 [-0.006, +0.032] | 244/427 | -0.284 |
| Known cameras | 54.001 | -0.337 [-0.926, +0.171] | 2/4 | +0.275 |
| Unseen cameras | 53.634 | -0.344 [-0.658, -0.030] | 1/5 | -0.006 |

The five ordinary-noise conditions average -0.126 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.669 |
| iso100-prior | +0.123 |
| iso1600-prior | -0.074 |
| iso12800-prior | -0.244 |
| shadows | -0.261 |
| highlights | +0.057 |
| legacy-noise | -0.174 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

## Native comparisons

The [fixed run](fixed-run.json) uses CUDA FP16, 512 px tiles with 128 px overlap, batch two, and embedded optical metadata where available. The [comparison bindings](review.json) identify the saved policies and all 37 cases. This review leaves the separate Leica, Sony and GFX50R gallery unchanged.

### Ochanomizu fences

[DSCF3879 at +2 EV](platform-comparison.png) shows a smooth overcast sky and clear main girders. Diagonal braces soften, foliage merges into patches and the chain links lose definition by the lower rail. A green pinpoint remains near the bottom on several models. Multiscale looks close to FiLM here. Quality shows more blue and yellow along the leaf edges. The independent ISO 100 frame DSCF3880 differs in aperture and motion.

[DSCF3842 at +4 EV](cab-comparison.png) retains some of the right lattice lost by Fast and Quality. The left crossings are especially weak near the post. A blue point persists on the left under both profiles and the [speck check](shadow-specks/cab-specks.json) finds zero dark components on the original inputs. The station fit adds contrast and patchy color. [Both camera JPEGs and the independent ISO 100 reference DSCF3835](cab.png) provide qualitative comparisons.

[Coherent contrast](cab-contrast.json) in the two registered directions is expressed as a percentage of the independent reference. Each crop is 160 px square, left at (806, 6489) and right at (1026, 6449). Six of eight readings weaken versus FiLM.

| Conditioning and crop | FiLM | Multiscale |
| --- | ---: | ---: |
| ISO 6400 left | 17.66 / 21.01 | 13.03 / 14.07 |
| ISO 6400 right | 31.08 / 31.85 | 33.54 / 29.55 |
| Station fit left | 21.11 / 24.09 | 19.50 / 20.95 |
| Station fit right | 33.60 / 36.11 | 34.77 / 34.85 |

Over 96 [paired synthetic crossings](crossing-leakage.json), response 48–96 px into the unchanged side falls from 2.354 DN16 RMS on FiLM to 1.681, still above Quality at 1.340. Intact transfer reaches 50.41% versus 50.16% on FiLM and 47.79% on Quality. The real left mesh shows the limits of that test.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) keeps star tips and date numerals distinct. Red and cyan fringes are much less visible than on Quality. A thin rim remains, and fine shield lettering looks softer than the camera JPEG. With the [calibrated field](calibrated-plaque.png) the [central row](calibrated-star-row.png) has 2.466 px median transition width, 0.0574 px RGB separation and 1.57% peak overshoot. The [worst of five rows](calibrated-plaque.json) reaches 6.67%, down from 7.33% on FiLM.

### Guangzhou IFC and exact targets

At +4 EV, DSCF5964 shows the helipad railing and supports at ISO 700. The outer arcs weaken at 1600 and 2500. The camera JPEG is darker. The tower lights retain blue edges but I saw no broad halo, obvious swirls or repeating sky grid. Changing overlap to 144 or 160 px gives up to [62.01 DN16 RMS on the helipad](grid.json) at ISO 2500 and [0.78 across the twelve open sky crops](open-sky-grid.json).

[Exact targets](exact-comparison.png) retain bark fissures while fine hairs merge. Almaty rooftop spokes blur together. The Handorf circular window and beams survive, with softer lettering and irregular fine mortar lines.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## 102 MP export

GB10 averages over two RGB16 exports each were [31.85 s on the cab](local32-cab.json) and [31.35 s on the platform](local32-platform.json), with Quality controls at 30.56 and 30.61 s. These measurements use a cached TensorRT engine, 384 px tiles and 32 px overlap. They exclude the new full optical graph replay. [FiLM graph timings](../nafnet-innovation/report.md#full-frame-timings) apply only to FiLM.
