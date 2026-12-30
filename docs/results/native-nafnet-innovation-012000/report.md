# Innovation at 12,000 updates

December 30, 2026. Training, numerical evaluation and [visual review](review.json) are complete. The 2,016-parameter Bayer residual head adds 0.0011 dB on full427 versus [Generalbase](../native-nafnet-generalbase-012000/report.md). Its paired 95% interval is −0.0012 to +0.0037 dB. Known and unseen camera means gain 0.031 and 0.019 dB across four and five scenes. Both 102 MP exports exceed 30 s.

## Training and evaluation

Experiment `native-nafnet-innovation-012000` starts from [Directional 24k](../native-nafnet-directional-024000/report.md). Both [learned trials](../nafnet-innovation/report.md#matched-training-design) used 26 blocks, 96 px overlapping pooling, sensor conditioning, training-only clean Bayer supervision and a broader range of wire geometry. The [recipe](training.json) mixes 117,213 corpus v2 photos, 277 sensor targets, measured pairs, repeated reads, PixelShift, synthetic strands, optical pairs and flats. Ordinary photos occupy 3,944 updates. Batches of 24 use 256 px crops through 10k and 320 px afterward.

[Frozen source](training-source.tar.xz) · [Update log](updates.jsonl.gz) · [EMA binding](checkpoint.json) · [History](../../performance-history.md)

The 12,000-update EMA used 288,000 examples in 9.24 active training hours. The separate primary evaluation took 13.2 minutes. Checkpoint SHA256 `a2debe142980af42c79c7fbe989dd2f9079dd7632a820d72bf338b711c5031fd`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

The [primary evaluation](primary.json) uses zero lens prior, CUDA IEEE FP32, 11,956 photo observations and 72 known and 90 unseen camera crops. On [five ordinary conditions](../nafnet-depth/paired-dec30.json), Innovation scores 37.359 dB, 0.164 dB behind the [original Stage 2 EMA](../native-nafnet-corpus-v2-optics-024000/report.md). [Quality 2](../../current-model.md) adds sensor and lens corrections to Stage 2 and remains preferred. Its fitted policy lacks a matched broad score.

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.328 | +0.081 [+0.061, +0.101] | 297/427 | -0.216 |
| Known cameras | 54.079 | -0.258 [-0.700, +0.159] | 2/4 | +0.354 |
| Unseen cameras | 53.758 | -0.220 [-0.489, +0.052] | 2/5 | +0.119 |

The five ordinary-noise conditions average -0.085 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.803 |
| iso100-prior | +0.208 |
| iso1600-prior | -0.020 |
| iso12800-prior | -0.226 |
| shadows | -0.249 |
| highlights | +0.191 |
| legacy-noise | -0.140 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

## Native comparisons

I inspected [all 37 cases](fixed-run.json), including controls for Fast, Quality, fitted Quality 2 and Directional. The new models used CUDA FP16, 512 px tiles, 128 px overlap, batch two and embedded lens metadata where available. [Receipt bindings](review.json) include display, conditioning and checkpoint checks. The separate Leica, Sony and GFX50R gallery is unchanged.

### Ochanomizu fences

[DSCF3879, +2 EV](platform-comparison.png) has a clean overcast sky and a distinct main beam. The diagonal braces and leaf boundaries soften. More chain links merge near the lower rail than on Quality. A green point remains in the fence.

[DSCF3842, +4 EV](cab-comparison.png) shows some of the right mesh missing in Fast. The upper left crossings nearly disappear beside the post, where fitted Quality 2 preserves more structure. The station fit brings out more diamonds along with patchy color. A blue point persists on the left in both profiles. The [dark-speck check](shadow-specks/cab-specks.json) found zero dark components in the four original crops. The [camera JPEGs](cab.png) and ISO 100 frames DSCF3835 and DSCF3880 are qualitative references with different rendering or exposure.

[Coherent contrast](cab-contrast.json) gives the percentage of the independent reference in two registered mesh directions. The 160 px crops start at (806, 6489) and (1026, 6449). The learned head changes little at nominal ISO and loses contrast in all four station-fit measurements.

| Conditioning and crop | Generalbase | Innovation |
| --- | ---: | ---: |
| ISO 6400 left | 11.73 / 12.03 | 11.86 / 11.95 |
| ISO 6400 right | 32.49 / 27.75 | 32.79 / 28.58 |
| Station fit left | 20.32 / 20.76 | 19.31 / 20.01 |
| Station fit right | 34.95 / 34.10 | 33.75 / 32.72 |

The [96 synthetic crossings](crossing-leakage.json) show 0.799 DN16 RMS on the unchanged side 48–96 px away, down from 1.681 on Multiscale and 1.340 on Quality. Intact transfer is 50.31% versus 50.41% and 47.79%. [Flat-field](flat-nulls.json) green and chroma high-pass RMS average 10.81 and 11.15 DN16, higher than Quality at 3.91 and 3.75. Improved locality alone does not recover missing intersections.

### Union Pacific plaque

[DSCF3689, +2 EV](plaque.png) retains distinct star tips and gold numerals with less red and cyan than Quality. Thin bright rims remain. Small shield lettering and tree needles are soft against the registered JPEG. The [separate calibrated replay](calibrated-plaque.png) measures 2.452 px median transition width and 0.0531 px RGB midpoint spread on [sensor row 3601](calibrated-star-row.png). Peak bright overshoot is 1.57% there and 7.01% across [all five rows](calibrated-plaque.json). [Quality 2](../quality2-preview/report.md#color-alignment) had wider stars at 2.83 px and a lower worst peak at 5.77% with its own fitted CPU policy.

### Guangzhou IFC and exact targets

At +4 EV the outer helipad arcs are faint at [ISO 700](ifc-iso700.png) and harder to follow at [1600](ifc-iso1600.png) and [2500](ifc-iso2500.png). The rim and supports remain clearer than in Fast. The adjacent tower lights retain blue edges. I saw no broad halo, obvious swirls or regular grid in the sky. Overlaps of 144 and 160 px changed the [helipad](grid.json) by up to 15.29 DN16 RMS and [open sky](open-sky-grid.json) by up to 0.91 DN16 RMS.

[Exact comparisons](exact-comparison.png) show clear main bark fissures and timber beams. Fine fur merges into strands, Almaty roof spokes blur and Handorf brick joints waver. The synthetic crops below show softer flower seeds and fewer roof tiles than their exact targets. The third column labeled Unified GAT is Innovation. [Rendering and coordinates](triplets.json)

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## 102 MP export

With full optical CUDA Graph replay, two GB10 RGB16 exports per scene averaged [30.58 s on the cab](local32-graph-cab.json) and [30.24 s on the platform](local32-graph-platform.json). Including CLI startup and exit gives 31.15 and 30.76 s. The same [TensorRT engine](local32-engine.json) without replay took [33.30 s](local32-cab.json) and [33.44 s](local32-platform.json). The four TIFFs for each scene matched byte for byte. All 850 tiles used the engine. The 384 px tiles with 32 px overlap differ from the visual review above. [Tile context](context.json) and file identity establish replay behavior at this layout. A full quality assessment at the timed layout remains open.
