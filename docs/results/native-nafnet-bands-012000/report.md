# NAFNet Bands at 12k

Experiment `native-nafnet-bands-012000`. Training finished December 26 at 01:56 Pacific. The three numerical panels, timing trials and native inspection of 37 cases are complete. Reviewed December 26, 2026.

**Adding structured noise during training left the shadow gap essentially unchanged.** [Compact](../native-nafnet-compact-012000/report.md) and Bands both trail Quality by 0.218 dB there. Bands adds a little measured mesh contrast, with no clear visual advantage. The small timing difference between these runs needs replication. Keep [Quality 2](../quality2-preview/report.md) for everyday use.

## Training

The 12,000-update EMA used 288,000 examples in 9.29 active training hours. The separate primary evaluation took 14.2 minutes. Checkpoint SHA256 `5a300f84ef49b55a6dff619e678c35e59f3af4391d3f433d3406ab744338c881`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

The [26-block recipe](../../nafnet-detail.md#selective-students) removes four blocks from the final encoder and six from the bottleneck. The frozen Directional EMA supervises both stages and the output alongside direct targets. Bands adds independent black-level offsets by Bayer phase, row and column on simulated repeats before quantization. The run starts independently from the same parent as Compact.

The training split contains 117,213 corpus-v2 photos and 277 approved camera-linear caches. The mix includes measured pairs, PixelShift, repeats, strands and flats, with calibrated optics on one quarter of batches. Each batch contains 24 examples. Patches grow from 256 to 320 px for the final 2,000 updates. [EMA](checkpoint.json) · [Frozen source at a2727186](training-source.tar.xz) · [Updates](updates.jsonl.gz)

## Matched numerical panels

The [standalone EMA evaluation](primary.json) used zero lens prior and CUDA IEEE FP32 for 11,956 photo and 162 measured-camera observations. [Directional](../native-nafnet-directional-024000/report.md) is the matched parent. Quality is the benchmark. The preferred Quality 2 policy has native comparisons and still lacks comparable full-panel scores. [PSNR history](../../performance-history.md)

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.399 | +0.152 [+0.132, +0.172] | 352/427 | -0.146 |
| Known cameras | 54.119 | -0.219 [-0.803, +0.250] | 2/4 | +0.393 |
| Unseen cameras | 53.803 | -0.175 [-0.395, -0.001] | 1/5 | +0.163 |

The seven-condition result includes ADC-only and highlights. On [ordinary noise alone](ordinary.json), Bands scores **37.408 dB** against 37.445 for Quality and 37.533 for Directional. It beats Quality on 170/427 source averages and Directional on none. The paired gap to Quality is -0.037 dB (95% interval -0.051 to -0.023). The five-condition comparison matches 8,540 inputs across all four Bayer patterns. ISO 100 is a strength. The largest losses come from shadows and ISO 12800.

Both measured panels improve on Directional. The largest deficits to Quality occur on 7D-1 and the unseen bedroom tapestry. These panels contain only four and five scenes respectively.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.919 |
| iso100-prior | +0.272 |
| iso1600-prior | +0.038 |
| iso12800-prior | -0.188 |
| shadows | -0.218 |
| highlights | +0.326 |
| legacy-noise | -0.088 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

With supplied calibration and separate sharp targets, linear PSNR reaches 35.026 dB on 128 simulated photos and 54.273 on 48 procedural targets. Directional scored 34.852 and 54.014 dB.

## 102 MP export

GB10 seconds from RAW to linear RGB16 TIFF including I/O with cached TensorRT engines. Each cell links two runs with identical output hashes within that cell.

| Tile and overlap (px) | Cab DSCF3842 | Platform DSCF3879 |
| --- | ---: | ---: |
| Single pass, 384 / 32 | [31.85](local32-cab.json) | [31.72](local32-platform.json) |
| Single pass, 384 / 64 | [38.03](local-cab.json) | [38.15](local-platform.json) |
| Single pass, 1024 / 128 | [41.80](single-cab.json) | [41.50](single-platform.json) |
| Bounded, 1024 / 64 | [60.35](bounded-cab.json) | [60.48](bounded-platform.json) |

The fastest setting still exceeds 30 s. Directional took 40.56–41.19 s at 384 / 64. Reducing overlap to 32 px cuts the tile count from 1,036 to 850. Both 384 px layouts showed zero distant response to the [isolated lamp](context.json). Moving the grid by 128 px changed the interior by 2.46 DN16 RMS with 32 px overlap versus 2.38 with 64. Full-panel and native quality checks at the faster settings remain open. Compact and Bands share an inference architecture. Their timings came from separate runs.

## Native comparisons

We inspected [all 37 registered cases](fixed-run.json) on the frozen full sensor grid, using embedded lens data where available, CUDA FP16, 512 px tiles, 128 px overlap and batch two. Shared boards include Directional, the 18-block student, Quality, Fast and Quality 2 with its corrected sensor and fitted lens policy in CPU FP32. Inputs, sensor rectangles, noise profiles and display exposures match across methods. [Reference hashes](fixed.json) · [Review and control receipts](review.json)

### Exact targets

The [matched crops](../native-nafnet-compact-012000/exact-comparison.png) show clear bark fissures and outer fur at ISO 12800 and 0 EV. Fine grain and hairs still merge. At ISO 6400 and +3 EV the Almaty domes lose small repeating details. Handorf’s beams and clock survive with noisy mortar and blurred lettering. Quality gives cleaner brickwork. In the [optical triplets](triplets.json) below, Unified GAT denotes Bands. The flower seeds and the dormer tiles soften, with a little color left along the window edges.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

### Ochanomizu fences

The [platform comparison](../native-nafnet-compact-012000/platform-comparison.png) uses DSCF3879 at ISO 6400 with station conditioning and +2 EV. The broad diamond pattern holds, with less consistent crossings at the bottom and a bright green point near the lower rail. Small leaves merge and the truss diagonals soften. The overcast sky looks even. Compact and Bands look much alike.

On DSCF3842 at +4 EV, the right cab lattice is easier to follow than with the 18-block student, particularly around the diagonal seam. Several left crossings are missing, with patches of green and violet and an isolated bright blue point near the bottom. Directional retains more of the nominal mesh. The [dark-speck check](shadow-specks/vs-80k.json) flags zero across all four cases. [Both camera JPEGs](cab.png) · [Platform crops](platform.png)

![Both noise profiles and both native cab crops with matched controls](../native-nafnet-compact-012000/cab-comparison.png)

[Coherent contrast](cab-contrast.json) in the two mesh directions, as percentages of the independent DSCF3835 ISO 100 reference. The 160 × 160 sensor crops start at (806, 6489) and (1026, 6449). DSCF3835 and the platform reference DSCF3880 differ in aperture, exposure time and moving subjects. They provide qualitative comparisons only.

| Profile and crop | Directional | Compact | Bands |
| --- | ---: | ---: | ---: |
| ISO 6400 left | 18.64 / 24.56 | 17.02 / 18.19 | 17.40 / 18.68 |
| ISO 6400 right | 32.86 / 36.88 | 31.33 / 32.51 | 31.60 / 32.86 |
| Station fit left | 23.05 / 26.89 | 21.43 / 24.63 | 21.79 / 24.96 |
| Station fit right | 32.26 / 37.11 | 32.97 / 36.31 | 33.26 / 36.71 |

In [96 paired strand tests](crossing-leakage.json) the false response 48–96 px away falls from 3.35 DN16 RMS for Directional to 2.23 for Bands. Quality reaches 1.34. Transfer on intact strands is 0.505 versus 0.545 for Directional and 0.478 for Quality. Some of the improvement in leakage comes with weaker true features.

### Union Pacific plaque

[DSCF3689 at +2 EV and its registered JPEG](plaque.png) show distinct stars and a readable date. There are thin colored edges on the white rim, soft lettering in the small shields and uneven shading between stars. The JPEG has its own sharpening and tone curve. With the [embedded lens profile](embedded-plaque/plaque-profiles.json) the median RGB midpoint spread falls from 0.393 px for Directional to 0.280 px.

With the [same refined field](calibrated-plaque.png), the median linear 10–90% width of [six star edges on sensor row 3601](calibrated-star-row.png) narrows from 2.68 to 2.59 px. RGB midpoint spread is 0.063 px versus 0.064 for Directional. Maximum bright overshoot increases from 2.09% to 2.63% on that row and from 5.44% to 5.85% across rows 58–62. [Ringing](calibrated-plaque.json) remains above the 1% goal.

### Guangzhou IFC

On DSCF5964 at +4 EV the helipad braces and outer rim are clearest at [ISO 700](ifc-iso700.png). They weaken at [1600](ifc-iso1600.png) and [2500](ifc-iso2500.png), especially along the left arc compared with Quality 2. The camera JPEG is darker. The western sky shows faint mottling at 700. All four open regions look smoother at higher conditioning, with no obvious repeated swirls or strong halo at the tower edge. Changing overlap from 128 to 160 px gives the [largest grid difference](grid.json) on the ISO 2500 helipad at 72.61 DN16 RMS. The [open sky](open-sky-grid.json) peaks at 0.61 DN16 RMS.

The [Leica, Sony and GFX50R panel](../../cross-camera-qualitative.md) has separate coverage and has yet to include Bands.
