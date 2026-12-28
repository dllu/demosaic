# Fade at 12,000 updates

December 27, 2026. Training, numerical evaluation and the [37-case native review](review.json) are complete. The [Quality 2 recommendation](../../current-model.md) stands. Fade sharpens the calibrated stars, but its worst overshoot increases, six of eight cab measurements weaken and ordinary photo PSNR falls versus [Envelope](../native-nafnet-envelope-012000/report.md).

## Recipe and endpoint

Fade starts from [Directional 24k](../native-nafnet-directional-024000/report.md) EMA `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364` with the same 26-block selection as Envelope. It drops optical distillation and tapers output and feature guidance on other batches from 4k to 8k. The last 4k updates rely on direct supervision. Corpus v2 provides 117,213 photographs and 277 released camera-linear targets, supplemented with measured pairs, PixelShift, repeat reads, strands, flats and simulated optics. Each update uses 24 examples at 256 px through 10k and 320 px thereafter. [Bound EMA](checkpoint.json) · [Source](training-source.tar.xz) · [Updates](updates.jsonl.gz)


The 12,000-update EMA used 288,000 examples in 12.62 active training hours. The separate primary evaluation took 13.1 minutes. Checkpoint SHA256 `8ced0b24873476aba49dd3f2acb4c570e4f3fded0a0ef62078fca0726b6ea218`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

The [standalone EMA](primary.json) uses a zero lens prior and CUDA IEEE FP32. Across the same 11,956 photo observations, 72 known and 90 unseen camera crops, changes against Envelope were −0.0335, +0.0374 and +0.0297 dB. These small camera panels cover four and five scenes. The Quality 2 policy with its full lens selection still lacks a comparable score. [Paired primary results](paired-primary.json) · [Performance history](../../performance-history.md)

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.364 | +0.117 [+0.098, +0.136] | 322/427 | -0.181 |
| Known cameras | 54.163 | -0.174 [-0.574, +0.196] | 2/4 | +0.438 |
| Unseen cameras | 53.830 | -0.148 [-0.368, +0.040] | 2/5 | +0.190 |

The five ordinary-noise conditions average -0.062 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.860 |
| iso100-prior | +0.229 |
| iso1600-prior | +0.007 |
| iso12800-prior | -0.203 |
| shadows | -0.231 |
| highlights | +0.268 |
| legacy-noise | -0.112 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

## Native comparisons

[All registered crops](fixed-run.json) use 512 px tiles, 128 px overlap, batch two and CUDA FP16 for Fade, with embedded lens information where available. The [review receipt](review.json) identifies the comparison checkpoints, inputs and inference policies. The native comparisons align all seven methods on the same coordinates, conditioning and display transforms. This review excludes the separate three-camera panel.

### Ochanomizu fences

On [DSCF3879, station fit, +2 EV](platform-comparison.png), the overcast sky stays smooth and the main wires and supports survive. The finer diagonal braces fade. Foliage merges into clumps and the lower chain-link diamonds blur near the rail. A green point survives there, also visible in other methods.

On [DSCF3842 at +4 EV](cab-comparison.png), more of the right mesh is visible than in Fast or Quality, but the left crossings remain incomplete. The station fit brings out green and violet patches. A blue point is visible near the bottom left of the post despite zero [dark-speck detections](shadow-specks/cab-specks.json) in both crops and both noise profiles. See [both camera JPEGs](cab.png). The independent ISO 100 f/5.6 references DSCF3880 and DSCF3835 differ in exposure and moving subjects.

[Coherent contrast](cab-contrast.json) in each direction as a percentage of the independent ISO 100 mesh, at the fixed 160 px squares starting at (806, 6489) and (1026, 6449).

| Profile and crop | Envelope | Fade |
| --- | ---: | ---: |
| ISO 6400 left | 17.25 / 18.78 | 16.16 / 17.06 |
| ISO 6400 right | 31.38 / 32.93 | 30.61 / 30.84 |
| Station fit left | 21.37 / 25.01 | 20.87 / 23.98 |
| Station fit right | 32.62 / 36.59 | 33.34 / 36.65 |

In 96 [coupled synthetic crossings](crossing-leakage.json) the 48–96 px response on the unchanged side rose from 2.200 to 2.234 DN16 RMS. Quality reached 1.340. Intact transfer fell from 0.502 to 0.500.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) keeps the star tips and the date distinct. The smallest shield letters soften and a fine color rim remains along the border. With the [refined field](calibrated-plaque.png), the [six central transitions](calibrated-star-row.png) have median width 2.449 px and RGB midpoint spread 0.0600 px versus 2.594 and 0.0604 for Envelope. Central overshoot falls from 1.76% to 1.55%, while the [worst peak across five rows](calibrated-plaque.json) increases from 6.81% to 7.26%. Directional measured 2.680 px, 0.0640 px and a 5.44% worst peak.

### Guangzhou IFC and exact targets

On DSCF5964 at +4 EV the outer railing and radial braces show most clearly at [ISO 700](ifc-iso700.png), soften at [1600](ifc-iso1600.png) and nearly disappear at [2500](ifc-iso2500.png). The JPEG is darker. Small bright lights retain a blue rim. I see no obvious repeating sky pattern or broad tower halo. Changing the overlap to 144 or 160 px gave [up to 75.74 DN16 RMS](grid.json) on the ISO 2500 helipad and [at most 0.64](open-sky-grid.json) across the twelve open-sky crops.

In the [matched exact-target comparison](exact-comparison.png), bark cracks hold up. Individual hairs merge into tufts. The Almaty roof keeps the large cupolas but loses the fine spokes. Handorf’s circular window and timbers remain legible while brick texture and small lettering blur.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)


## 102 MP export

The fastest GB10 configuration used a cached TensorRT engine and 384 px tiles with 32 px overlap. Two full RAW-to-RGB16 exports including I/O averaged [30.55 s on the cab](local32-cab.json) and [30.24 s on the platform](local32-platform.json). Paired Quality averaged 30.31 and 30.36 s. Repeat TIFF hashes matched. The 384 / 64 configuration took [36.09](local-cab.json) and [36.66 s](local-platform.json). The timed grids differ from the fixed review. Export speed and numerical reconstruction were measured separately.
