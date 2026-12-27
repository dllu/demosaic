# NAFNet Envelope at 12k

**The combined optical bound helps the middle of the stars but leaves stronger ringing two rows below it.** The 26-block student matched Locality closely on photos and fences. Even its fastest 102 MP export took just over 30 s. Keep [Quality 2](../quality2-preview/report.md) for everyday use.

Training for `native-nafnet-envelope-012000` finished December 26, 2026 at 23:39 Pacific. All three panels, 102 MP trials and visual inspection of all 37 registered cases are complete. [Review and source hashes](review.json) · [PSNR history](../../performance-history.md)

## Training

[Locality 12k](../native-nafnet-locality-012000/report.md) is the matched control. Envelope bounds the combined output of the two optical heads to the pre-sharpening 5×5 range plus 0.5% of its span in signed GAT space. Both runs start from [Directional 24k](../native-nafnet-directional-024000/report.md) with a fresh AdamW optimizer, direct supervision and a frozen teacher for output and feature targets. The seed and the logged batch type, patch size and learning rate match throughout. [Frozen source](training-source.tar.xz) · [Updates](updates.jsonl.gz)

The corpus-v2 split contains 117,213 photos and 277 approved camera-linear caches. The recipe also uses measured pairs, PixelShift, repeats, strands and flat fields. Every fourth batch uses simulated optics. Each batch has 24 examples, at 256 px for the first 10k updates and 320 px for the last 2k. [EMA receipt](checkpoint.json)

The 12,000-update EMA used 288,000 examples in 9.84 active training hours. The separate primary evaluation took 13.4 minutes. Checkpoint SHA256 `7d1150e17191384144655b2efcc99e604964da9b466ad698e98ee64437e7cd5a`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

The [standalone EMA](primary.json) used zero lens prior and CUDA IEEE FP32 on 11,956 photo observations and 162 camera crops. Quality is the benchmark. The complete Quality 2 policy includes read correction and lens selection. Its scores on these panels remain unmeasured.

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.398 | +0.150 [+0.131, +0.170] | 351/427 | -0.147 |
| Known cameras | 54.126 | -0.212 [-0.798, +0.255] | 2/4 | +0.400 |
| Unseen cameras | 53.800 | -0.178 [-0.382, -0.008] | 1/5 | +0.161 |

The five ordinary-noise conditions average -0.038 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.918 |
| iso100-prior | +0.271 |
| iso1600-prior | +0.036 |
| iso12800-prior | -0.188 |
| shadows | -0.220 |
| highlights | +0.325 |
| legacy-noise | -0.089 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

Locality scored 37.399, 54.128 and 53.811 dB on the same three panels. On [ordinary photos](ordinary.json), Envelope averaged 37.407 dB, Locality 37.408, Quality 37.445 and Directional 37.533. Across 427 sources the paired difference was −0.0012 dB versus Locality (95% interval −0.0017 to −0.0006) and −0.0382 versus Quality (−0.0523 to −0.0243). These intervals reflect variation across photographs in one training run per model.

[Repeat SNR](confirm-snr.json) trailed Quality by 0.78, 0.88 and 1.15 dB at low, middle and high noise. On flat fields, green and chroma high-frequency RMS reached 9.03 and 9.76 DN16 versus 3.91 and 3.75 for Quality. With supplied calibration, linear PSNR on 128 sharp simulated photos and 48 procedural targets fell from Locality’s 35.016 and 54.265 dB to 34.929 and 54.201.

## Wire leakage

When one strand changes, the [response on the unchanged side](crossing-leakage.png) at 48–96 px rose from 2.188 DN16 RMS for Locality to 2.200 for Envelope. Quality reached 1.340. The paired increase was 0.013 DN16 (95% interval 0.005 to 0.021 across 96 cases). Signed transfer on the intact wire rose slightly from 0.5017 to 0.5024. When [both wires end at the boundary](boundary-leakage.png), distant response rose from 2.586 to 2.610. [Paired results](paired-leakage.json) · [Analysis script](compare_leakage.py)

## Native comparisons

All [37 cases](fixed-run.json) use the fixed full-sensor grid, coordinates, conditioning and display transforms. Envelope used CUDA FP16 at 512 px with 128 px overlap, batch two and embedded lens metadata where available. The matched boards include Quality, fitted Quality 2 on CPU FP32, Fast, Directional, Compact and Locality. [Reference and render hashes](fixed.json)

### Union Pacific plaque

On [DSCF3689 at +2 EV](plaque.png) the stars and date stay sharp. The border has a thin colored rim and the smallest shield lettering still merges. The camera JPEG has different sharpening and contrast. With [embedded lens data](embedded-plaque/plaque-profiles.json), median RGB midpoint spread is 0.275 px versus 0.280 for Locality.

With the same [refined lens field](calibrated-plaque.png), [six edges on sensor row 3601](calibrated-star-row.png) give the following linear measurements. Width and RGB midpoint spread are medians. Overshoot is the largest bright excursion.

| Model | 10–90% width (px) | RGB spread (px) | Center row | Worst of five rows |
| --- | ---: | ---: | ---: | ---: |
| Directional | 2.680 | 0.0640 | 2.09% | 5.44% |
| Locality | 2.590 | 0.0645 | 2.61% | 5.76% |
| Envelope | 2.594 | 0.0604 | 1.76% | 6.81% |

The [five row maxima](calibrated-plaque.json) fell on rows 58–60 and rose on 61–62. The [optical stage replay](../nafnet-pilots/diagnostics.json) shows why the bound is insufficient. On the right edge of the first star, green on row 62 (sensor row 3603) already overshoots by 2.84% before sharpening. The first optical head raises this to 5.49% and the directional head to 6.81%. The bound leaves it there. On row 59 the bound cuts the maximum from 8.49% to 1.87%. A spatial limit relative to neighbors in transformed space can still admit a large peak relative to a single linear edge. [Balance](../nafnet-pilots/report.md) will test a penalty on proposals before clipping as part of a broader recipe change.

### Ochanomizu fences

[DSCF3879 at ISO 6400, station fit and +2 EV](platform-comparison.png) keeps a smooth overcast sky, building wires and large girders. Small diagonal braces soften. Foliage clumps and the lower chain-link diamonds merge. A green pinpoint remains near the rail.

On [DSCF3842 at +4 EV](cab.png), both 160 × 160 cab regions start at the registered coordinates (806, 6489) and (1026, 6449). The right mesh is easier to follow than with Fast or Quality and close to Locality. Crossings disappear on the left. Green and violet patches become more apparent with the station fit. A bright blue point remains despite zero [dark-speck detections](shadow-specks/vs-80k.json) across the four cases. Both camera JPEGs and the independent ISO 100 photographs DSCF3835 and DSCF3880 are qualitative references. Aperture, exposure time and moving subjects differ.

![Both cab regions and noise profiles at native resolution](cab-comparison.png)

[Coherent contrast](cab-contrast.json) in each wire direction as a percentage of the independent ISO 100 mesh.

| Profile and crop | Locality | Envelope |
| --- | ---: | ---: |
| ISO 6400 left | 17.37 / 18.83 | 17.25 / 18.78 |
| ISO 6400 right | 31.43 / 33.04 | 31.38 / 32.93 |
| Station fit left | 21.35 / 24.60 | 21.37 / 25.01 |
| Station fit right | 32.59 / 36.35 | 32.62 / 36.59 |

### Guangzhou IFC

On DSCF5964 at +4 EV the helipad arc and braces are most distinct at [ISO 700](ifc-iso700.png) and fade at [1600](ifc-iso1600.png) and [2500](ifc-iso2500.png). Quality 2 keeps a little more of the left arc. The camera JPEG is darker. The western sky has faint mottling at 700 that smooths at higher conditioning. Blue-white points remain on the tower. No obvious swirls, tile pattern or strong tower halo stood out. Changing overlap from 128 to 160 px on the 512 px grid gave a peak difference of [72.33 DN16 RMS on the ISO 2500 helipad](grid.json) and [0.61 across the 12 open skies](open-sky-grid.json).

### Exact targets

In the [four matched crops](exact-comparison.png), bark fissures stay clear but grain and fur tips blend at ISO 12800, 0 EV. At ISO 6400, +3 EV, the Almaty domes lose thin spokes. Handorf’s clock and beams remain clear while brickwork looks uneven. In that order, sRGB PSNR is 30.15, 33.86, 27.84 and 26.61 dB versus 30.17, 33.91, 27.96 and 26.77 for Quality 2. The [separate Leica, Sony and GFX50R review](../../cross-camera-qualitative.md) does not cover Envelope.

The [triplets](triplets.json) below label Envelope as Unified GAT. The native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

## 102 MP export

Mean seconds on a GB10 from cached RAW through RGB16 TIFF, including I/O with a cached TensorRT engine. Quality ran before and after two candidate exports per scene. Repeated TIFF hashes matched within each pair. The timed policies differ from the numerical and visual reviews above.

| Tile / overlap | Cab DSCF3842 | Paired Quality | Platform DSCF3879 | Paired Quality |
| --- | ---: | ---: | ---: | ---: |
| [384 / 32](local32-engine.json) | [30.29](local32-cab.json) | [31.13](local32-cab.json) | [30.34](local32-platform.json) | [31.15](local32-platform.json) |
| [384 / 64](local-engine.json) | [36.26](local-cab.json) | [31.25](local-cab.json) | [36.55](local-platform.json) | [31.02](local-platform.json) |
| [1024 / 128](single-engine.json) | [40.54](single-cab.json) | [31.00](single-cab.json) | [40.48](single-platform.json) | [31.12](single-platform.json) |
| [Bounded 1024 / 64](bounded-engine.json) | [62.46](bounded-cab.json) | [31.95](bounded-cab.json) | [62.44](bounded-platform.json) | [31.00](bounded-platform.json) |

The fastest policy took 30.47 and 30.11 s on the cab and 30.64 and 30.03 s on the platform. The [512 / 64 trials](../nafnet-pilots/report.md) took 34.4 s at batch one and 37.5–37.6 s at batch four. GPU load varied during Locality’s trials, so the difference between runs cannot be attributed to the optical bound.

Both 384 px policies had zero far-strip response on the [isolated lamp](context.json). A 128 px grid shift changed the interior by 2.50 DN16 RMS with 32 px overlap and 2.41 with 64 px. In the [separate eager FP16 comparison](../nafnet-pilots/diagnostics.json) against 384 / 64, the largest helipad difference reached 57.51 DN16 RMS at 384 / 32 and 46.29 at 512 / 64. Open sky stayed below 0.56. These timing results alone cannot establish equivalent reconstruction quality.
