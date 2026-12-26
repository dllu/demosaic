# NAFNet Locality at 12k

Experiment `native-nafnet-locality-012000`. Training finished December 26, 2026 at 12:28 Pacific. All three numerical panels and visual inspection of all 37 fixed cases are complete.

**The extra loss modestly suppresses false responses at wire crossings but also weakens intact wires.** Compared with Bands, the distant response drops 1.8% and intact wire transfer falls 0.7%. The native cab crops remain very similar. Keep [Quality 2](../quality2-preview/report.md) for everyday use.

## What changed

The [26-block student](../../nafnet-detail.md#selective-students) keeps the early encoders and all decoders. It starts from the [Directional 24k EMA](../native-nafnet-directional-024000/report.md), which supplies output targets and features at the last encoder and bottleneck. It also learns from direct targets.

[Bands 12k](../native-nafnet-bands-012000/report.md) is the matched experiment. Both runs simulate Bayer-phase, row and column offsets on repeat exposures. Locality adds a penalty for a false response to a strand edit. It scores four distance ranges separately so pixels near the edit cannot dominate the loss. The extra term applies on 1,242 strand updates (29,808 examples). The logged batch type, patch size and learning rate matched Bands at each of the 12,000 steps. Both runs used fresh optimizers with the same seed. [Source](training-source.tar.xz) · [Updates](updates.jsonl.gz)

## Training

The 12,000-update EMA used 288,000 examples in 9.36 active training hours. The separate primary evaluation took 15.0 minutes. Checkpoint SHA256 `3d3cc5817b2db04bf8a7f4e45ddcc7e064c527e92ca728f47f3a3602ce20cdbb`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

The corpus-v2 split contains 117,213 photographs and 277 approved camera-linear caches. The mix includes measured pairs, PixelShift, repeats, strands and flat fields. One batch in four uses simulated optics. Each update uses 24 examples at 256 px through 10k, then 320 px for the last 2k. [EMA receipt](checkpoint.json) · [Training recipe](training.json)

## Matched numerical panels

The [standalone EMA](primary.json) used zero lens prior and CUDA IEEE FP32 on 11,956 photo observations and 162 measured camera crops. Quality is the benchmark. The recommended [Quality 2 policy](../quality2-preview/report.md) has native controls but lacks comparable full-panel scores. [PSNR history](../../performance-history.md)

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.399 | +0.151 [+0.132, +0.171] | 353/427 | -0.146 |
| Known cameras | 54.128 | -0.209 [-0.784, +0.254] | 2/4 | +0.403 |
| Unseen cameras | 53.811 | -0.167 [-0.375, +0.002] | 1/5 | +0.172 |

With ADC-only and highlights excluded, [8,540 ordinary observations](ordinary.json) give **37.408 dB** versus 37.445 for Quality and 37.533 for Directional. Locality wins 170/427 source means against Quality and none against Directional. Its gap to Quality is −0.037 dB (paired 95% interval −0.051 to −0.023). Low ISO helps the average, while shadows and ISO 12800 remain weak.

Against Bands, Locality loses 0.0003 dB on the seven-condition photo panel and gains 0.0094 dB on known cameras and 0.0085 dB on unseen cameras. The camera panels contain just four and five scenes. Both include a regression on at least one scene. On the [separate PixelShift test](pixelshift.json), sRGB PSNR differs from Bands by less than 0.005 dB in each of four noise conditions.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.918 |
| iso100-prior | +0.272 |
| iso1600-prior | +0.037 |
| iso12800-prior | -0.188 |
| shadows | -0.219 |
| highlights | +0.326 |
| legacy-noise | -0.088 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

On the [repeat test](confirm-snr.json), Locality trails Quality in repeat SNR by 0.75, 0.87 and 1.15 dB at low, middle and high noise. It also leaves more fine variation on [flat fields](flat-nulls.json). Mean high-frequency green RMS is 9.01 DN16 versus 9.07 for Bands and 3.91 for Quality. The additional strand loss has little effect on this weakness.

With supplied calibration, linear PSNR reaches 35.016 dB on 128 held-out simulated sharp photos and 54.265 on 48 procedural targets. Directional scored 34.852 and 54.014. Bands scored 35.026 and 54.273.

## Wire leakage

Each paired test changes a texture on one side of a boundary. The Bayer samples outside its support stay identical. In the [crossing test](crossing-leakage.png) an independent wire continues through the boundary. A smaller change on the unedited side is better. The table reports mean RMS changes in linear DN16 across 96 matched pairs, with paired 95% intervals for the change from Bands.

| Distance | Quality | Bands | Locality | Locality minus Bands |
| --- | ---: | ---: | ---: | ---: |
| 6–12 px | 8.382 | 9.793 | 9.564 | −0.229 [−0.282, −0.180] |
| 12–24 px | 5.865 | 7.294 | 7.131 | −0.163 [−0.202, −0.127] |
| 24–48 px | 3.360 | 4.487 | 4.398 | −0.089 [−0.114, −0.066] |
| 48–96 px | 1.340 | 2.228 | 2.188 | −0.041 [−0.055, −0.028] |

Locality reduces the most distant response in 67 of 96 cases. The mean falls by 1.8% versus Bands. Directional measured 3.35 DN16. The response to an intact wire also weakens from 0.5052 to 0.5017 (−0.7%), between Quality’s 0.478 and Directional’s 0.545. RMS error on the intact portion rises from 55.23 to 55.57 DN16. The small reduction in leakage comes with a loss of true signal.

On the [second test](boundary-leakage.png), both wire families end at the boundary. The distant change barely moves (2.5856 to 2.5855 DN16), while the high-frequency component measured only on the exterior increases from 1.848 to 1.867. This limits the evidence for a general improvement. Intervals describe these simulated cases and exclude variation from retraining.

[Crossings](crossing-leakage.json) · [Boundaries](boundary-leakage.json) · [Paired results](paired-leakage.json) · [Reproduce the comparison](compare_leakage.py)

## Native comparisons

Inspected all [37 registered cases](fixed-run.json) with the full sensor grid and the frozen observations, coordinates, conditioning and exposure. Locality used CUDA FP16, 512 px tiles, 128 px overlap, batch two and embedded lens data where available. The matched boards include Bands, Compact, Directional, Fast, Quality and the preferred Quality 2 with its fitted lens policy in CPU FP32. [Review record](review.json) · [Reference and image hashes](fixed.json)

### Ochanomizu fences

The [platform comparison](platform-comparison.png) uses DSCF3879 at ISO 6400 with the station fit and +2 EV. Locality keeps the chain-link diamonds and a smooth overcast sky. The lower crossings are uneven, with a green point near the rail. Leaves merge and the building’s truss diagonals soften. The result looks close to Bands and Quality 2.

On DSCF3842 at +4 EV, the right mesh remains easier to follow than with Quality or Fast. Many openings left of the post are missing, with patches of green and violet and a bright blue point near the bottom. Locality and Bands look nearly identical. The [dark-speck replay](shadow-specks/vs-80k.json) flagged zero across all four cases. The [cab board and both camera JPEGs](cab.png) use two 160 × 160 regions starting at (806, 6489) and (1026, 6449). The independent ISO 100 references DSCF3835 and DSCF3880 differ in aperture, exposure time and moving subjects. Use them for visual comparisons only.

![Both native cab regions at nominal ISO 6400 and station conditioning alongside matched controls](cab-comparison.png)

[Coherent contrast](cab-contrast.json) in the two wire directions as percentages of the independent ISO 100 mesh. Under the station fit both directions weaken slightly versus Bands. The nominal changes go in opposite directions.

| Profile and crop | Directional | Bands | Locality |
| --- | ---: | ---: | ---: |
| ISO 6400 left | 18.64 / 24.56 | 17.40 / 18.68 | 17.37 / 18.83 |
| ISO 6400 right | 32.86 / 36.88 | 31.60 / 32.86 | 31.43 / 33.04 |
| Station fit left | 23.05 / 26.89 | 21.79 / 24.96 | 21.35 / 24.60 |
| Station fit right | 32.26 / 37.11 | 33.26 / 36.71 | 32.59 / 36.35 |

### Union Pacific plaque

At +2 EV, [DSCF3689 and the registered camera JPEG](plaque.png) show legible stars and date. Locality leaves a narrow colored edge on the white border, uneven shading between stars and merged lettering on the shields. The JPEG has different contrast and sharpening. With [embedded calibration](embedded-plaque/plaque-profiles.json) the median RGB midpoint spread is 0.280 px, matching Bands and narrower than Directional’s 0.393 px.

With the [same refined lens field](calibrated-plaque.png), the median linear 10–90% transition across [six star edges](calibrated-star-row.png) on sensor row 3601 is 2.59 px versus 2.59 for Bands and 2.68 for Directional. RGB midpoint spread is 0.064 px. Maximum bright overshoot reaches 2.61% on that row and 5.76% across rows 58–62. The latter improves slightly over 5.85% for Bands but exceeds Directional’s 5.44% and the 1% goal. [Linear edge measurements](calibrated-plaque.json)

### Guangzhou IFC

On DSCF5964 at +4 EV the helipad rim is most distinct at [ISO 700](ifc-iso700.png). The left arc and braces fade at [1600](ifc-iso1600.png) and [2500](ifc-iso2500.png). Quality 2 retains a little more of the arc. The independently processed JPEG is darker. The four open-sky regions show faint mottling in the west at 700 and appear smoother at higher conditioning. No conspicuous swirls or bright halo stand out along the tower.

Changing overlap from 128 to 160 px produced the [largest shift on the ISO 2500 helipad](grid.json) at 72.33 DN16 RMS. The [open sky](open-sky-grid.json) peaked at 0.60 DN16 RMS across the tested grids.

### Exact targets

The [native exact targets](exact-comparison.png) show clear fissures in bark and a soft outer edge on the fur at ISO 12800 and 0 EV. Fine hairs blend. At ISO 6400 and +3 EV the Almaty domes keep their outlines but lose repeating detail. The clock and beams survive on Handorf’s façade. The mortar and lettering look less regular than in Quality. The [separate Leica, Sony and GFX50R panel](../../cross-camera-qualitative.md) has yet to include Locality.

The [two triplets](triplets.json) use exact integrated sensor targets. Unified GAT denotes Locality. It reduces the strong color errors in the noisy input. Individual flower seeds and roof tiles still blur, with a faint colored rim on the dormer.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

## 102 MP export

Each cell gives mean seconds from RAW to RGB16 TIFF on the GB10, including I/O with a cached TensorRT engine. Quality ran before and after two Locality exports. Within each pair the checksums matched. These policies differ from the 512/128 native review above.

| Policy (tile / overlap) | Cab DSCF3842 | Paired Quality | Platform DSCF3879 | Paired Quality |
| --- | ---: | ---: | ---: | ---: |
| [384 / 32](local32-engine.json) | [41.84](local32-cab.json) | [48.15](local32-cab.json) | [50.74](local32-platform.json) | [48.92](local32-platform.json) |
| [384 / 64](local-engine.json) | [41.14](local-cab.json) | [37.55](local-cab.json) | [44.22](local-platform.json) | [35.38](local-platform.json) |
| [1024 / 128](single-engine.json) | [46.96](single-cab.json) | [35.47](single-cab.json) | [45.83](single-platform.json) | [35.12](single-platform.json) |
| [Bounded 1024 / 64](bounded-engine.json) | [87.77](bounded-cab.json) | [42.75](bounded-cab.json) | [71.22](bounded-platform.json) | [36.40](bounded-platform.json) |

No run reached 30 s. Other GPU workloads were active during the last trials, and the paired Quality means range from 35.12 to 48.92 s. The timings cannot establish a model slowdown relative to [Bands](../native-nafnet-bands-012000/report.md#102-mp-export).

Both 384 px policies had zero far-strip response to the [isolated lamp](context.json). Moving the grid by 128 px changed the interior by 2.46 DN16 RMS at overlap 32 and 2.38 at overlap 64. The 1024 px single pass had 0.25 DN16 RMS distant response. The benchmark does not establish parity on real seams.
