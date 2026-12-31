# General28 at 12,000 updates

December 30, 2026. Training, numerical evaluation and [native inspection](review.json) are complete. Restoring two encoder blocks improved photo PSNR over [Generalbase](../native-nafnet-generalbase-012000/report.md). Shadow noise, missing mesh and the 30 s export target remain open. Keep [Quality 2](../../current-model.md) for general use.

## Training and evaluation

Experiment `native-nafnet-general28-012000` retains two more blocks in the final encoder of the [matched student](../nafnet-depth/report.md). Both start independently from [Directional 24k](../native-nafnet-directional-024000/report.md). They share the 96 px overlapping channel pooling, sensor conditioning, training-only Bayer loss, photo sampling and teacher fade. Batches of 24 contain 256 px examples through 10k and 320 px examples thereafter. The mix includes 3,944 corpus v2 photo updates alongside measured pairs, camera-linear data, PixelShift, repeated reads, flats, simulated wires and optics.

[Frozen source](training-source.tar.xz) · [Update log](updates.jsonl.gz) · [EMA binding](checkpoint.json) · [History](../../performance-history.md)

The 12,000-update EMA used 288,000 examples in 9.23 active training hours. The separate primary evaluation took 14.3 minutes. Checkpoint SHA256 `9af483392aa28c4c84e7777f1bdac6431239da2ebd23eb4d0fc2fdf74a7faa43`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-directional` at 24,000 updates, SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-directional-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.365 | +0.117 [+0.095, +0.138] | 333/427 | -0.180 |
| Known cameras | 54.004 | -0.333 [-0.830, +0.092] | 2/4 | +0.279 |
| Unseen cameras | 53.751 | -0.228 [-0.460, +0.005] | 1/5 | +0.111 |

The five ordinary-noise conditions average -0.057 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +0.854 |
| iso100-prior | +0.241 |
| iso1600-prior | +0.008 |
| iso12800-prior | -0.197 |
| shadows | -0.220 |
| highlights | +0.252 |
| legacy-noise | -0.117 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

[Paired with Generalbase](paired-generalbase.json), the full427 gain was 0.0374 dB with 408 source wins. The five ordinary conditions reached 37.388 dB, up 0.0300 dB with a paired 95% interval of +0.0250 to +0.0342 and 415 wins. The measured camera changes were −0.044 dB known and +0.011 unseen. Both camera intervals include zero. These panels use CUDA IEEE FP32 with zero lens prior. The fitted Quality 2 policy has no matching full score.

At high noise the [512-source repeat panel](confirm-snr.json) lost 1.31 dB of repeat SNR and 0.39 dB of total SNR against Quality. Only eight source means improved on repeat SNR. This motivates the [brightness and texture comparison](../nafnet-refinement/report.md). The [physical and bounded targets](target-domains.json) remain separate.

## Native comparisons

I inspected [all 37 cases](fixed-run.json) against Directional, Generalbase and the public modes. General28 used CUDA FP16 at 512 px with 128 px overlap, batch two and automatic embedded lens data. Each comparison keeps the native coordinates, conditioning and display exposure fixed across model outputs. The [review bindings](review.json) record each policy, including fitted Quality 2 on CPU. The Leica, Sony and GFX50R gallery is unchanged.

### Ochanomizu fences

The [platform board](platform-comparison.png) shows DSCF3879 at +2 EV. Sky stays smooth, the beam is distinct and diagonal braces soften. Leaves merge in shadow. The lower chain links lose separation near the rail compared with Quality. A small green point persists.

In [DSCF3842 at +4 EV](cab-comparison.png), more of the right mesh is visible than in Fast. The upper left crossings still break up near the post. A blue point and patchy color remain even though the [four dark speck checks](shadow-specks/cab-specks.json) flagged zero components. [Both camera JPEGs](cab.png) and the ISO 100 DSCF3835 and DSCF3880 exposures are qualitative references. Aperture and moving subjects differ.

[Contrast relative to the independent reference](cab-contrast.json) is given in percent for two wire directions. The 160 px left and right crops begin at (806, 6489) and (1026, 6449). All four nominal measurements improved against Generalbase and all four station-fit measurements fell.

| Profile and region | Generalbase | General28 |
| --- | ---: | ---: |
| ISO 6400 left | 11.73 / 12.03 | 14.68 / 16.15 |
| ISO 6400 right | 32.49 / 27.75 | 33.70 / 31.59 |
| Station fit left | 20.32 / 20.76 | 18.29 / 19.18 |
| Station fit right | 34.95 / 34.10 | 34.39 / 33.58 |

On [96 simulated crossings](crossing-leakage.json), the response 48–96 px from an edit rose to 1.022 DN16 RMS from 0.810 for Generalbase. Directional reached 3.348. The stronger nominal contrast comes with more leakage than in the 26-block control.

### Union Pacific plaque

[DSCF3689 at +2 EV](plaque.png) retains sharp tips and close RGB alignment. The [embedded lens profile](embedded-plaque/plaque-profiles.json) gives a 2.516 px transition width, 0.087 px midpoint spread and 4.23% worst bright overshoot across five rows. With the [fixed calibrated field](calibrated-plaque.png), width narrows to 2.436 px and spread to 0.052 px. [Row 60](calibrated-star-row.png) peaks at 1.41%, but the red channel at the second edge on row 62 reaches 6.86%. Directional gives 2.680 px, 0.064 px and 5.44% worst overshoot under the same calibration. Fine lettering remains softer than the camera JPEG.

### Guangzhou IFC and exact targets

At +4 EV the outer helipad arcs fade as conditioning rises from ISO 700 through 1600 to 2500. Blue rims remain around some tower lights. I saw no obvious broad halo, grid pattern or sky swirls. With tile placement varied, [helipad differences](grid.json) reached 15.09 DN16 RMS and [open sky differences](open-sky-grid.json) reached 0.95.

On the [exact targets](exact-comparison.png), bark fissures and timber framing are distinct. Individual hairs merge, Almaty roof spokes fade and Handorf mortar lines become irregular. The [fixed registry](../../../configs/fixed-qualitative.json) specifies the original coordinates and exposures.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## 102 MP export

The [384/32 TensorRT engine](local32-engine.json) used 850 tiles per image on the GB10. Two exports per scene with optical CUDA Graph replay averaged [30.65 s on the cab](local32-graph-cab.json) and [30.61 s on the platform](local32-graph-platform.json). Including CLI startup and exit, the averages were 31.19 and 31.17 s. Without replay the CLI took [33.68 s](local32-cab.json) and [34.24 s](local32-platform.json). Each scene gave identical RGB16 files across both paths. The [context probes](context.json) cover lamp transfer and origin shifts. Fixed native review at the timed geometry is queued separately from the 512/128 results above.
