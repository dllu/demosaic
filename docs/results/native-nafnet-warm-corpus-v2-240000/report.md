# nafnet-warm-corpus-v2-240000

The 240,000-update EMA used 7,680,000 examples in 204.63 active training hours. The separate primary evaluation took 16.0 minutes. Checkpoint SHA256 `714bc1b6696c16961bd99ffa7c58f69ba740ca57d8a72491bc15d3f388df1ea6`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-warm` at 80,000 updates, SHA256 `9a55d847a76330133f6d5fd1191a5dabb65d994a9d75b2aea6be625b8d8d3955`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-warm-080000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.542 | +0.295 [+0.275, +0.316] | 416/427 | +0.799 |
| Known cameras | 53.785 | -0.552 [-1.089, -0.021] | 1/4 | -0.047 |
| Unseen cameras | 53.832 | -0.147 [-0.301, -0.003] | 2/5 | -0.016 |

The five ordinary-noise conditions average +0.079 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +1.162 |
| iso100-prior | +0.456 |
| iso1600-prior | +0.166 |
| iso12800-prior | -0.097 |
| shadows | -0.141 |
| highlights | +0.508 |
| legacy-noise | +0.010 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

## Native comparisons

Stage 1B updated the full network on 117,213 eligible corpus-v2 photos mixed with registered camera pairs, camera-linear data, PixelShift and flats. The simulated observations include a measured negative tail. The five ordinary photo conditions rose from 36.923 dB at 80k to 37.524 dB, beating Quality’s 37.445 dB. The camera means slipped against the parent. The shadow and highest-ISO rows still favor Quality.

The primary evaluation uses a single exposure, zero lens prior and CUDA IEEE FP32. The [fixed sensor-grid replay](fixed-run.json) uses the embedded field where available, registered noise profiles and the saved 512-pixel tile policy. The [calibrated plaque replay](calibrated-plaque.json) separately uses the frozen refined field. The original plaque receipt's `learner` string repeats the last plot label. Its checkpoint hash, linear array, plot and [registered detail](calibrated-plaque-detail.json) identify the evaluated EMA. The original receipt is preserved.

## Native inspection

Reviewed the 37 registered cases alongside the matched parent, Fast, Quality and the available photographic references. The [exact targets](exact-targets.png) show distinct bark cracks and the main fur tufts. Individual hairs against green, the small radial ornaments on the Almaty roof and the finest Handorf mortar joints still merge. The roof and masonry look rougher than Quality in smooth areas.

On [DSCF3689](calibrated-plaque.png) the six star transitions have a median 10–90% width of **4.09 px** and an RGB midpoint spread of **0.134 px**. Geometrically corrected Quality measures 4.13 px. The [profile](calibrated-star-row.png) has maximum bright overshoot of 1.49% on row 60 and 3.02% across the five inspected rows. The camera JPEG has a different tone curve. The date and star points remain soft, close to Quality. The subsequent [Stage 2 head](../native-nafnet-corpus-v2-optics-024000/report.md) improves separation but increases ringing.

On DSCF3879 the [platform board](platform.png) shows broad fence diamonds with uneven openings and a few colored points on foliage. Leaf edges and the building’s braces remain soft. The overcast sky looks smooth at normal contrast. The separate DSCF3842 [cab comparison](cab.png) shows more diagonal texture than Quality but still loses crossings, especially on the left. At +4 EV the nominal coherent contrast percentages are 17.9 / 21.7 on the left and 31.2 / 31.4 on the right. The station fit gives 19.4 / 22.9 and 28.9 / 30.9. The two original crops contain one dark speck at nominal ISO and 6 with the station fit, versus zero for Quality. [Both directions and profiles](cab-contrast.json) · [Speck counts](shadow-specks/vs-80k.json). The ISO 100 captures DSCF3880 and DSCF3835 differ in aperture and moving subjects. Both cab JPEGs and the independent exposures are visual references.

Guangzhou IFC DSCF5964 at +4 EV retains a faint helipad rim and braces beside the bright windows at [ISO 700](ifc-iso700.png). The rim fades at [1600](ifc-iso1600.png) and [2500](ifc-iso2500.png). The JPEG is darker. There is a faint light fringe and some blue at small lamps. I see isolated points at 700 and no obvious large swirls or repeating grid in open sky. Across the tested overlaps the largest [open-sky](open-sky-grid.json) RGB difference is 0.874 DN16 RMS, against 73.55 DN16 RMS on the [helipad](grid.json) at 2500. The tower and lights remain sensitive to tile placement.

[Interrupted wire test](crossing-leakage.json) · [Six-repeat noise results](confirm-snr.json) · [PSNR history](../../performance-history.md). The [next experiment](../../nafnet-detail.md) measures recovery of the changed wire separately from changes outside its footprint.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)
