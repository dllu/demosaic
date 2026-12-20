# nafnet-corpus-v2-optics-024000

The 24,000-update EMA used 384,000 examples in 2.55 active training hours. The separate primary evaluation took 16.1 minutes. Checkpoint SHA256 `36fd164291490f62a4ec40cfef9bd8be32599b8e46761066fdec4fdca1ef8853`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-warm-corpus-v2` at 240,000 updates, SHA256 `714bc1b6696c16961bd99ffa7c58f69ba740ca57d8a72491bc15d3f388df1ea6`.

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-warm-corpus-v2-240000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.542 | +0.295 [+0.275, +0.316] | 416/427 | +0.000 |
| Known cameras | 53.785 | -0.552 [-1.089, -0.021] | 1/4 | +0.000 |
| Unseen cameras | 53.832 | -0.147 [-0.301, -0.003] | 2/5 | +0.000 |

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

Stage 2 froze the full Stage 1B network and trained the local derivative head on matched Gaussian and circular-pupil optical pairs. The canonical panels supply no lens field or blur width, so the new head cannot change those predictions. The five ordinary photo conditions remain at 37.524 dB versus 37.445 dB for Quality. High ISO, shadows and both real-camera panels still favor Quality. The fresh 128-photo optical panel supplies the displacement field without blur widths. It scores 35.298 dB versus 35.533 dB for Quality with geometric correction. The calibrated plaque below supplies both field and width.

The primary evaluation uses a single exposure, zero lens prior and CUDA IEEE FP32. The [fixed sensor-grid replay](fixed-run.json) uses the embedded field where available, registered noise profiles and the saved 512-pixel tile policy. The [calibrated plaque replay](calibrated-plaque.json) separately uses the frozen refined field. The original plaque receipt's `learner` string repeats the last plot label. Its checkpoint hash, linear array, plot and [registered detail](calibrated-plaque-detail.json) identify the evaluated EMA. The original receipt is preserved.

## Native inspection

Reviewed the 37 registered cases alongside the matched parent, Fast, Quality and the available photographic references. The [exact targets](exact-targets.png) show distinct bark cracks and the main fur tufts. Individual hairs against green, the small radial ornaments on the Almaty roof and the finest Handorf mortar joints still merge. The roof and masonry look rougher than Quality in smooth areas.

On [DSCF3689](calibrated-plaque.png) the six star transitions have a median 10–90% width of **2.84 px** and an RGB midpoint spread of **0.083 px**. Geometrically corrected Quality measures 4.13 px. The [profile](calibrated-star-row.png) has maximum bright overshoot of 2.19% on row 60 and 5.77% across the five inspected rows. The camera JPEG has a different tone curve. The date, shield lettering and star tips separate better than in Stage 1B. The larger bright-side reversals in neighboring rows matter even with the improved RGB alignment.

On DSCF3879 the [platform board](platform.png) shows broad fence diamonds with uneven openings and a few colored points on foliage. Leaf edges and the building’s braces remain soft. The overcast sky looks smooth at normal contrast. The separate DSCF3842 [cab comparison](cab.png) shows more diagonal texture than Quality but still loses crossings, especially on the left. At +4 EV the nominal coherent contrast percentages are 17.9 / 21.6 on the left and 31.1 / 31.4 on the right. The station fit gives 19.4 / 22.9 and 29.0 / 30.9. The two original crops contain one dark speck at nominal ISO and 4 with the station fit, versus zero for Quality. [Both directions and profiles](cab-contrast.json) · [Speck counts](shadow-specks/vs-80k.json). The ISO 100 captures DSCF3880 and DSCF3835 differ in aperture and moving subjects. Both cab JPEGs and the independent exposures are visual references.

Guangzhou IFC DSCF5964 at +4 EV retains a faint helipad rim and braces beside the bright windows at [ISO 700](ifc-iso700.png). The rim fades at [1600](ifc-iso1600.png) and [2500](ifc-iso2500.png). The JPEG is darker. There is a faint light fringe and some blue at small lamps. I see isolated points at 700 and no obvious large swirls or repeating grid in open sky. Across the tested overlaps the largest [open-sky](open-sky-grid.json) RGB difference is 0.873 DN16 RMS, against 74.77 DN16 RMS on the [helipad](grid.json) at 2500. The tower and lights remain sensitive to tile placement.

[Interrupted wire test](crossing-leakage.json) · [Six-repeat noise results](confirm-snr.json) · [PSNR history](../../performance-history.md). The [next experiment](../../nafnet-detail.md) measures recovery of the changed wire separately from changes outside its footprint.

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)

## Supplying the simulated lens width

The [calibrated replay](calibrated-optics/optical.json) reproduced every original row on the 128 validation photographs and 48 procedural controls. With a common sharper target, supplying the simulator's width as well as the CA field raises mean photo linear PSNR from 34.042 to **34.678 dB**. Geometrically corrected Quality measures 34.298 dB. Gradient MAE falls from 1149 to 1121 DN16. On the procedural controls, supplying the width decreases PSNR from 54.066 to 53.823 dB. These figures use known simulated optics. The ordinary-photo and camera panels above remain unchanged.

## GB10 speed and spatial support

Each row uses two fresh CLI exports of a cached full-frame GFX100S RAW per mode, alternating Quality, NAFNet, NAFNet, Quality. Each TIFF contains 11,662 × 8,746 pixels with three unsigned 16-bit channels. Both repeats of a given method and policy matched byte for byte. Build time is excluded. The sensor stem, reconstruction skip and inverse transform use FP32, with TensorRT FP16 inside the network. These are separate policies. Their pixels can differ.

| Input and policy | NAFNet export timer (s) | NAFNet process wall (s) | Quality export timer (s) |
| --- | ---: | ---: | ---: |
| [Cab, bounded](gb10/baseline-cab.json) | 66.51 / 66.46 | 67.05 / 66.97 | 34.32 / 32.89 |
| [Platform, bounded](gb10/baseline-platform.json) | 65.95 / 67.03 | 66.48 / 67.60 | 32.55 / 32.69 |
| [Cab, single 1024](gb10/single-cab.json) | 44.88 / 39.61 | 45.45 / 40.17 | 41.67 / 32.48 |
| [Cab, local 384](gb10/local-cab.json) | 38.21 / 38.35 | 38.74 / 38.91 | 32.60 / 32.38 |

The [original engine](gb10/baseline-engine.json) uses 130 sensor tiles and 2,080 overlapping hidden patches. The [large engine](gb10/single-engine.json) uses one network pass per 1024² tile with stride 896. The [local engine](gb10/local-engine.json) uses 1,036 sensor tiles of 384², stride 320, with feathered edges and one network pass each. Their worst RMS differences against FP32 under **each layout's own geometry** were 0.000592, 0.000590 and 0.000585 respectively.

The [lamp and shifted-grid control](gb10/context-all.json) inserts a saturated 16² square centered at (64,64) in a shared noisy dark field. In columns 384 onward, the bounded and local paths give zero change. The 1024 path shifts the strip by 0.269 DN16 RMS, reaching 4.35 DN16 locally. Translating the grid by 128 pixels changes interior RGB by 3.62, 0.85 and 2.46 DN16 RMS respectively for bounded, 1024 and local. Local 384 is the better speed candidate here. This test does not establish zero leakage in general. Both experimental paths still need full native review and photo-panel comparison before a default change. Their platform timing remains unmeasured for this EMA.

The [next training stage](../../nafnet-detail.md) targets scene detail, read-noise tails and a smaller network. The shipping modes are unchanged.
