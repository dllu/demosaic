# NAFNet detail reconstruction at 72k

Experiment `native-nafnet-detail-072000`. Reviewed December 22, 2026.

The 72,000-update EMA used 2,304,000 examples in 51.02 active training hours. The separate primary evaluation took 16.1 minutes. Checkpoint SHA256 `feecb263be1092ca8764f5dbb2b5907f459c8c0ad3daece52503be6bfe6b21e8`.

The photo manifest SHA256 is `63a99be8061d935811b8f2eb4546da69483f555a1748264ee5579ed985ec5d83`. The immediate parent is `nafnet-corpus-v2-optics` at 24,000 updates, SHA256 `36fd164291490f62a4ec40cfef9bd8be32599b8e46761066fdec4fdca1ef8853`.

Starting from [Stage 2](../native-nafnet-corpus-v2-optics-024000/report.md), the run updated the reconstruction network and froze the optical head. The recipe mixes the 117,213-photo corpus-v2 split with 277 camera-linear caches, measured pairs, PixelShift and flat fields. Among photo updates, 22% probability selects four independent reads of one scene and 18% selects paired strand changes. The model discounts extreme sub-black observations. See the [schedule](../../nafnet-detail.md#local-run), [checkpoint](checkpoint.json) and [frozen source](training-source.tar.xz).

**The gain is concentrated in difficult details.** The full photo change versus Stage 2 is +0.00233 dB, with a paired 95% interval of −0.00111 to +0.00570 and 202 wins in 427 source means. The known-camera change spans −0.227 to +0.052 dB and the unseen change spans −0.365 to −0.017 dB. Those panels contain just four and five scenes. The earlier [small development check](../../nafnet-detail.md) did not predict the camera regression.

## Matched numerical panels

The primary evaluation uses one exposure, zero lens prior and CUDA IEEE FP32. The comparison reference is the original Quality. The corrected Quality 2 policy has a [separate visual review](../quality2-preview/report.md) and no full-panel measurement. [PSNR history](../../performance-history.md)

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs native-nafnet-corpus-v2-optics-024000 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.545 | +0.297 [+0.278, +0.318] | 416/427 | +0.002 |
| Known cameras | 53.725 | -0.612 [-1.316, -0.014] | 1/4 | -0.060 |
| Unseen cameras | 53.640 | -0.339 [-0.649, -0.029] | 2/5 | -0.192 |

The five ordinary-noise conditions average +0.088 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | +1.147 |
| iso100-prior | +0.448 |
| iso1600-prior | +0.168 |
| iso12800-prior | -0.078 |
| shadows | -0.116 |
| highlights | +0.493 |
| legacy-noise | +0.020 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

## Native comparisons

Training, all three numerical panels and visual inspection of all 37 registered cases are complete. The [fixed replay](fixed-run.json) uses CUDA FP16, 512 px tiles, 128 px overlap, batch two and embedded lens data where available. The refined plaque uses a separate frozen full-frame calibration. The older [six-model gallery](../../comparisons/unified-stage2/README.md) identifies the original release controls.

### Noise and fine structure

The five ordinary conditions improve 0.00936 dB versus Stage 2. After averaging four Bayer patterns per source, shadows improve on 417/427 photos (+0.02502 dB) and ISO 12800 on 396/427 (+0.01889 dB). Both remain behind Quality. ISO 100, highlights and ADC-only lose 0.009, 0.015 and 0.016 dB. [Detail observations](primary-rows.jsonl.gz) · [Stage 2 observations](../native-nafnet-corpus-v2-optics-024000/primary-rows.jsonl.gz)

In the separate [six-read test](confirm-snr.json), high-noise repeat SNR moves from 1.168 to 1.112 dB below Quality. This is a small reduction in output variability. On [interrupted wires](crossing-leakage.json), mean signed response on the intact strand rises from 0.490 to 0.545. Changing the wire also causes a larger change 48–96 px away, from 2.75 to 3.35 DN16 RMS. Stronger wire response comes with more leakage. [Stage 2 control](../native-nafnet-corpus-v2-optics-024000/crossing-leakage.json)

### Native review

On the [cab comparison](../native-nafnet-directional-024000/cab-comparison.png) both directions improve under both noise profiles in each ROI. [Coherent contrast](cab-contrast.json) reaches 18.9–37.5% of the independent ISO 100 reference, up from 17.9–31.4%. The diamond pattern is easier to follow on the right than in Stage 2 or the [Quality 2 control](../quality2-preview/report.md#dark-spots-and-mesh). On the left the support is distinct but many crossings dissolve into colored flecks. No region reaches the 40% goal. [Zero dark detections](shadow-specks/vs-80k.json) across the four cases match the corrected Quality 2 result. A bright point remains.

On [DSCF3879](platform.png) the sky is even and chain-link diamonds remain recognizable. Crossings near the bottom vary in strength. Foliage still merges and diagonal braces are softer than in the independent DSCF3880 exposure. Original Quality draws a more regular coarse fence. On the [exact targets](exact-targets.png), bark cracks and fur clumps survive while the finest hairs, rooftop ornament and brick joints remain soft or uneven. Display PSNR changes versus Stage 2 are +0.003, +0.011, +0.014 and +0.062 dB respectively. The two optical targets below lose individual flower seeds and fine roof texture.

On DSCF3689 at +2 EV, embedded calibration leaves thin colored borders on the date and stars. [RGB midpoint spread](embedded-plaque/plaque-profiles.json) is 0.480 px. The [same refined field](calibrated-plaque.png) as Stage 2 reduces it to 0.089 px, with 2.86 px median 10–90% width versus 2.84 px for Stage 2. Peak bright overshoot is 2.36% on row 60 and 5.29% over rows 58–62. The [following directional pass](../native-nafnet-directional-024000/report.md) sharpens these transitions.

At +4 EV the IFC rim and braces are clearest at ISO 700. They fade at 1600 and 2500, with less sky texture. The JPEG shows the same supports more faintly. The four open-sky tiles show faint mottling and isolated points at 700, without a conspicuous repeating swirl. No broad halo stands out along the tower. Changing overlap from 128 to 144 or 160 gives up to 64.73 DN16 RMS change on the [helipad](grid.json) near bright windows and 0.76 in [open sky](open-sky-grid.json).

### 102 MP export

On GB10 the bounded TensorRT path took 65.48–66.21 s for an RGB16 TIFF ([cab](bounded-cab.json), [platform](bounded-platform.json)). The experimental single pass with 384 px tiles took 39.58–40.27 s ([cab](local-cab.json), [platform](local-platform.json)). Both ranges cover two runs per scene, including decode and write, excluding engine construction. The [isolated lamp test](context.json) found zero change in the far strip with either layout. Shifting the local tile origin still changes the interior by 2.37 DN16 RMS.

### Exact optical targets

The [native triplets](triplets.json) use exact integrated synthetic sensor targets. The Unified GAT column shows this endpoint. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)
