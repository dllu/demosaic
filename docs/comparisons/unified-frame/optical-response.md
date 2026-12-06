# How much sharpness does a measured lens width recover?

Fitting 1,152 coefficients inside the existing encoder makes the unified model respond more accurately to a supplied optical point-spread function (PSF). On 27 previously unseen photographs with mean PSF width above 0.45 sensor pixels, the fitted model gains 0.136 dB over its 8k parent on the sharper ground truth. Restricting that response to neighborhoods with measured Bayer variation above the sensor noise retains a gain of **0.125 dB** (95% paired interval +0.028 to +0.207) and reduces its response on flat fields. Fourfold amplification introduces edge reversals on the Union Pacific sign. [Confirmation measurements](../../results/unified-optical-response/confirmation.json) · [Source selection](../../results/unified-optical-response/confirmation-plan.json)

## Identical sensor observations with two known targets

A photographed surface and a more sharply focused version can produce identical detector expectations under different lenses. We make such pairs explicitly. One target is the pixel-integrated photograph before the simulated lens blur. The other incorporates the blur before integration. Both reconstructions receive the same noisy Bayer codes, CFA, CA, color transform and clipping information. Only the supplied PSF width changes. We measure the output change projected onto the exact target change. An ideal reconstruction would recover 100%. For constant targets we measure the RMS output change in 16-bit linear codes. [Training source and checkpoint](../../results/psf-channel-8800/checkpoint.json) · [Measurement code](../../results/unified-optical-response/measure-confirmation.py)

The 8k parent uses the continuous-noise camera model. An 800-update fit changes three PSF input columns at two resolutions, with the remainder of the 33M-parameter model held fixed. It uses training QI photographs, shaded boundaries and flat patches. The final weights average successive 100-update snapshots. The fit adds 3,200 detector examples and 431.37 L4 training seconds to the inherited 64,000 examples and 7,938.35 seconds. EMA SHA256 `8fe06593a7737fb011573560b2d1c218289f6d2ec5e4a2fc7935ec1999ff7258`. The protected sign, platform, cab mesh and helipad are used only in evaluation. [Training receipt](../../results/psf-channel-8800/training.json) · [Snapshot averaging and affected tensors](../../results/psf-channel-8800/composition.json)

The original check used 44 photographs above the width threshold out of a 72-source set. Confirmation used 48 disjoint sources, including 27 above the threshold. Each photograph has two sensor-noise settings. Twelve also have a constant-color control at both settings. Intervals resample whole photographs. The 48-source response pools signal and projection before division so a nearly invisible blur cannot dominate the score. [First measurements](../../results/unified-optical-response/selection.json) · [Paired analysis](../../results/unified-optical-response/summarize-confirmation.py)

| Model or inference setting | Response on first 44 | Response on new 27 | Response pooled over all 48 | Sharp PSNR gain on new 27 | Flat median change on new set |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous-noise parent, 8k | 3.74% | 2.75% | 2.81% | reference | 7.86 DN16 |
| Fitted encoder | 7.66% | 6.90% | 7.81% | +0.136 dB | 14.45 DN16 |
| Fitted, noise-gated | 7.53% | 6.83% | 7.73% | +0.125 dB | 6.79 DN16 |
| Fitted, noise-gated 4× | 19.02% | 18.15% | 23.37% | +0.062 dB | 6.91 DN16 |
| Packaged Unified V7 | — | 25.00% | 21.41% | +1.374 dB | 4.76 DN16 |

The fitted variants reproduce the parent output exactly when the supplied blur is zero. The 4× variant's sharp-target gain has a wide interval of −0.349 to +0.412 dB. On nearly level shoulders of high-contrast photographic edges, it increases mean excursion beyond the true local range by 0.267 percentage points of edge contrast (95% interval +0.074 to +0.533). The corresponding increase at 1× is 0.027 points (−0.001 to +0.062). On the ordinary blind inference path, the fitted 8.8k model scores 37.243 dB on 427 photographs and 54.342 / 53.612 dB on known / unseen cameras. Quality scores 37.247 and 54.337 / 53.978 dB. [Full panels, cab mesh, sky and exact targets](photo-variance-phase.md) [Source-bound inference code](../../results/unified-optical-response/inference-sources.tar.xz) · [Parent and comparison weights](../../results/unified-optical-response/confirmation.json)

## Native photographic comparisons

These two 96 × 96 crops show noisy Malvar, the 8k parent, the fitted encoder and the exact synthetic lens target. Display transforms and native coordinates match across each row. The column fluting and face remain softer than their targets, including at the eyelashes. [QI source IDs, crop coordinates, weights, seed, exposure and noise](../../results/psf-channel-8800/conditioned-crops.json)

![Stone carving, noisy, parent, fitted and exact sharp target](../../results/psf-channel-8800/conditioned-1.png)

![Portrait, noisy, parent, fitted and exact sharp target](../../results/psf-channel-8800/conditioned-2.png)

The original DSCF3689 Bayer crop begins at sensor (8780, 3541) and measures 475 × 244 pixels. The native subcrops below use +2 EV, identical registered coordinates, the same full-frame fitted lateral CA, shot coefficient 0.000060672 and zero read coefficient. The RGB PSF widths come from the aperture and pixel pitch. The camera JPEG supplies an independent rendered reference. The exact sharp shape and shading of the embossed stars are unknown. [Crop and input hashes](../../results/unified-optical-response/plaque-native.json) · [Original fitted-field comparison with geometric Quality](full-sensor-registration.md)

![Native stars, lettering and shield across four encoder settings, Unified V7 and camera JPEG](../../results/unified-optical-response/plaque-native.png)

| Plaque at the fitted field | Median 10–90% width | Median RGB midpoint spread | Maximum bright overshoot | Maximum reversal |
| --- | ---: | ---: | ---: | ---: |
| 8k parent | 3.825 px | 0.106 px | 1.55% | 0% |
| Fitted encoder | 3.716 px | 0.096 px | 1.53% | 0% |
| Fitted, noise-gated | 3.717 px | 0.096 px | 1.53% | 0% |
| Fitted, noise-gated 4× | 3.560 px | 0.095 px | 1.55% | 7.00% |
| Packaged Unified V7 | 2.439 px | 0.025 px | 0.47% | 0% |

The widths summarize the six crossings and three color channels on registered row 60. The white rim, small numerals and gold strokes still appear softer than V7. Wreath needles merge in all four warm-start variants. Raising the supplied PSF width above its diffraction estimate produces additional reversals. The measured geometric Quality width is 4.125 px. Each unified result here exceeds half that width. [Full profile sweep, verification rows and regional measurements](../../results/unified-optical-response/plaque-sweeps.json.gz)
