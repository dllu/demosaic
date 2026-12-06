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

## Curvature and native encoder detail

The 8.8k profile fit penalizes reversals against gradients measured on the sharp **training** photographs. It changes 1,152 optical conditioning coefficients in the 8k decoder. The matched blind primary replay gives 37.243 dB on 427 photos and 54.341 / 53.608 dB on known / unseen cameras. Under the full-frame fitted CA and the diffraction PSF, the six star crossings have a median width of 3.73 px, RGB spread 0.093 px, maximum bright overshoot 1.44%, and zero central reversal. Supplying 1.5 px extra blur gives 3.60 px and 1.84% bright overshoot. Quality with geometric correction measures 4.13 px and Unified V7 measures 2.44 px. [Complete 8.8k report and native exact targets](sensor-training-controls.md#optical-profile-fit-88k) · [All measured edge profiles and code](../../results/unified-optical-response/head-and-profile.json)

A separate test changes the full-resolution **input features** to the same 8k decoder. A local inverse-diffusion step on neighboring samples of the same Bayer phase uses the supplied PSF variance and the measured signal above detector noise. Its strength was selected on 64 random training photographs. On 27 held-out photographs above 0.45 px mean lens width, sharp-target PSNR improved by 0.303 dB (paired 95% interval 0.196 to 0.402). The 12 flat controls had a median change of 7.90 DN16 between zero and supplied blur, compared with 7.89 DN16 in the original decoder. This study used the model's default clipping threshold on the simulated images. [Selection and per-source confirmation](../../results/unified-optical-response/head-and-profile.json)

At the diffraction width, the native feature change gives a 3.64 px star edge and 1.69% bright overshoot. At 1.5 px excess it gives 2.59 px, 6.80% overshoot and a 15.38% reversal. Limiting each axis to half the smaller adjacent monotone slope gives 3.21 px at that excess, with 0.73% bright overshoot, 1.72% dark undershoot and zero central reversal. On a further 48 disjoint photographs the unbounded and limited variants gained 0.176 and 0.029 dB respectively on the 25 with appreciable blur. Both intervals cross zero. The limited rule preserves the star's shaded edge at considerable cost in photographic response. [New-source tests and natural edge shoulders](../../results/unified-optical-response/limited-head.json)

The columns below use the diffraction PSF, identical full-frame lateral CA and +2 EV. The gold numerals and top rim show the remaining differences in resolution. The nearby evergreen needles also remain softer than the camera rendering. [Native crops, registered source positions and input hashes](../../results/unified-optical-response/profile-plaque-native.json)

![Native plaque stars, gold lettering and adjacent wreath for the 8k parent, profile fit, native and limited inverse, V7 and camera JPEG](../../results/unified-optical-response/profile-plaque-native.png)

## Detecting the absence of lateral CA

A 4,000-update lens fit draws 48,000 training examples with ideal optics, lateral CA alone, blur alone and the two together. It uses the continuous-noise 8k decoder and updates the lens estimator. The full 12k EMA includes 112,000 examples and 8,880.7 cumulative training seconds. On 48 independent photographs, subtracting the 8k parent's score gives −0.191 dB for ideal optics, +0.788 dB for CA, +0.067 dB for blur and +0.704 dB for joint CA and blur. The ordinary 512-source SNR differences from Quality are −0.691 / −0.467 / −0.301 dB. [Weights, training sources and duration](../../results/blind-optics-12000/training.json) · [Independent SNR panel](../../results/blind-optics-12000/confirm-snr.json)

A subsequent calibration uses the same neural tensors and decoder. Three logistic probabilities are fitted on 7,680 additional training observations and use the lens encoder's global features together with nine measured optical quantities. On independent photographs the red / blue CA and blur AUCs are 0.975 / 0.980 / 0.893. The production implementation discounts blind estimates before the full-frame radial fit. A supplied CA prior retains its original branch, and an explicitly supplied PSF takes precedence. Calibration features cost 298.6 seconds to extract on the A100. [Feature definitions and fitted weights](../../results/blind-presence-12000/presence-calibration.json) · [Weight identity and separately measured CPU fit](../../results/blind-presence-12000/composition.json)

| Blind single pass | Ideal PSNR Δ vs 8k | CA only | Blur only | CA + blur | Spurious R / B offset on ideal images |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12k lens fit | −0.191 dB | +0.788 | +0.067 | +0.704 | 0.071 / 0.077 px |
| 12k with calibrated presence | −0.089 dB | +0.777 | +0.064 | +0.681 | 0.018 / 0.022 px |

Each row uses the **same detector codes** on the GB10, with four optical states and two noise profiles on each independent photo. Twelve photos additionally supply flat controls. The 512-photo SNR deficit narrows to −0.349 / −0.300 / −0.248 dB. Both true-CA groups still favor the ungated model slightly. The larger remaining optical error comes from the decoder's reconstruction even with the exact supplied field. [Integrated acquisition rows and source-paired intervals](../../results/blind-presence-12000/integrated-factorial.json) · [512-photo SNR](../../results/blind-presence-12000/confirm-snr.json)
