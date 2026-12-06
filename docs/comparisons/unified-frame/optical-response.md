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

## What happens at clipped edges

Two photographs accounted for most of the loss in the second native-feature test. One had 18.7% of its detector sites at saturation and lost 4.28 dB with the original unbounded inverse. The other had 28.5% saturated and lost 0.94 dB. Applying the measured four-channel cutoff to each model, then tapering the feature correction across three noise standard deviations below that cutoff, removed those large losses. The weakest phase in each 9 × 9 packed neighborhood determines how much information survives there. [Per-source errors, clipping and natural edge measurements](../../results/unified-optical-response/visible-psf-censored.json.gz)

A third sample contained 48 fresh photographs, each at two noise levels, plus flat controls. Of the 24 sources with mean PSF width above 0.45 native pixels, the unbounded inversion gained 0.246 dB over the 8k decoder while increasing mean edge-shoulder excursions by 0.039 percentage point (95% interval 0.015 to 0.069). Limiting the change on each monotone slope gained **0.086 dB** (0.050 to 0.131). Its shoulder change was −0.0014 percentage point (−0.0040 to +0.0007). Unified V7 gained 1.725 dB on those very same blurred photographs. Paired intervals resample photographs. The slope-limited change enters the original full-resolution encoder when the lens width is supplied. The checkpoint retains all of the 8k network's neural weights. [Bound checkpoint and estimates](../../results/unified-optical-response/visible-psf.json) · [All third-sample observations](../../results/unified-optical-response/visible-psf-confirmation.json.gz) · [Frozen source](../../results/unified-optical-response/visible-psf-source.tar.xz)

The spider's light markings show a small difference between the parent and the slope-limited model. Fine hairs and individual mortar joints in the stone wall are clearer in the exact targets. These are 96 × 96 native pixels with identical exposure and rendering within each strip. [Source positions, exposures, cutoffs, noise and checkpoint hashes](../../results/unified-optical-response/visible-psf-triplets.json)

![Spider, with noisy Malvar, geometric Quality, 8k parent, limited inversion, Unified V7 and exact target](../../results/unified-optical-response/visible-psf-target-1.png)

![Stone wall and opening, same six native reconstructions and target](../../results/unified-optical-response/visible-psf-target-2.png)

At the registered diffraction estimate the limited model's median star transition measures 3.692 px, its RGB midpoint spread 0.103 px, and its largest bright overshoot 1.54%. Adding 1.5 px of assumed blur yields 3.208 px and 0.73% bright overshoot, with 1.72% dark undershoot and zero measured central reversal. The larger width is a sensitivity test. The reference exposure does not establish it as the actual optical blur. At the calibrated width V7 resolves narrower gold strokes and the skyward tips of the evergreen needles. The native board shows the original fitted geometric Quality control, using the same +2 EV RAW display. [All star crossings, verification rows and registered detail](../../results/unified-optical-response/visible-psf-star-sweep.json.gz)

![Registered plaque stars, gold text, wreath and shield for geometric Quality, 8k parent, slope-limited model, Unified V7 and the corresponding camera JPEG](../../results/unified-optical-response/visible-psf-plaque.png)

The differentiable feature limiter allocated full-resolution temporaries during inference. A single CUDA kernel reproduced the reference exactly across ten shapes and layouts. In randomized interleaved timing of two native 512 × 512 tiles on a **shared** GB10, median GPU times were 403 ms for the 8k decoder, 560 ms with the differentiable limiter and 397 ms with the fused limiter. Contending training and evaluation affect these timings. They exclude RAW decoding, tiling and TIFF export. [Raw timings, clocking policy and numerical checks](../../results/unified-optical-response/visible-psf-timing.json) · [Frozen benchmark and CUDA implementation](../../results/unified-optical-response/visible-psf-fused-code.tar.xz)

## Conditioning the existing RGB output convolution

We fitted 384 coefficients for the decoder’s existing 3 × 3 output kernel. The calibrated RGB PSF variance scales independent center-to-axial and center-to-diagonal feature differences. The kernel preserves its interior DC gain at every width. At inference its coefficients combine with the existing weights before the single RGB convolution. Training used sharp integrated camera targets from 384 photographic or flat samples. Six folds held out entire training shards to choose the regularization. The A100 fit took 295.81 seconds. [Training observations, coefficients and fold scores](../../results/unified-optical-response/learned-kernel-training.json.gz) · [Source and inference policy](../../results/unified-optical-response/learned-kernel-source.tar.xz)

Of 48 new independent photographs at two detector noise levels, 30 had mean blur above 0.45 px. All 30 gained sharp-target PSNR. The mean gain over the 8k parent was **1.224 dB** (paired 95% interval 0.998 to 1.475). V7 gained 1.849 dB on the same images. Error fell both near censored samples and away from them. The fitted kernel raised the mean natural-edge shoulder excursion by 0.037 percentage point (0.027 to 0.047). On flat sources the median response to the supplied width rose from 11.51 to 22.11 DN16. This response measures the difference between two restorations of identical sensor codes. [Source-paired estimates and flat responses](../../results/unified-optical-response/learned-kernel-summary.json) · [All acquisitions](../../results/unified-optical-response/learned-kernel-confirmation.json.gz)

The ornament’s small scallops and the roof tiles gain definition. Fine grooves on the metal remain coarser than the exact target. Both strips use 96 × 96 native pixels and identical rendering within each row. [Source positions, original sensor codes, calibrated cutoffs, noise, exposure and model identity](../../results/unified-optical-response/learned-kernel-triplets.json)

![Ornamental metal detail, noisy Malvar, geometric Quality, 8k decoder, fitted kernel, V7 and exact target](../../results/unified-optical-response/learned-kernel-target-1.png)

![Roof and vehicle, same native comparison with exact target](../../results/unified-optical-response/learned-kernel-target-2.png)

On the registered plaque, the fitted kernel reaches 3.387 px median width and 0.090 px RGB midpoint spread at the diffraction estimate. The worst bright overshoot reaches 1.85%, with zero detected central reversal. V7 resolves finer gold strokes and the narrow gaps in the UP shield. Supplying 1.5 px excess blur produces a 2.563 px transition with 9.59% overshoot and 12.51% reversal. The standard no-prior path uses the parent kernel. The fitted kernel remains experimental. [All star crossings and regional measurements](../../results/unified-optical-response/learned-kernel-plaque.json.gz)

![DSCF3689 native +2 EV crops for geometric Quality, 8k parent, limited input, fitted output kernel, V7 and the matched JPEG](../../results/unified-optical-response/learned-kernel-plaque.png)


## Calibrated PSF response at supported detector sites

The 8k camera model now supports one learned 3 × 3 RGB projection whose coefficients depend on the supplied PSF. The optical term combines center-to-neighbor differences of the decoder features. Its amplitude depends on local variation above the measured shot and read noise at two scales, and falls near a clipped CFA phase. The 384 coefficients were fitted on 384 training examples in 284.74 seconds on an A100. Training and inference use the same module. An independent replay of odd-sized, padded and mixed-prior batches matched the research implementation to 2.39 × 10⁻⁷ in normalized radiance. At two 512 × 512 tiles per call the shared GB10 measured 1,162 ms for the integrated kernel and 1,210 ms for the parent. Contention limits the precision of that timing. [Implementation, fit, checkpoint and timings](../../results/unified-optical-response/measured-kernel-summary.json) · [Training measurements and coefficients](../../results/unified-optical-response/measured-kernel-training.json.gz) · [Replay code](../../results/unified-optical-response/measured-kernel-source.tar.xz)

The second independent set contains 48 photographs with two identical-code optical states at two sensor noise levels. Thirty-two photographs exceeded the prespecified mean PSF width of 0.45 px. The measured kernel gained **0.629 dB** over the parent on those sharp targets (source-paired 95% interval +0.411 to +0.867). The original uniform kernel gained 0.680 dB. Its median response to changing the PSF on flat targets was 13.75 DN16, versus 9.53 for the parent and 9.54 for the measured kernel. Mean excursion outside the local target envelope at natural shoulders increased by 0.019 percentage point with measured support, versus 0.039 with uniform conditioning. A separately constrained fit reduced the excursion increase to 0.003 point but recovered only 0.121 dB. Packaged V7 gained 2.345 dB and produced the smallest flat response. [All paired measurements and source IDs](../../results/unified-optical-response/measured-kernel-confirmation.json.gz)

The horse relief gains definition along the legs, though the hairline branches and fine scratches in the target remain soft. The leaf veins improve slightly and tiny bright spots remain difficult. Each column shows the same 96 × 96 native sensor coordinates. [Crops, original sensor-code hashes, noise, exposure and model hashes](../../results/unified-optical-response/measured-kernel-triplets.json)

![Native leaf detail, noisy, geometric Quality, parent, measured PSF, V7 and exact integrated target](../../results/unified-optical-response/measured-kernel-target-1.png)

![Native horse relief with the same methods and exact target](../../results/unified-optical-response/measured-kernel-target-2.png)

The DSCF3689 star transitions narrow from 3.825 to 3.272 px at the registered diffraction estimate. The raised date and the gold lettering retain relief. The small shield letters and wreath needles still favor V7. Peak bright overshoot reaches 2.07% with zero central reversal at the calibrated width. Supplying 1.5 px of excess blur narrows the transition to 2.328 px but produces 17.85% bright overshoot. The fixed RAF and camera JPEG have independent renderings. [Full native +2 EV RAW and matched JPEG](../../results/unified-optical-response/measured-kernel-plaque-jpeg.png) · [All crossings, verification rows, text, shield and wreath](../../results/unified-optical-response/measured-kernel-star-profiles.json.gz)

![Native stars, raised date, gold lettering and shield against geometric Quality, parent, V7 and camera JPEG](../../results/unified-optical-response/measured-kernel-plaque.png)

## End-to-end continuation, camera averaging and the calibrated plaque

The jointly trained PSF output at 9k gives a median 3.24 px star transition, 0.101 px RGB midpoint spread, 1.24% maximum dark undershoot, 2.12% bright overshoot and zero central reversal. The 8k initialization measures 3.27 px. Both results use the full-sensor fitted lateral CA and the same diffraction widths of 0.648, 0.565 and 0.481 native pixels in RGB. The straight-out-of-camera JPEG is independently rendered. The two openings in the date’s sixes, shield lettering and adjacent wreath needles are more distinct in the 9k result than in the camera-weight average. V7 retains narrower strokes in the lower gold letters. [Source hashes, coordinates and RGB profiles](../../results/unified-optical-response/continuation-optical.json) · [Linear-output hashes and individual crossing measurements](../../results/unified-optical-response/continuation-optical-rows.json.gz)

![Native stars, date, raised letters and wreath under identical fitted geometry alongside the SOOC reference](../../results/unified-optical-response/continuation-plaque-detail.png)

| Endpoint | Sharp target gain over the 8k baseline, dB (95% interval) | Flat response to the supplied PSF, DN16 | Calibrated star width / RGB spread in pixels | Signed read transfer on photos / flat fields |
| --- | --- | --- | --- | --- |
| Joint PSF output 9k | +0.656 (+0.420 to +0.907) | 10.02 | 3.24 / 0.101 | 18.07% / 0.18% |
| Camera-weight average | +0.756 (+0.323 to +1.298) | 11.05 | 3.77 / 0.116 | 18.21% / 0.20% |
| V7 optical teacher training 10k | +0.047 (−0.067 to +0.133) | 10.05 | 3.79 / 0.112 | 18.07% / 0.19% |
| PSF initialization 12k | +0.412 (+0.261 to +0.552) | 17.29 | 3.71 / 0.090 | 17.93% / 0.23% |

The optical study uses the same 48 independent photographs. The gain column covers the 32 with mean supplied width above 0.45 px. At high gain, Quality transfers 17.28% of an independent electronic perturbation at the same Bayer site on the separate 36-photo test. The calibration changes a constant surface by 9.53 DN16 at the common 8k parent. The 9k and 10k results are intermediate EMA inspections. The weight average and 12k endpoint also have full 427-photo, camera and repeat-SNR measurements. [Standard panels and training provenance](optical-teacher-controls.md) · [Electronic perturbation test](photographic-response.md#how-much-electronic-noise-passes-through-the-trained-model)

The first 96-pixel crop shows fine speckles and two stems across a leaf. The second includes a raised foot and its shadow in stone. V7 retains more of the leaf surface and small striations in the stone. The exact target is integrated camera radiance under simulated optics in both crops. [Source regions, exposure, noise, checkpoint identities and code](../../results/unified-optical-response/continuation-optical.json)

![Native leaf with a noisy Bayer preview, all calibrated reconstructions and exact target](../../results/unified-optical-response/continuation-target-0.png)
![Native relief with a noisy Bayer preview, all calibrated reconstructions and exact target](../../results/unified-optical-response/continuation-target-24.png)


At 12k updates the joint optical model gains 0.664 dB [0.411, 0.929] over the original 8k camera decoder on the same 32 calibrated sharp targets. The median flat response is 10.22 DN16. Its calibrated plaque width is 3.17 px with 0.105 px midpoint spread, 1.32% dark undershoot, 2.86% bright overshoot and zero measured reversal. With the internal PSF estimate the same rows give 3.85 px, 0.105 px and 1.38% bright overshoot. The 12k lettering and the shield are clearer than the original 8k decoder; V7 preserves more edge definition and the camera JPEG shows stronger relief. [Checkpoint, calibration and raw measurements](../../results/unified-optical-response/joint-12000/continuation-optical.json) · [Native plaque, lettering and shield](../../results/unified-optical-response/joint-12000/continuation-plaque-detail.png)

![Noisy observation, models and exact integrated leaf target, including the 12k joint optical model](../../results/unified-optical-response/joint-12000/continuation-target-0.png)
![Noisy observation, models and exact integrated relief target, including the 12k joint optical model](../../results/unified-optical-response/joint-12000/continuation-target-24.png)

### End-to-end runtime of the joint 12k checkpoint

On the GB10, two complete exports of the 101,995,852-pixel DSCF3842 RAF took 45.47 and 45.88 seconds with the original 512-pixel PyTorch policy. A checkpoint-bound FP16 TensorRT engine for its 1024-pixel decoder took 33.44 and 33.41 seconds. Quality took 34.50 and 33.75 seconds in the bracketing trials. These are process launch through 16-bit TIFF completion. Unified retains the sensor optics and output projection outside the accelerated hidden layers. At 1280 pixels PyTorch took 36.35 and 36.21 seconds. [Full commands, weights, hardware and output hashes](../../results/measured-output-12000/runtime/comparison.json) · [Engine validation](../../results/measured-output-12000/runtime/engine.json)

On the nominal cab export the original grid retained 39.5% / 25.3% on the left and 44.9% / 40.8% on the right. The 1024-pixel engine retained 40.7% / 27.3% and 45.0% / 40.8%. In the 37 fixed regions the largest RMS difference between PyTorch and TensorRT at the **same** grid was 0.17 display codes on the Handorf façade. Changing the grid itself reached 0.71 codes on the station-fit left cab. The 1024-pixel results preserve the smooth station sky and plaque lettering, and still lose crossings below the left cab crossbar. [Matched grids, all regions and native inspection crops](../../results/measured-output-12000/runtime/fixed-grid.json)

![Two nominal cab crops at +4 EV and the registered plaque stars and date at +2 EV, at native scale](../../results/measured-output-12000/runtime/native-grid.png)

A full-frame search found its six largest tile differences in clipped lamps, signs and reflections. I compared each region with a single 1024-pixel view centered on that region, using the same model, lens coordinates and Fourier lattice. Across those six locations the mean per-crop linear RMS difference was 971 DN16 with 64 pixels of overlap, 377 with 64 and feathering, and 15 with 256 and feathering. Across twelve prespecified field locations it was 2.05, 1.83 and 1.30 DN16. At −2 EV the six crops retain the same light shapes. These values measure sensitivity to tile placement. The single RAF supplies no independent radiance target for the clipped cores. [Selection across the full TIFF](../../results/measured-output-12000/runtime/full-grid-extremes.json) · [All overlap measurements and native crops](../../results/measured-output-12000/runtime/highlight-overlap.json) · [Highlights at −2 EV](../../results/measured-output-12000/runtime/highlight-overlap.png)

On the same 102 MP TIFF, feathering took 35.73 s at 64-pixel overlap and 47.47 s at 256. The two bracketing Quality exports took 40.23 and 35.25 s. The wider overlap has the smallest measured grid dependence and costs 11.74 s relative to feathering at 64. Both research trials used the same checkpoint-bound TensorRT engine and existing tiler. [Timings, complete commands and output hashes](../../results/measured-output-12000/runtime/feather-timings.json.gz)

## Conditioning the existing decoder activations on measured blur

Starting from the 16k weight average, we fitted 2,304 coefficients in the last eight decoder residual blocks. A supplied lens PSF changes the response to spatial variation at each block's ReLU. A constant feature has zero interior adjustment. The fit used 800 updates and 3,200 optically paired training examples in 344.3 seconds on GB10. The final standalone weights use a moving average of the eight saved calibration snapshots. [Checkpoint and SHA256](../../results/decoder-psf-16800/checkpoint.json) · [Calibration, data and timings](../../results/decoder-psf-16800/calibration.json)

On 32 held-out photos with mean supplied PSF width above 0.45 native pixels, sharp-target linear PSNR improved on 31 relative to the initialization. The source-paired mean difference was +0.573 dB (95% interval +0.362 to +0.809). Relative to the jointly trained 12k optical decoder, it gained +0.666 dB (+0.164 to +1.295), winning on 23 photos. These measurements compare the same Bayer codes and integrated radiance targets under the same supplied PSF. Median flat-field optical response was 11.05 DN16 for both the new decoder and its initialization. [Paired differences](../../results/unified-optical-response/decoder-16800/paired-controls.json) · [Observation-level measurements](../../results/unified-optical-response/decoder-16800/continuation-optical-rows.json.gz)

| Fitted CA and diffraction widths on DSCF3689 | Median transition, px | RGB midpoint spread, px | Maximum dark / bright excursion | Central reversal |
| --- | ---: | ---: | ---: | ---: |
| Weight-average parent | 3.77 | 0.116 | 0.53% / 1.32% | 0% |
| Joint optical 12k | 3.17 | 0.105 | 1.32% / 2.86% | 0% |
| PSF-conditioned decoder | 3.32 | 0.102 | 1.35% / 1.46% | 0% |

The new decoder preserves shading in the stars and separates the inner strokes of the date more clearly than its parent. V7 and the independently rendered camera JPEG still resolve finer shield lettering. With only internal blur estimation, the new decoder and its parent both measure 3.86 pixels. The visible gain depends on the supplied blur. The two native 96 × 96 triplets show different materials and exposure transforms. The leaf uses +0 EV, the relief +2 EV, and both use a simulated shot gain of 0.00016 and read variance of 0.00000008. [Source coordinates, lens settings, checkpoint hashes and exposure](../../results/unified-optical-response/decoder-16800/continuation-optical.json)

![Registered native star, border, date and lettering beside the matched camera JPEG](../../results/unified-optical-response/decoder-16800/continuation-plaque-detail.png)

![Native leaf, noisy Bayer preview, calibrated reconstructions and exact target](../../results/unified-optical-response/decoder-16800/continuation-target-0.png)

![Native carved relief, noisy Bayer preview, calibrated reconstructions and exact target](../../results/unified-optical-response/decoder-16800/continuation-target-24.png)

On the 102 MP DSCF3842 RAF, two unmodified CLI exports with the checkpoint-bound FP16 TensorRT decoder took 37.24 and 37.41 s. The bracketing Quality exports took 31.16 and 31.22 s. Each unified export used the calibrated decoder on all 130 tiles (1,024 pixels, 64 overlap). The trunk check covers three activation amplitudes with both zero and spatially varying optical inputs. Its largest relative RMS deviation from mixed-precision PyTorch was 0.334%. [Timed export receipts](../../results/decoder-psf-16800/runtime/summary.json) · [Numerical checks and engine hash](../../results/decoder-psf-16800/runtime/benchmark.json)

### Fourier synthesis on the registered 102 MP export

The calibrated 16.8k decoder can now reconstruct the four overlapping Fourier windows for each Bayer site in one GPU kernel when using its checkpoint-bound TensorRT engine. We compared that implementation with the PyTorch fold on the same engine, same 130 tiles and original image. The two full TIFF exports took 36.08 and 36.32 seconds with the new kernel, versus 37.48 and 37.74 seconds with fold. Quality took 30.91 and 31.56 seconds in the same bracket. This saves about 1.4 seconds, leaving the unified export about 16% slower than Quality on this GB10. Repeated TIFFs within each policy had identical hashes. [Commands, checkpoint, policies and timings](../../results/decoder-psf-16800/runtime/overlap-add-timings.json.gz) · [Full-image difference and engine hash](../../results/decoder-psf-16800/runtime/overlap-add.json)

Across the full 102 MP image the two unified exports differ by 0.392 stored TIFF codes RMS, with a maximum difference of 84. On the 37 fixed crops the largest native linear-light RMS was 1.19 DN16 at the ISO 700 helipad. Thirteen display crops were byte-identical. At +4 EV the ISO 700 sign has an isolated eight-code display difference near a bright stroke. The overcast sky and the open IFC sky matched exactly on the displayed boards. I inspected the native windows at each crop's largest display difference. The foliage, mesh, date lettering and bright helipad strokes keep the same visible structure in both paths. [All 37 native comparisons](../../results/decoder-psf-16800/runtime/overlap-display.json) · [Original per-crop receipts](../../results/decoder-psf-16800/runtime/overlap-fixed-receipts.tar.xz) · [Kernel, timing and review programs](../../results/decoder-psf-16800/runtime/overlap-source.tar.xz)

## Skipping empty directional spectra on the GB10

The 33M circular-pupil checkpoint restored the 102 MP DSCF3842 exposure in 38.07 / 37.90 s with indexed spectral windows. The same engine with dense windows took 38.79 / 38.49 s. Quality took 30.95 / 30.97 s in the separate bracket on the identical source. The unified model is still slower on this export. All 130 unified tiles used the checkpoint-bound TensorRT engine. These are fresh CLI wall times including RAW input and integer TIFF output. [Pixelwise and timing comparison](../../results/circular-pupil-576/runtime/indexed-overlap.json) · [Quality and unified CLI receipts](../../results/circular-pupil-576/runtime/timings.json.gz)

The original FP16 export exceeded the numerical tolerance on nonzero optical conditioning. Exporting the first encoder stage with float convolution operands and preserving the FP32 attention skip brought the largest hidden RMS difference across six native comparison cases to 0.292% of signal RMS (limit 0.350%). The numerical check uses dark and bright features with zero and nonzero optical cues. Use `--fp32-first-encoder` when building this checkpoint’s engine with `scripts/benchmark_naf_engine.py`. [All six parity checks](../../results/circular-pupil-576/runtime/benchmark.json) · [Checkpoint, tile and arithmetic policy](../../results/circular-pupil-576/runtime/graph.json) · [Verified engine archive and SHA256](../../results/circular-pupil-576/runtime/native-triplets.json)

For each Fourier window the optimized operator transforms only orientations with nonzero support. It retains every spatial window weight in the overlap denominator. All integer TIFF codes match on the full train exposure and the 475 × 244 plaque crop. The warm one-tile plaque kernel and blend took 1.40 s for each implementation. Cold Triton compilation increased the first indexed plaque run. [Individual CLI and inference-stage timings](../../results/circular-pupil-576/runtime/indexed-exports.json.gz) · [Operator and comparison source](../../results/circular-pupil-576/runtime/indexed-source.tar.xz)

All 37 registered comparisons, including ISO 6400 cab and platform, all three helipad profiles, plaque and exact targets, have byte-identical linear arrays and display pixels between the dense and indexed 1024-pixel engines. The canonical 512-pixel PyTorch panel remains a separate rendering configuration. [Per-ROI linear and display comparisons](../../results/circular-pupil-576/runtime/fixed-operator-differences.json) · [Full-sensor coordinates, transforms and calibration](../../results/circular-pupil-576/runtime/fixed-indexed.json)

![Native Almaty observation, indexed unified model and exact target](../../results/circular-pupil-576/runtime/native-1.png)

![Native Handorf observation, indexed unified model and exact target](../../results/circular-pupil-576/runtime/native-2.png)

Both comparisons show 112 × 112 native pixels with the same display exposure and coordinates for noisy Bayer, restoration and exact target. [Per-image coordinates, weights, conditioning and exposure](../../results/circular-pupil-576/runtime/native-triplets.json)

Comparing the 1024-pixel TensorRT export with 512-pixel eager inference changes the nominal right cab by 0.89 display codes RMS and the larger platform fence by 0.76. Some individual fence pixels differ by 17 codes. The native views retain the weak left diagonal, dark fence openings and shaded star tips in both configurations. The station sky stays smooth and the faint broad bands in the western IFC sky remain visible at ISO 700. [Display differences for all 37 native windows](../../results/circular-pupil-576/runtime/eager512-display.json)

A separate GB10 comparison kept the indexed spectral operator and checkpoint fixed while changing the full-resolution tile size. On the 102 MP cab, two 1024-pixel exports took 36.81 / 36.95 seconds, compared with 37.85 / 37.75 s at 1280 and 30.26 / 30.56 s for Quality. Repeated TIFFs within every configuration were byte-identical. The two tile sizes produce slightly different pixels. The largest whole-crop display RMS difference is 1.50 codes on the right cab mesh, followed by 1.45 on the platform fence. The overcast station sky differs by 0.21 codes RMS, and the western IFC sky at ISO 700 by 0.17. The native views show phase-dependent wire changes and faint background shading in amplified differences. The larger tile gives no full-frame speed advantage on this hardware. [End-to-end times and graph hashes](../../results/circular-pupil-576/runtime/tile1280.json) · [37 matched native cases](../../results/circular-pupil-576/runtime/fixed-tile-differences.json) · [Cab, station and amplified differences](../../results/circular-pupil-576/runtime/tile-native-1.png)
