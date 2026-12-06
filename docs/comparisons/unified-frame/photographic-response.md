# What the unified model recovers from one exposure

At 8,000 updates, independently sampling shot gain and electronic read noise closes much of the gap to Quality at high read noise. The largest remaining errors on unseen cameras include broad red and green offsets. On independently simulated photographs the unified model responds more strongly to fine motion than geometrically corrected Quality, but responds weakly to a change in the supplied optical width. [Per-source read comparisons](../../results/unified-photographic-response/heldout-read-summary.json) · [Motion measurements](../../results/unified-photographic-response/phase-transfer-summary.json) · [PSF measurements](../../results/unified-photographic-response/psf-summary.json)

## Read noise and broad color

The two 8k decoders share the 6k optimizer, EMA and training data. One continues with the seven discrete noisy profiles. The other samples continuous shot gain and independent electronic read noise on ordinary photos, calibrated camera material and flats. On 48 validation photographs at gain 0.0035 and 4.5 read electrons, their rendered PSNR differences from Quality are −1.968 and −0.485 dB. At 0.8 read electron they are −0.239 and −0.339 dB. A second disjoint set uses 48 photographs, two new gains, three read-noise levels and two digitizer black levels. Each method gets identical sensor codes. [First gain grid and source plan](electronic-read-noise.md) · [Discrete-profile continuation](../../results/unified-photographic-response/source-radiance-8000-read-grid.json.gz) · [Continuous-noise continuation](../../results/unified-photographic-response/continuous-sensor-8000-read-grid.json.gz) · [Second source plan](../../results/unified-photographic-response/heldout-read-plan.json)

| Second set, gain 0.0027 | Discrete training vs Quality | Continuous training vs Quality | Continuous with pedestal transport vs Quality |
| --- | ---: | ---: | ---: |
| 1.1 read electrons | +0.177 dB | +0.291 dB | +0.309 dB |
| 3.0 read electrons | −0.504 dB | −0.063 dB | −0.152 dB |
| 5.5 read electrons | −1.718 dB | −0.598 dB | −0.723 dB |

The table uses the deeper digitizer pedestal. At 5.5 electrons the continuous-training advantage is 1.121 dB, with a 95% paired interval of +0.768 to +1.554 dB across photographs. Transporting the coordinates of that trained model loses 0.125 dB on these inputs. On the independently measured camera panels transport helps both training recipes. The two discrete-profile means rise from 54.361/53.567 to 54.416/53.832 dB known/unseen. The continuous-noise means rise from 54.342/53.606 to 54.397/53.817 dB. Quality scores 54.337/53.978 dB. [Held-out rows](../../results/unified-photographic-response/heldout-read-rows.json.gz) · [Discrete-profile camera rows](../../results/unified-photographic-response/source8k-measured-transport.json.gz) · [Continuous-noise camera rows](../../results/unified-photographic-response/continuous8k-measured-transport.json.gz)

At the earlier 8k paired-lens endpoint, errors in 32-pixel block means account for 8.30 percentage points of the 14.60% excess squared error over Quality on unseen cameras. Red and green account for 13.13 points across all scales. Forcing the blind CA field and blur estimate to zero recovers just 0.012 dB there. A separate diagnostic estimated the sensor residual on one half of the Bayer sites and tested a putative correction against registered references on the other half. Returning the whole 8-pixel block residual increases block-mean squared error by 664% on unseen scenes. Even at width 32 it increases error by 66%. At width 64, half the estimated correction reduces broad error by 21% on unseen scenes and increases it by 4% on known scenes. These figures cover adequately sampled, unsaturated blocks. They informed a target-based training loss that separately measures broad color error on valid reference sites. [Mask-weighted decomposition](../../results/unified-photographic-response/measured-spatial-summary.json) · [Disjoint-site sums and cross-products](../../results/unified-photographic-response/camera-block-results.json.gz)

Six independent redraws on 128 photographs separate estimator variance from repeat-mean error against integrated sensor radiance. At high noise, the continuous 8k model adds 1.48% of Quality's total MSE as achromatic variance. Its magenta–green squared bias adds another 1.27%. Its bias in the finest spatial band improves by 0.65%, while broader scales regress. The estimates correct squared bias for the finite repeat count. [Per-source, color and scale measurements](../../results/unified-photographic-response/repeat-spatial-rows.json.gz)

## How much electronic noise passes through the trained model?

On 36 held-out photographs and 36 constant surfaces of matching mean color, two digital exposures share the scene, sampled photons, electronic noise realization and optical calibration. We add and subtract the same independent electronic perturbation at one quarter of the read standard deviation, then quantize both exposures. The signed same-site response projects the change in the reconstructed color at its actual Bayer site onto the measured input change. For example, a coefficient of 0.2 means that one extra input code produces an average change of 0.2 output codes at that site. The RMS response also includes changes transferred from neighboring sites. [Per-model intervals and acquisition conditions](../../results/unified-photographic-response/read-perturbation.json) · [Replay program](../../results/unified-photographic-response/read-perturbation.py)

| High-noise response, gain 0.0018 | Before detector update or measured band | Complete photo response | Complete flat response | Flat RMS response |
| --- | ---: | ---: | ---: | ---: |
| Quality | — | 17.28% | 0.20% | 2.88% |
| Packed 7.5k, scalar update | 15.05% | 28.35% | 2.10% | 15.26% |
| Packed 7.5k, learned proximal | 20.98% | 29.49% | 4.65% | 15.56% |
| Continuous 8k | 18.18% | 18.24% | 0.19% | 3.16% |
| Repeat-variance 4k | 17.75% | 17.83% | 0.17% | 3.16% |

The two packed runs share the first 5,000 updates. The scalar step increases signed transfer by 13.30 percentage points on photographs. The learned step increases it by 8.51 points, while its upstream prediction becomes more sensitive. Removing a learned update at inference would expose a different bias. On flats the scalar model’s proposal has a *negative* same-site response, and its update partially cancels it. The measured band in the 8k single decoder contributes 0.058 points on photographs (95% paired interval 0.030–0.091). [Scalar observations](../../results/unified-photographic-response/packed-parent-7500-dither.json.gz) · [Proximal observations](../../results/unified-photographic-response/prox-only-7500-dither.json.gz) · [Continuous model](../../results/unified-photographic-response/continuous-sensor-8000-dither.json.gz) · [Repeat-variance model](../../results/unified-photographic-response/repeat-variance-4000-dither.json.gz) · [Quality](../../results/unified-photographic-response/quality-dither.json.gz)

## Electronic noise in the masked sensor margins

Fourteen admitted Canon EOS 6D RAWs cover seven scenes at ISO 1600 and 12800. Differencing masked pixels at the same sensor coordinates between exposures removes the fixed offset pattern. Across the four Bayer phases, the left strip gives 8.2–8.3 and 39.3–39.9 DN temporal read standard deviation respectively. Shared row fluctuations account for 0.4–0.6% of that variance. The top strip gives systematically lower estimates. Two ISO 1600 training files report zero read noise in the image-based estimate even though their lateral margins show electronic variation. [Dark-strip observations, temporal differences and programs](../../results/unified-photographic-response/dark-margin-observations.tar.xz)

On the fixed 18 camera RAWs, 16 have a sufficiently wide, uncensored lateral strip. The two Sony files retain their recorded noise estimates. Holding each observation and shot gain fixed, using the lateral estimate lowers unseen-camera PSNR by 0.238 dB for Quality, 0.274 dB for camera sampling 8k and 0.212 dB for continuous-noise 8k. Known-camera changes are +0.017, +0.009 and +0.002 dB. A measurable dark-strip variance does not by itself reproduce the effective noise in the active image. The canonical results use the original conditioning. [Per-scene, per-model calibrated replay](../../results/unified-photographic-response/dark-margin-summary.json)

## Fine photographic structure

We froze 72 held-out QI photographs outside training and the primary, repeat, optical and gain panels. A frequency measurement on the clean source selected 24 with two recurring directions, 24 with one strong direction and 24 controls. Four simulated exposures translate each surface by half a native pixel horizontally and vertically at two noise levels. The score projects the signed reconstructed change onto the exact integrated change, weighting channel/direction estimates by their signal relative to a constant-patch noise floor. Values below give equal weight to each source. [Source identities, coordinates and selection](../../results/unified-photographic-response/phase-plan.json) · [Intervals and operating conditions](../../results/unified-photographic-response/phase-transfer-summary.json)

| Model | Two directions, lower / higher gain | Single direction, lower / higher gain |
| --- | ---: | ---: |
| Quality + known geometric CA | 35.3 / 27.9% | 32.9 / 26.4% |
| Optical Joint | 50.0 / 38.4% | 45.8 / 34.3% |
| Source-radiance 6k | 39.5 / 32.1% | 36.8 / 30.0% |
| Photographic surfaces 6k | 40.3 / 32.6% | 37.5 / 30.4% |
| Continuous-noise 8k | 40.1 / 32.8% | 37.3 / 30.7% |

On the 17 sources large enough for a 384-pixel field, we also kept every center detector code fixed and doubled the input width from 192 to 384. At higher noise the unified model gained 0.022 percentage points of signed transfer (95% interval −0.023 to +0.075) and 0.011 dB on the central 128 pixels. Providing more image context alone had little effect on these photographs. [Matched fields and gains](../../results/unified-photographic-response/context-summary.json) · [Source plan](../../results/unified-photographic-response/context-plan.json) · [Per-source paired predictions](../../results/unified-photographic-response/context-rows.json.gz)

Tracing Optical Joint on the two actual Ochanomizu exposures reproduced the saved native outputs exactly. On the nominal ISO 6400 left cab its RGB decoder alone recovered 2.8/3.6% of the independent ISO 100 wire contrast. Adding its measured component raised those values to 85.2/72.2%. The final result retained 76.9/65.5%. On the right the corresponding values were 2.4/1.6%, 76.1/79.8% and 68.9/72.5%. Applying a comparable blanket gain to the unified spectral component on the separate 24 high-noise, two-direction photographs changed signed transfer by only 0.05 percentage point and lost 0.015 dB on the actual displacement differences. The cab reference differs in shutter time and aperture. [All stages and both noise priors](../../results/unified-photographic-response/mentor-cab-components.json) · [Held-out additive component test](../../results/unified-photographic-response/phase-band-summary.json) · [Native cab exposures](../../gfx-green-mesh.md)

Both boards show the same 96 native pixels for Malvar-interpolated noisy RGB, geometric Quality, Optical Joint, the continuous-noise unified model and the exact integrated target. The stone column retains its main grooves, while brick joints and several fine moldings merge. The portrait retains clean skin tones but loses individual eyelashes and fine fabric. The camera-color matrix, WB, exposure and sRGB transform are shared in each row. The simulations use shot 0.0018 and read variance 0.000008. [Source IDs, ROIs, exact checkpoint hashes and exposure](../../results/unified-photographic-response/native.json)

![Native architectural detail at 0 EV with the exact target](../../results/unified-photographic-response/photo-24.png)

![Native eye, fabric and facial detail at +2 EV with the exact target](../../results/unified-photographic-response/photo-48.png)

## Can the model use the supplied optical width?

One Bayer observation can be produced by a soft subject viewed in focus or by a sharper subject viewed through a broader PSF. We generated both targets from the same oversampled source. Both branches have bit-identical detector codes, lateral CA, noise, scene position and clipping. Only the supplied PSF and corresponding integrated target differ. On the 44 photographs with mean channel width above 0.45 px, V7 produced 29.1% of the projected true change, Optical Joint 10.0%, the source-radiance 8k model 3.5%, and its PSF-teacher control 3.5%. Separate exact-flat targets measure spurious response to a metadata change. Their median RMS changes were 6.1, 8.2, 8.9 and 8.5 DN16 respectively. [Scene intervals and weight identities](../../results/unified-photographic-response/psf-summary.json) · [Evaluation program](../../results/unified-photographic-response/paired-psf-response-probe.py)

The real plaque shows the same weak conditioning. With full-frame CA held fixed, sweeping from its diffraction estimate to an additional 1.5 px Gaussian width changes the median V7 star width from 2.44 to 2.27 px. For continuous 8k the change is 3.83 to 3.76 px. Its gold lettering remains softer and its wreath loses finer needles. The extra width is a sensitivity intervention. The actual excess PSF of this exposure is unknown. Training now includes compatible pairs of targets, discounts weakly observable changes, and scores the full spatial difference to discourage halos. [Linear edge profiles and reversal measures](../../results/unified-photographic-response/plaque-width-sweep.json.gz) · [Registered date, rim, gold, wreath and shield comparisons](../../results/unified-photographic-response/plaque-sweep-lettering.json)

![Native +2 EV plaque with fitted full-frame CA and two supplied blur calibrations](../../results/unified-photographic-response/plaque-sensitivity.png)

## Repeated readouts of the same photoelectrons

An independent test fixes the realized photon arrivals, changes the electronic read noise, and measures the signed response at the corresponding Bayer site and the RMS response across sites. On 36 held-out photographs at shot gain 0.0018, the 4k paired-read EMA passes 17.61% of the same-site perturbation, compared with 18.00% at its 2k parent and 17.28% for Quality. The parent-to-child reduction is 0.39 percentage points (source-paired 95% interval 0.20 to 0.61). Total RMS transfer falls from 33.85% to 33.21%. Quality measures 32.75%. On the flat controls the new model transmits 3.12% RMS, compared with 3.31% for its parent and 2.88% for Quality. [Per-source electronic perturbations and confidence intervals](../../results/unified-photographic-response/paired-read-summary.json)

The run adds 2,000 all-parameter updates to the optical-encoder 2k parent. The endpoint represents 32,000 examples and 7,224.6 cumulative training seconds, of which 2,963.6 seconds belong to this continuation. The historical 512-photo total SNR differences from Quality are −0.231, −0.275 and −0.238 dB. Native crops still show the weaker cab diagonal fading below the crossbar. [Training recipe and EMA](../../results/paired-read-4000/training.json) · [Six-repeat results](../../results/paired-read-4000/confirm-snr.json) · [Cab with low-ISO and JPEG references](../../results/paired-read-4000/cab.png) · [Exact native targets and noise settings](../../results/paired-read-4000/triplets.json)

A separate orientation test compared one forward pass with the exact eight Bayer symmetries using the same six detector redraws. Across 32 prespecified photos of the 512, averaging all views increases the 8k model's total SNR by 0.235 / 0.203 / 0.157 dB. Quality gains 0.200 / 0.146 / 0.117 dB under the same comparison. Teacher-side rotations can therefore supply a lower-variance training target. The trained student retains a single forward pass. [Paired observations, weights and intervals](../../results/unified-optical-response/orientation.json) · [Training-only rotated teacher](../../../scripts/orientation_distillation.py) · [Ground-truth projection of a teacher correction](../../../scripts/projected_distillation.py)

## Directional support at real occlusions

A cross-phase fit uses the aligned opposite green phase to estimate the template energy in the local amplitude regression. On the nominal ISO 6400 left cab this raises the weaker diagonal from 27.1 to 31.1% of the independent ISO 100 exposure and the stronger diagonal from 41.7 to 44.9%. On 96 paired exposures where one family of wires ends and another physically continues, p95 false transmission 6–12 px past the boundary rises from 16.9% to 17.9%. Using four orientation sectors gives 16.1% false transmission with the original regression and 17.1% with the cross-phase fit. On the separate bank of 72 shifted photographs the signed texture responses change by less than 0.01 percentage point across the source-group means. The cab improvement does not generalize to a comparable increase in photographic transfer. [All estimates and registered crop coordinates](../../results/unified-photographic-response/directional-evidence.json) · [Per-observation comparisons](../../results/unified-photographic-response/directional-observations.json.gz)

![Native Ochanomizu left and right cab crops at both noise priors, with the two independent ISO 100 references](../../results/unified-photographic-response/directional-cab.png)

We also compared the 8k camera decoder and packaged V7 on identical observations from 48 **training** photographs, at two gains with separate flat controls. Interpolating just the common encoder, body and decoder convolutions one quarter of the way toward V7 cost the 8k frontend 1.79 dB on soft targets and 0.79 dB on blurred sharp targets. With each model's weights fully matched to its own input and output projections, V7 gained 2.05 dB on the appreciably blurred sharp targets (paired 95% interval 1.42 to 2.64). The mismatched projections accounted for significant errors even on flat scenes. The trained optical teacher therefore supplies restoration targets in the physical camera coordinates. [Paired interpolation sweep](../../results/unified-photographic-response/shared-trunk.json) · [Rows, layer moments and weights](../../results/unified-photographic-response/shared-trunk-observations.json.gz) · [Frozen programs](../../results/unified-photographic-response/directional-trunk-source.tar.xz)


## How much of the mesh contrast has local sensor support?

Holding the 8k camera decoder fixed, we changed the gain applied to the frequency component measured in the two green CFA phases. Using the gain from Optical Joint gave **73% / 45%** of the independent ISO 100 nominal left response and **82% / 70%** on the right. With station-fit noise conditioning both directions cleared 50% in both crops. The higher gain also continued a wire past a physical obstruction in the synthetic controls. Its 95th-percentile false response rose from **16.9% to 29.0%**, and the mean response on intact wires rose from 84% to 124% of the true modulation. Transferring the donor’s spatial support reduced false response to 21.6%. The stronger right mesh has rounded intersections and dark cells. The weaker left direction still disappears around the crossbar. [Both real crops, both priors, noisy and low-ISO references](../../results/unified-photographic-response/crossing-support-cab.png) · [All 96 crossing interventions and photographic measurements](../../results/unified-photographic-response/crossing-support-observations.json.gz)

A separate fit used four disjoint neighborhoods to estimate local wire support. It trained four coefficients on 384 four-state photographic and generated examples in 867 seconds. This reduced false response to **8.6%** but also reduced intact response to **76%**. The nominal left cab fell to 20% / 16% and the right to 25% / 26%. On 72 translated photographs at two gains, even the largest difference in the group means for signed texture transfer was 0.21 percentage point across all four interventions. The temple fluting remains visibly softer than the exact target, and the dark still life loses narrow highlights. [Weights, coefficients, source IDs, crop provenance and paired intervals](../../results/unified-photographic-response/crossing-support.json) · [Frozen experiment programs](../../results/unified-photographic-response/crossing-support-source.tar.xz)

![Native dark photographic target with noisy, parent, three measurement controls and exact target](../../results/unified-photographic-response/crossing-support-target-0.png)

![Native architectural detail under the same comparison](../../results/unified-photographic-response/crossing-support-target-24.png)

## Do the two cab diagonals intersect in the sensor measurement?

At the registered wire frequencies, three disjoint sets of green photosites independently measure the two fundamentals and their sum. I fitted the six complex amplitudes separately in each of sixteen non-overlapping 40 × 40 windows. The relative phase at the sum frequency was 156.7° on the ISO 6400 left cab and 152.6° on the independently exposed ISO 100 cab. On the right it was −179.7° and 166.3°. The normalized three-frequency correlation on the noisy left and right was 0.42 and 0.62. Randomizing phase independently between windows exceeded the left signal in about one draw per thousand. The difference-frequency result was inconclusive in both noisy crops. This identifies a repeatable feature of the physical mesh that a reconstruction can lose even while increasing contrast along one diagonal. The ISO 100 exposure has a different aperture and shutter time. [Sensor coordinates, frequency convention, RAW digests and all 288 generated controls](../../results/unified-photographic-response/bayer-phase/measurements.json.gz) · [Measurement program](../../results/unified-photographic-response/bayer-phase/measure.py)

The same measurement detected the sum in 95 of 96 simulated multiplicative crossings at a 5% phase-randomization threshold. Additive gratings and gratings with scrambled sum phase passed in five and four cases respectively. These controls use fresh sensor noise and frequencies independent of the cab. This is a diagnostic of phase coupling, with the inferred phase depending on the signs and coordinate convention used for the Fourier components. [Definition of biphase](https://academic.oup.com/mnras/article/435/4/3547/1036913)

### Recovering local modulation from withheld green photosites

We split each 160×160 observation into five disjoint sets of green sites. Two find the spectral peaks. Two more test local cosine and sine amplitudes against independent samples and choose among 6, 12 and 24 px spatial windows. The fifth scores the predictions. The native display then refits each chosen amplitude on all available green sites and averages eight seeded partitions. The external reference is the independently exposed ISO 100 AHD green channel. The displays share +4 EV, with the reference level matched by its median. Each exposure, ROI, noise profile and output has a recorded digest. [Source, measurements and native board identities](../../results/unified-photographic-response/bayer-phase/envelope-summary.json)

| Nominal ISO 6400, coherent contrast relative to ISO 100 | Left diagonals | Right diagonals |
| --- | ---: | ---: |
| Noisy green preview | 62% / 62% | 61% / 64% |
| Joint optical model, 12k | 40% / 25% | 45% / 41% |
| Local amplitude fit | 56% / 46% | 55% / 61% |
| Edge-aware amplitude fit | 47% / 32% | 51% / 48% |

The local fit carries texture across the bright vertical post and makes the right openings round. The edge-aware fit uses a separate discovery-site brightness estimate in its spatial weights. On 24 fresh simulations per material, it improves error 6–12 pixels into a bright rail by 1.52 dB and into a dark rail by 4.07 dB relative to the local fit. Over the entire image it loses 1.16 and 1.63 dB respectively. It also loses 6.39 dB on unobstructed multiplicative crossings and 0.55 dB on 24 ordinary training photographs withheld from the amplitude selection. Both reconstructions are monochrome measurement diagnostics. Their scores use the protected cab solely for evaluation. [Native local fit](../../results/unified-photographic-response/bayer-phase/refit-native.png) · [Edge-aware fit](../../results/unified-photographic-response/bayer-phase/edge-native.png) · [Observations](../../results/unified-photographic-response/bayer-phase/envelope-observations.json.gz) · [Programs](../../results/unified-photographic-response/bayer-phase/envelope-code.tar.xz)

## Spatial support predicted by the RGB decoder

The transported 16k decoder was warm-started with three additional output channels. The same final convolution predicts RGB and three bounded gains, one for each angular sector of the measured Bayer spectrum. At initialization the gains were exactly one on the test observation. We fitted 1,728 parameters for 480 updates on 1,920 translated photographs, flats and counterfactual shaded strands in 300.9 s. [Initialization, recipe and training time](../../results/orientation-decoder-16480/orientation-fit.json) · [Standalone checkpoint](../../results/orientation-decoder-16480/checkpoint.json)

| DSCF3842 profile and region | Transported 16k | With directional gains |
| --- | ---: | ---: |
| ISO 6400, left | 37% / 24% | 48% / 27% |
| ISO 6400, right | 44% / 42% | 57% / 47% |
| Station fit, left | 36% / 33% | 45% / 36% |
| Station fit, right | 43% / 42% | 54% / 46% |

Each number measures coherent modulation relative to the corresponding direction in the independently demosaiced DSCF3835 ISO 100 photograph. The stronger direction becomes easier to follow, particularly on the right. The faint crossings below the crossbar remain incomplete. At 6–12 pixels into a region where only one crossing wire should continue, the 95th percentile of absolute unwanted transfer grew from 14.9% to 16.7% across 96 paired simulations. The mean signed transfer grew from 4.63% to 5.80%. On 72 independent translated photos at two noise levels, mean changes in linear PSNR were below 0.01 dB in each group. The ordinary-photo crops show little visible change. [Source-bound transfer, leakage, noise and crop coordinates](../../results/orientation-decoder-16480/support/summary.json) · [Individual observations](../../results/orientation-decoder-16480/support/observations.json.gz)

![Native cab mesh at both noise profiles with the two camera JPEGs and independent reference](../../results/orientation-decoder-16480/support/cab.png)

![Native noisy observation, parent, directional decoder and exact architectural target](../../results/orientation-decoder-16480/support/target-0.png)

![Native noisy observation, parent, directional decoder and exact shadow target](../../results/orientation-decoder-16480/support/target-24.png)

Across 72 photographed surfaces at two gains, adding local quadrature phase at fixed optical gain changed the largest group mean response by under 0.01 percentage point relative to the same gain alone. Both gave approximately 124% intact transfer and 29% exterior transfer on controlled crossings. The matched and phase-closed amplitude controls also carried 22–23% outside the active strand. [All interventions, original crops and 144 photo observations per arm](../../results/unified-photographic-response/crossing-phase-controls/crossing-support.json) · [Native cab comparison](../../results/unified-photographic-response/crossing-phase-controls/crossing-support-cab.png)

### Signed contributions to the two cab diagonals

With the directional decoder, we recorded the green output at three points in the model and blended the actual contributions on the registered 512-pixel tile grid. Reassembling the output reproduced the stored green channel at every pixel of all four cases. The RGB decoder's residual has negative projected contrast in both diagonals on both sides. On the nominal right cab it subtracts roughly 16 and 14 percentage points of the independent ISO 100 contrast. The signal for the weaker nominal left diagonal is present in the measured sectors. Its transfer rises to 57% if their gains are set to two. [Per-sector projections, frozen registration, weights and ROI](../../results/orientation-decoder-16480/support/green-contributions.json)

| ISO 6400 profile and side | Residual alone | Plus unit-gain sectors | Learned gains | Gains fixed at two |
| --- | ---: | ---: | ---: | ---: |
| Nominal, left | −14% / −9% | 37% / 24% | 48% / 27% | 89% / 57% |
| Nominal, right | −16% / −14% | 44% / 42% | 57% / 47% | 104% / 97% |
| Station fit, left | −12% / −5% | 36% / 33% | 45% / 36% | 84% / 71% |
| Station fit, right | −16% / −12% | 43% / 42% | 54% / 46% | 102% / 95% |

The doubled-gain diagnostic makes the right mesh look like dark round openings and continues it across the slanted rail. The independently exposed reference shows thinner, more continuous strands. On the left, the two diagonals remain visibly unequal. The measured contrast and the images together motivate supervising the decoder and measured terms separately on finite synthetic strands. The diagnostic gains were fixed in advance and do not change the inference policy. The bright vertical post and diagonal rail have the same coordinates in each column. The ISO 100 panel uses a recorded median exposure match. [Native component arrays and reproduction code](../../results/orientation-decoder-16480/support/green-contributions.tar.xz) · [Full-color outputs and both camera JPEGs](../../results/orientation-decoder-16480/support/cab.png)

![Native green channel for the two cab regions and both noise profiles, including the learned RGB residual and independently measured sectors](../../results/orientation-decoder-16480/support/green-contributions.png)

## Can the mixed frequencies predict a faint wire?

On the cab, a sum frequency has a repeatable phase relationship with the two wire families. We tested whether it predicts the weaker family’s complex amplitude in pixels withheld from the fit. We split each of sixteen disjoint 40 × 40 windows into three sets of green photosites. One set estimates the input tones. A second set from twelve other windows fits a local calibration. The last set scores predictions only in the four withheld windows. Each comparison uses the same fundamental and spatial-neighbor estimate.

| Simulated material, 96 fresh exposures per row | Unconstrained sidebands, clean error gain | Calibrated sidebands, independent clean error gain [95% interval] |
| --- | ---: | ---: |
| Independent | -0.706 dB | +0.001 [-0.002, +0.004] dB |
| Dark Crossing | -0.379 dB | +0.062 [+0.031, +0.095] dB |
| Bright Crossing | -0.357 dB | -0.027 [-0.047, -0.008] dB |
| Unrelated Sidebands | -0.766 dB | -0.001 [-0.005, +0.003] dB |
| Interrupted Dark Crossing | -0.333 dB | +0.034 [+0.007, +0.062] dB |
| Single Orientation | -2.162 dB | -0.004 [-0.011, +0.001] dB |

Sum and difference frequencies can also be present with an unrelated phase. Two scalar reliability weights, fit on 576 separate simulated exposures, limit their contribution using the independently observed phase coupling. The coefficient at zero evidence fits to zero. In the two real ISO 6400 ROIs, the fitted contribution averages 1.9% and 3.8% of the unconstrained increment. The resulting changes in withheld-green prediction are -0.0013 and +0.0006 dB. The 32 partitions per ROI reuse the same exposure. The independent ISO 100 reference is analyzed separately. This measurement uses the registered frequencies and has no full-image RGB inference path or full427 score. [Source, exact ROIs, weights, timings and intervals](../../results/unified-harmonic-prediction/summary.json) · [Independent calibration and real sensor-site observations](../../results/unified-harmonic-prediction/shrink.json.gz) · [Unconstrained control](../../results/unified-harmonic-prediction/rows.json.gz)

## Can repeated patches predict an unobserved green photosite?

One Bayer green phase identified image translations with similar structure. The other supplied the donor values. The target photosite and every zero displacement were excluded. Local matching compared 9 × 9 packed patches at eight candidate shifts and their reverses, using noise normalized squared distance. A simpler control averaged the four nearby sites on the same phase. All three predict the same held-out center.

On 32 independently simulated dark exposures in each of three photographic groups, local matching changes clean green PSNR against the nearby-site control by -0.76 / -1.09 / -1.76 dB for multiple textures, single textures and controls. The wide neighborhood sometimes crosses a different surface. On the nominal left cab the local match recovers 23.2% / 11.4% of independent ISO 100 contrast, versus 48.0% / 45.7% on the right. This is a green-channel measurement with no learned RGB decoder. [Source-weighted estimates, both noise profiles and native ROI provenance](../../results/unified-harmonic-prediction/green-neighbor.json) · [All source observations](../../results/unified-harmonic-prediction/green-neighbor-rows.json.gz)

![Native 160 × 160 nominal ISO 6400 green predictions and independently exposed ISO 100 comparison](../../results/unified-harmonic-prediction/green-neighbor.png)

## How much of each wire is measured on an independently aligned green lattice?

The two Bayer green photosites give separate measurements of each wire. One lattice sets the translation to the independently exposed ISO 100 image. The other measures signed modulation at that translation, using the prespecified frequency bands in native sensor coordinates. Reversing their roles gives a second estimate. On the left cab the two estimates average **62.2% / 55.1%** of the reference contrast in the original RAW. The circular-pupil decoder retains **50.8% / 28.4%** on the same sites, and Quality retains **6.0% / 7.5%**. On the right the corresponding pairs are 59.5% / 60.2%, 60.2% / 49.9%, and 19.4% / 12.4%. The RAW contains coherent signal in the weak left diagonal that each decoder attenuates. [Whole-crop amplitudes, per-phase registration and original observations](../../results/unified-green-lattice-reference/contrast.json) · [All 64-pixel measurement windows](../../results/unified-green-lattice-reference/windows.json.gz)

![Original green photosites and three reconstructions for both directions in each cab crop](../../results/unified-green-lattice-reference/two-green-phases.png)

Filled and open markers exchange the discovery and measurement lattices. The RAW bars show the estimated 95% range due to shot and read noise conditional on that fold's registration and the ISO 100 reference. On the weaker left diagonal the individual intervals span approximately 24–88% and 27–83%. The photograph pair also differs in aperture and exposure time. One ISO 6400 exposure therefore gives limited precision about the true contrast even when the reference direction is known. [Measurement implementation](../../../scripts/score_cab_green_phases.py)
