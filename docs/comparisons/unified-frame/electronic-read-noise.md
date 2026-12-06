# Electronic read noise in the unified camera model

On five unseen Canon scenes the 8k paired-lens model gains **0.309 dB** by accounting for the camera's electronic read pedestal in the coordinates supplied to its decoder. Every scene improves. Its score rises from 53.456 to **53.765 dB**. Quality still leads at 53.978 dB. On the four known-camera scenes the same change reaches **54.431 dB**, 0.094 dB above Quality. Both comparisons use identical learned tensors and noisy inputs. [Measured scenes and paired intervals](../../results/unified-electronic-read-noise/comparison.json) · [Weight and policy binding](../../results/unified-electronic-read-noise/weight-policy.json)

| Model and coordinates | Known CFA PSNR | Unseen CFA PSNR | Unseen change, paired 95% interval |
| --- | ---: | ---: | --- |
| Paired lens 8k, training calibration | 54.399 | 53.456 | Reference |
| Paired lens 8k, electronic pedestal | 54.431 | 53.765 | +0.309 [+0.074, +0.613] |
| Source radiance 6k, training calibration | 54.402 | 53.581 | Reference |
| Source radiance 6k, electronic pedestal | 54.442 | 53.847 | +0.266 [+0.067, +0.509] |
| Quality | 54.337 | 53.978 | |

The intervals resample whole scenes. The original 54 input groups yield 72 known and 90 unseen camera crop scores. Each scene contributes equal weight to its panel. On the 8k model, transporting fixed linear-light endpoints instead lowers unseen PSNR to 53.311 dB. Scaling the black endpoint by read standard deviation reaches 53.563 dB. [All four interventions on the 8k weights](../../results/unified-electronic-read-noise/paired8k-measured.json.gz) · [6k replication](../../results/unified-electronic-read-noise/source6k-measured.json.gz)

## Why gain and read noise matter separately

The earlier synthetic schedule couples seven nonzero shot gains to seven read variances. At its largest gain, the paired read noise is only 1.25 electrons RMS. In an independent test we held shot gain and the Poisson draws fixed, then varied the read noise on the same 48 validation photographs. Increasing read noise from 0.8 to 4.5 electrons at gain 0.0035 widens the 8k model's rendered-PSNR deficit from 0.242 to 2.056 dB. Correcting the pedestal recovers **0.756 dB** [0.503, 1.027]. At 8 electrons, outside the original Quality sampler's 0.7–5 range, it recovers 0.858 dB and still trails Quality by 3.203 dB. At gain 0.00005 the same change can reduce PSNR. [Source IDs, crop coordinates, transforms and exclusions](../../results/unified-electronic-read-noise/plan.json) · [All 576 observations and variants](../../results/unified-electronic-read-noise/transport-rows.json.gz)

![Rendered PSNR relative to Quality at three fixed gains and four read-noise levels, with source-paired 95% intervals](../../results/unified-electronic-read-noise/gain-read-grid.png)

For shot gain $a$ and read variance $b$, the input-referred read noise is $\rho=\sqrt{b}/a$ electrons. The centered signed GAT subtracts $2\sqrt{\rho^2+3/8}$ in stabilized-noise units. The new option interpolates the training read pedestal in log gain, then transports the existing black and span to the actual exposure's pedestal and noise scale. This is one affine coordinate change before the trained trunk, undone on return to physical radiance. The Bayer samples and the exact signed-GAT inverse use the measured gain and read variance throughout. The operation has no trained weights and uses no tile extrema. The ADC-only and pure Gaussian coordinates retain their existing definitions. [Camera stem](../../../src/demosaic/unified_camera_stem.py) · [Numerical controls and source](../../results/unified-electronic-read-noise/study-source.tar.xz)

The trainer also supports continuously sampling shot gain within log strata and independently drawing 0.7–5 read electrons on ordinary photographic, native-camera-simulation and flat exposures. One third of nonzero draws retain the original profiles. The matched 8k continuation has since completed and was compared on an independent set of 48 photographs across gain, read noise and digitizer pedestals. [Follow-up measurements](photographic-response.md) The image comparisons here use the completed paired-lens 8k weights. [Training sampler](../../../scripts/naf_sensor_training.py)

## Native photographs with exact integrated targets

Each column uses the same native 96 × 96 sensor pixels, 0 EV display exposure, white balance, color matrix and sRGB transform. Each row changes only the simulated read noise. Source 4 and source 28 have the largest average absolute luminance gradient among the first crops of each batch in their respective halves of the random selection. The blue and green smooth crops are the first selections in the two halves. The clean targets come from the simulated camera irradiance. [Native coordinates, checkpoint hashes, conditioning and observation hashes](../../results/unified-electronic-read-noise/native.json)

![An array of contacts and wires, with noisy Bayer, Quality, original unified, transported unified and exact target](../../results/unified-electronic-read-noise/source-4.png)

![Camera lens engraving and dark barrel, with the same methods and exact target](../../results/unified-electronic-read-noise/source-28.png)

At high read noise, the lower barrel acquires a broad purple cast in the 8k model. Pedestal transport reduces it. Both reconstructions lose the faint engraved lettering visible in the target. The contacts retain their positions, but both methods soften their fine rings. The smooth blue and green crops retain broad gradients at both read levels. [Blue crop](../../results/unified-electronic-read-noise/source-0.png) · [Green crop](../../results/unified-electronic-read-noise/source-24.png)

## Local variance in signed GAT space

A separate experiment tabulated the transformed standard deviation for compound Poisson and Gaussian noise over 96 photon levels and 64 read-noise levels. On 96 independent settings with 200,000 draws each, the mean absolute standard-deviation error was 0.0016 stabilized-noise units. We supplied the interpolated variance to the 2k decoder using a local seven-by-seven same-phase Bayer mean, keeping its other inputs fixed. The observations match the A100 six-repeat panel for all 128 sampled photographs and three noise settings. [Quadrature and Monte Carlo check](../../results/unified-electronic-read-noise/moment-check.json) · [Repeat observations and brightness partitions](../../results/unified-electronic-read-noise/photon-rows.json.gz)

At high noise, excess repeat variance is 1.56% of Quality's MSE. The local map removes only 0.034 percentage points. Integrated-radiance SNR changes by −0.063 dB [−0.187, +0.014] across all 128 photos and −0.156 dB [−0.345, −0.015] on smooth regions. Below one expected photon it loses 0.482 dB across 52 contributing images. This intervention changes the noise channel of a frozen decoder. The new training branch keeps the original noise channel and varies the detector exposures themselves. [All brightness and texture partitions](../../results/unified-electronic-read-noise/photon-summary.json)


## Independent panels and fixed native replay of the electronic pedestal

Using the same paired-lens 8k neural tensors, the pedestal policy scores 37.243 dB on 427 photographs, 54.431 dB on known cameras and 53.765 dB on unseen cameras. The 512-photo repeat SNR differences from Quality are −0.156, −0.226 and −0.197 dB from low to high gain. [Source-bound primary rows](../../results/unified-electronic-read-noise/pedestal-policy/primary.json) · [Six independent redraws](../../results/unified-electronic-read-noise/pedestal-policy/confirm-snr.json)

The nominal left cab mesh retains 41% and 28% of the two ISO 100 directions. The right retains 47% and 39%. Under station-fit conditioning those pairs are 39% and 31%, and 44% and 37%. The plaque at +2 EV has a 4.09 px star transition and 0.66 px median RGB spread using the embedded lens calibration. The fixed test also contains the +4 EV IFC at conditioning ISO 700, 1600 and 2500, the exact bark and fur targets, the station and both cab JPEGs. [All 37 coordinates and input hashes](../../results/unified-electronic-read-noise/pedestal-policy/fixed-run.json) · [Cab and camera JPEGs](../../results/unified-electronic-read-noise/pedestal-policy/cab.png) · [Platform and sky](../../results/unified-electronic-read-noise/pedestal-policy/platform.png) · [Exact targets](../../results/unified-electronic-read-noise/pedestal-policy/exact-targets.png) · [Additional camera crops](../../results/unified-electronic-read-noise/pedestal-policy/three-cameras.png)

## Fitting the sensor coordinates against measured errors

We fitted the stabilized black coordinate, feature span and noise channel of the continuous-noise 8k model as smooth functions of shot gain and read electrons. The model used twelve coefficients. We measured finite differences on 768 training crops, balanced three source types and selected regularization by holding out complete training scenes or image shards. On 320 new draws from the same banks, paired measured-site PSNR changed by −0.037 dB (95% scene interval −0.106 to +0.006). On photographs, physical PSNR changed by +0.009 dB and rendered PSNR by −0.018 dB. Native-camera simulations changed by −0.007 and +0.001 dB respectively. These draws can share source scenes with training. The fitted calibration showed no clear broad gain. [Coefficients, training sources and scene intervals](../../results/unified-electronic-read-noise/source-coordinate-fit.json) · [All sensor sensitivities and validation draws](../../results/unified-electronic-read-noise/source-coordinate-observations.json.gz) · [Frozen source](../../results/unified-electronic-read-noise/source-coordinate-code.tar.xz)


## Can a noise-dependent output kernel recover the remaining camera PSNR?

We fitted static and gain-dependent coefficients on the central decoder features and their axial and diagonal differences on 2,048 training draws. Five folds kept a photographic shard or camera source together. A static kernel won the training comparison. On 512 fresh draws the average physical PSNR change was +0.012 dB on photographs, −0.004 dB on registered paired sites and −0.0004 dB on native camera radiance. The rendered photographic difference was −0.021 dB (95% source-grouped interval −0.053 to +0.009). All five intervals include zero. The fit remains a scoped control. [Source counts, intervals, checkpoint and timings](../../results/unified-optical-response/sensor-kernel-holdout.json) · [Training draws and fitted coefficients](../../results/unified-optical-response/sensor-kernel-fit.json.gz) · [Validation errors](../../results/unified-optical-response/sensor-kernel-validate.json.gz) · [Replay source](../../results/unified-optical-response/sensor-kernel-source.tar.xz)

## Can the decoder use the read variance to change its RGB kernel?

We crossed two electronic read variances with a shared photon draw, lens position, gain and ADC calibration. A 2,560-crop A100 fit selected a read-dependent center, axial and diagonal contribution to the continuous 8k model’s existing RGB convolution. It took 356.4 seconds. Validation took 134.0 seconds on 768 fresh draws with different read levels, including genuine paired RAW measurements. Source scenes or training shards can recur. Relative to the 8k parent, photographic linear PSNR gains 0.025 dB (95% scene/shard interval +0.001 to +0.059). Rendered PSNR gains 0.047 dB (+0.014 to +0.095), including +0.113 dB at 3.8 read electrons. The paired RAW mean changes by −0.001 dB (−0.020 to +0.019). [Source-wise results](../../results/unified-electronic-read-noise/crossed-read-kernel.json) · [Training coefficients and observations](../../results/unified-electronic-read-noise/crossed-read-fit.json.gz) · [Validation draws](../../results/unified-electronic-read-noise/crossed-read-validate.json.gz) · [Frozen source](../../results/unified-electronic-read-noise/crossed-read-source.tar.xz)

A separate fit learns how much **signed low-frequency Bayer residual** to return. It starts with the single camera-weight average and uses two interleaved sets of uncensored sensor sites. On 1,792 training examples the fit keeps 1.10% of the 5-site-width Gaussian residual and 4.29% of the 14-site-width residual. The two terms gated by agreement between the interleaved sites receive effectively zero weight. On 736 fresh examples this gains 0.007 dB in physical photographic PSNR and 0.009 dB on measured training-camera sites (paired interval −0.017 to +0.043). Returning half of the broad residual loses 0.331 dB on those sites. The fit took 246.9 seconds on the A100. [Fitted residual weights and grouped intervals](../../results/unified-electronic-read-noise/coarse-innovation.json) · [Full training and validation](../../results/unified-electronic-read-noise/coarse-innovation-validate.json.gz) · [Frozen programs](../../results/unified-electronic-read-noise/coarse-innovation-source.tar.xz)

| Method | Independent known-camera CFA PSNR | Independent unseen-camera CFA PSNR |
| --- | ---: | ---: |
| Quality | 54.337 | 53.978 |
| Continuous 8k baseline | 54.342 | 53.606 |
| 8k with read-conditioned kernel | 54.336 | 53.606 |
| Camera-weight average | 54.291 | 53.649 |
| Weight average with fitted coarse residual | 54.304 | 53.661 |

Every method received the original 72 known and 90 unseen observations under the same blind FP32 inference and source aggregation. Each composed intervention still trails Quality on unseen cameras. These two coefficient studies cover the measured camera panels and scoped photographic controls. Their full427, repeat-SNR and fixed-camera-crop results remain unmeasured. [Camera inputs, coefficients, checkpoint identities, two exact crop records and scores](../../results/unified-electronic-read-noise/innovation-cameras.json) · [Individual observations](../../results/unified-electronic-read-noise/innovation-camera-rows.json.gz)

The 96-pixel native crops share a gain of 0.0018, 3.8 read electrons and a common display exposure within each row. All four unified variants retain the broad stem and raised contours. Leaf speckles and fine ridges on the relief are still softer than their exact targets. The changes between the two fitted variants and their respective parents are small at this scale.

![Noisy, continuous 8k, read fit, averaged decoder, Quality, coarse residual fit and exact leaf crop](../../results/unified-electronic-read-noise/innovation-native-0.png)
![Same native transformations on the raised relief and its exact target](../../results/unified-electronic-read-noise/innovation-native-24.png)

## Does inversion of the signed GAT explain the shadow bias?

For an estimate of linear radiance $p$, clean radiance $t$ and signed transform $g$, we measured the exact inverse-transform remainder $(t-p)-(g(t)-g(p))(g^{-1})'(g(p))$. We fitted this remainder per shot gain, read-noise-adjusted signal, local variation and color on 1,472 examples from 254 training source groups. A second fit learned the whole signed radiance error with the same observables. Both used the camera-fusion weights. Saturated neighborhoods, borders and zero-shot observations were excluded. Training took 490.0 A100 seconds and validation took 249.9 seconds. [Code and fitting rules](../../results/unified-electronic-read-noise/signed-mean-code.tar.xz) · [Checkpoint, source splits and intervals](../../results/unified-electronic-read-noise/signed-mean.json)

| Linear PSNR change on disjoint sources | Inverse-transform remainder | Fitted full error |
| --- | ---: | ---: |
| Ordinary photos, 34 groups | +0.001 dB | −0.104 dB |
| Native camera simulation, 22 groups | +0.001 dB | −0.001 dB |
| Registered paired CFA, 9 scenes | +0.003 dB | +0.018 dB |

In the dark bins on paired cameras, the estimate falls short by 0.149 input-referred electrons on average. Transform curvature accounts for 0.010 electrons, with a whole-scene 95% interval of 0.005–0.015. The first-order error accounts for the other 0.139 electrons. The full-error fit also loses 0.208 dB rendered PSNR on ordinary photos. Neither adjustment offers a general replacement for learning an accurate radiance estimate. This diagnostic used 327 held-out exposures and the unchanged camera-fusion checkpoint. Its two analytical policies have no full427, fixed-camera or repeat-SNR score. [Training measurements](../../results/unified-electronic-read-noise/signed-mean-train.json.gz) · [Validation measurements](../../results/unified-electronic-read-noise/signed-mean-validate.json.gz)


The end-to-end radiance experiment uses a training score whose derivative with respect to predicted radiance is $(p-t)/(b_0+a\max(p,0))$. Here $a$ is shot gain and $b_0$ includes read variance, the variance-stabilizer offset, a code floor and a term for within-phase scene variation measured from the observation. This score estimates the conditional linear-radiance mean given the raw observation. It handles signed targets and the pure Gaussian limit. Clipped neighborhoods and unmeasured CFA channels are excluded from this term. The decoder, signed GAT and inference code retain the same parameterization. The matched continuation starts from the 8k continuous-noise optimizer and is scheduled for 4,000 updates. [Proper score](../../../scripts/physical_radiance_training.py) · [Analytical gradient, Gaussian limit, masking and conditional-mean tests](../../../tests/test_physical_radiance_training.py)

### Do neighboring detector rows share enough noise to explain the loss?

We measured spatially separated residuals along detector rows and columns on 336 registered training-camera crops from 66 scenes. A separate low-noise CFA reference selected smooth shadows. Differencing same-color rows four native pixels apart suppresses slow scene variation. The statistic is the covariance of those differences measured in separate groups of columns, divided by twice the predicted single-site variance. This includes error in the registered reference. Whole scenes were held out before summarizing the estimates. [All settings, grouped intervals and calibration](../../results/unified-electronic-read-noise/read-lines.json) · [Per-crop measurements](../../results/unified-electronic-read-noise/read-lines-observations.json.gz) · [Source](../../results/unified-electronic-read-noise/read-lines-source.tar.xz)

On the 12 held-out scenes with usable shadow rows, same-phase row covariance is 0.00050 of predicted site variance (95% scene interval 0.00022–0.00081). Column covariance is close to zero. An independent Poisson–Gaussian control gives −0.00007 on rows. Injecting a shared row perturbation with 0.15 times the site standard deviation recovers 0.0228 against an expected 0.0225. The darkest selection, where electronic noise supplies at least 20% of the predicted variance, gives an inconclusive row estimate. These data give little support for strong common line noise as the source of the photographic SNR deficit.

## Read-noise calibration with the decoder weights held fixed

A crossover used the same Bayer observations, signed GAT, decoder weights and FP32 inference for each pair. The intervention transports the camera stem's black origin between seven shot/read calibration profiles using the input-referred read noise. Quality scores 54.337 dB over four known scenes and 53.978 dB over five unseen scenes. Each scene contributes equally. [Checkpoint hashes, scene means and paired intervals](../../results/unified-electronic-read-noise/electron-origin-crossover.json) · [162 observations per policy and checkpoint](../../results/unified-electronic-read-noise/electron-origin-observations.json.gz) · [Replay sources](../../results/unified-electronic-read-noise/electron-origin-source.tar.xz)

| Decoder | Known, fixed → transported | Unseen, fixed → transported |
| --- | ---: | ---: |
| 16k weight average | 54.291 → 54.346 | 53.649 → 53.898 |
| PSF initialization, 12k | 54.317 → 54.300 | 53.593 → 53.786 |
| Camera-source trajectory, 26k | 54.241 → 54.299 | 53.493 → 53.834 |

For the weight average, the mean unseen-camera gain is 0.249 dB (paired scene bootstrap interval +0.059 to +0.517 dB). It leads Quality by 0.088 dB on D60-2 and 0.128 dB on Coulicoco. Its unseen mean still trails Quality by 0.080 dB, with the largest remaining loss on bedroom tapestry at 0.199 dB. The 0.009 dB lead on the known mean has a scene interval of −0.056 to +0.074 dB. These are small panels and several model choices have already used them. Full-photo and real-image replay of this inference policy is recorded separately. [Bound weight-average policy](../../results/fusion-origin-16000/policy.json)

The end-to-end continuation starts from the continuous 16k training state. It uses transported calibration, samples read noise log-uniformly between 0.5 and 12 electrons on continuous draws and retains the original discrete calibration on one third of noisy draws. From 16k to 20k the direct imitation of Quality fades to zero on ordinary photos and paired camera data. Before fading, the imitation masks blocks touching the ADC ceiling and excludes out-of-gamut complete RGB targets. The supervised comparison to Quality's error against the measured or simulated ground truth remains active. [Training options](../../../scripts/train_unified_naf.py) · [Ground-truth masks and fade](../../../scripts/radiance_distillation.py)

## Fitting the final RGB convolution to independent reads

We fitted the existing 1,728 RGB kernel weights of the transported 16k decoder against calibrated radiance and differences between independent noisy readings. The 576-dimensional design uses the decoder's actual native features and the derivative of its inverse signed GAT. Conditioning and inference cost are the same as in the parent. Of five whole-source folds, four selected regularization and fitted the coefficients. The fifth supplied 173 new observations from 55 source groups. The fit used 1,223 training examples from 316 groups. The fresh evaluation ran the complete model with FP16-stored weights. [Training, solver and grouped validation](../../results/repeat-kernel-16000/fit.json) · [Binding and standalone RGB kernel](../../results/repeat-kernel-16000/checkpoint.json)

On held-out native-camera simulations the fitted kernel improved repeat-only SNR by 0.042 dB [0.036, 0.048], while physical PSNR fell by 0.010 dB [−0.018, −0.004]. Ordinary-photo repeat SNR rose by 0.017 dB [−0.002, +0.034]. Paired real measured-site PSNR changed by +0.015 dB [−0.010, +0.048]. The small improvement in repeat variance comes with a measurable native-camera bias or detail cost. [All reference, parent and candidate errors](../../results/repeat-kernel-16000/holdout.json.gz)

### Testing a two-sided likelihood against real point lights

The signed tail calibration has 249 positive residuals above five standard deviations and 94 negative residuals below minus five, across 2.64 million dark, comparatively smooth measured sites. A positive code can also come from a genuine small light. We tested two ways of assigning a two-sided contamination probability before demosaicing. One predicts the center from the median of eight neighbors in the same CFA phase. The other requires disagreement with each of four opposite neighbor pairs and includes their intensity differences in the predictive variance. Both preserve saturated codes and restrict the correction to the brightness and residual range used for calibration. [Calibration tails](../../results/unified-native-sensor-v10/training-tail-calibration.json) · [Definitions and complete measurements](../../results/unified-native-sensor-v10/signed-readout/sensor.json)

On 7.78 million labeled sites from 20 other training shards, the directional test gained 0.002 dB over the one-sided likelihood. On 192 new Poisson–Gaussian simulations, it improved error at injected bright defects by 3.75 dB and worsened error on genuine, pixel-integrated point lights by 4.26 dB. The median correction raised these values to +8.12 and −9.57 dB. These are measurements at the Bayer sites before the network. The large error on compact lights makes either correction unsuitable as a compulsory preprocessing step. The trained reconstruction keeps the original one-sided policy. [Per-crop and simulated-source measurements](../../results/unified-native-sensor-v10/signed-readout/observations.json.gz) · [Executable evaluation](../../results/unified-native-sensor-v10/signed-readout/experiment.py)
