# Repeat-exposure noise and reference white

The 12k joint optical model trails Quality by 0.186 / 0.244 / 0.244 dB in total linear SNR on the 512-photo, six-exposure panel. Its performance varies with the amount of the crop above reference white. The groups below use the maximum RGB channel in the central 104×104 scoring area of each clean photo after exposure. Each source contributes one paired SNR difference per noise level. [Six-repeat canonical scores](../../results/measured-output-12000/confirm-snr.json) · [Group counts, intervals and six checkpoint identities](../../results/unified-repeat-targets/source-strata-summary.json)

| Fraction of pixels above reference white | Photos | Total SNR change vs Quality, low / middle / high (dB) | Random-only SNR change (dB) |
| --- | ---: | ---: | ---: |
| Zero | 368 | +0.104 / +0.054 / +0.020 | −0.182 / −0.283 / −0.200 |
| Positive, up to 1% | 27 | +0.005 / −0.082 / −0.056 | −0.043 / +0.028 / −0.088 |
| Over 1% | 117 | −1.141 / −1.218 / −1.115 | −0.865 / −0.314 / −0.527 |

On the brightest quartile by mean camera radiance, average total and random-only differences across the three noise levels are −0.821 and −0.454 dB. The darkest quartile gives +0.054 and −0.082 dB. An eight-fold, source-held-out regression on source brightness, clipping, color, contrast, detail and CFA pattern explains 35.0% of between-source variation in the total difference and 0.8% in the random-only difference. Exposure and the choice of reference white warrant separate measurements. Excess variability between repeated reconstructions remains visible even among the 368 sources that stay completely below white. [Grouped observations](../../results/unified-repeat-targets/source-strata.json.gz) · [Analysis source](../../results/unified-repeat-targets/accounting-code.tar.xz)

## Same Bayer observations, two definitions of the target

A prespecified random subset of 128 of the 512 sources supplied 2,304 detector exposures. Each input was reproduced from integer ADC codes generated on the original A100 and checked against the original observation hash. Both models ran on those same samples. Against the historical target the largest absolute discrepancy from the original per-source total SNR was 0.000006 dB. The reference-white scoring target bounds exposed RGB before transporting it into camera space. The physical target retains the scene radiance above reference white. A third comparison applies the same bounded linear RGB rendering to each model and then measures it in camera space. [Checkpoint bindings, all intervals and replay discrepancy](../../results/unified-repeat-targets/domain-summary.json) · [Per-source error, signal and variance](../../results/unified-repeat-targets/domain-observations.json.gz) · [Exact-input replay](../../results/unified-repeat-targets/domain-source.tar.xz)

| Joint optical 12k minus Quality, mean paired total SNR | Low noise | Middle | High |
| --- | ---: | ---: | ---: |
| Historical reference white | −0.069 dB | −0.152 dB | −0.192 dB |
| Physical camera radiance | +0.103 dB | +0.044 dB | +0.028 dB |
| Common bounded rendering | +0.167 dB | +0.049 dB | −0.003 dB |

All three physical-target differences have source-bootstrap intervals spanning zero. With common bounded rendering the intervals are +0.080 to +0.285, +0.015 to +0.083 and −0.024 to +0.016 dB. For the unbounded predictions the repeat-variance deficits are 0.191, 0.194 and 0.200 dB. Changing only the target leaves these paired random-only differences identical because the same signal-power factors cancel. Even with a common bounded rendering the model trails by 0.239 and 0.181 dB in middle- and high-noise random-only SNR. Both an output-target mismatch and a difference in denoising contribute to the historical result. The full 512-source extension evaluates the same two domains for both models. [Evaluator](../../../scripts/confirm_spectral_snr.py) · [Rendering equations](../../../scripts/repeat_radiance_targets.py)

The two 96×96 crops below use the first high-noise draw. The shadow is displayed at +2 EV. Quality and the joint model both smooth fine shading along the ornament compared with the physical target. The bright crop uses −1 EV to reveal the stored highlight color. Bounding the clean RGB makes the pale surface visibly greener. The two clean targets agree in the shadow crop. [Source IDs, ROI, CFA, exposure, noise and model hashes](../../results/unified-repeat-targets/target-triplets.json)

![Native dark ornament, noisy Malvar, Quality, joint optical, physical target and reference-white target](../../results/unified-repeat-targets/shadow-targets.png)

![Native bright surface with the same five columns](../../results/unified-repeat-targets/high-targets.png)

## All 512 photos with the two target conventions

The full same-exposure replay of the joint optical 12k checkpoint covers all 9,216 Bayer observations. Each set of six reads matches the original observation hash, camera transform and noise parameters. Against the physical radiance target the model gains total SNR over Quality at low and middle noise, with source-paired 95% intervals above zero. The high-noise interval includes zero. The historical scoring contract still favors Quality at all three levels.

| Candidate minus Quality, dB | Low | Middle | High |
| --- | ---: | ---: | ---: |
| Historical total SNR | −0.186 | −0.244 | −0.244 |
| Physical total SNR | +0.287 [+0.129, +0.438] | +0.154 [+0.029, +0.272] | +0.081 [−0.034, +0.190] |
| Total SNR with both reconstructions bounded at reference white | +0.098 | +0.029 | +0.007 |
| Physical repeat-only SNR | −0.331 | −0.274 | −0.269 |
| Repeat-only SNR after bounding both reconstructions | −0.171 | −0.200 | −0.156 |

Bounding both outputs also removes part of their repeat variance in highlights. On unbounded samples the direct six-exposure variance remains higher for the joint model, including at low noise where its total error is smaller. [Full 512-source means, intervals and definitions](../../results/unified-repeat-targets/measured-output-12000/summary.json) · [Comparison with the original evaluated exposures](../../results/unified-repeat-targets/measured-output-12000/historical-agreement.json) · [Per-source absolute component measurements](../../results/unified-repeat-targets/measured-output-12000/domains.json.gz)

### Read-noise-calibrated 16k decoder

At 16k, the calibrated single decoder beats Quality in total SNR at each noise level when both predictions are compared with physical radiance. The high-noise gain is +0.168 dB, with a paired 95% interval of +0.060 to +0.276 dB and wins on 366 of 512 photos. A common bounded rendering also favors the decoder at all levels, although the high-noise gain is only +0.016 dB. All six-read observations and every historical per-photo SNR score reproduce exactly. [Full measurements and source-paired intervals](../../results/unified-repeat-targets/fusion-origin-16000/summary.json) · [Exact replay agreement](../../results/unified-repeat-targets/fusion-origin-16000/historical-agreement.json)

| Transported 16k minus Quality, dB | Low | Middle | High |
| --- | ---: | ---: | ---: |
| Historical reference-white total SNR | −0.188 | −0.242 | −0.229 |
| Physical total SNR | +0.312 [+0.162, +0.460] | +0.202 [+0.076, +0.326] | +0.168 [+0.060, +0.276] |
| Total SNR after bounding both outputs | +0.111 | +0.041 | +0.016 |
| Physical repeat-only SNR | −0.325 | −0.276 | −0.269 |
| Repeat-only SNR after bounding both outputs | −0.116 | −0.190 | −0.169 |

The camera model preserves more of the physical highlight signal, while its predictions vary more across independent readings. On unbounded predictions all three intervals for the repeat-only deficit exclude zero. The noise difference persists under bounded rendering at middle and high noise. [1,536 source-by-noise observations with the two error components](../../results/unified-repeat-targets/fusion-origin-16000/domains.json.gz) · [Executable evaluator and recipe](../../results/unified-repeat-targets/fusion-origin-16000/evaluator.tar.xz)

### What accounts for the 427-photo PSNR gain?

The same 16k checkpoint gains +0.0205 dB on average over 427 photos, seven noise/exposure conditions and four Bayer patterns. In the ADC-only condition it gains +0.261 dB [ +0.236, +0.286 ]. In the highlight condition it loses 0.111 dB [−0.157, −0.069]. Gains in the noisy conditions are much smaller. Each interval resamples whole source photos after averaging their four Bayer phases. The historical 427-photo sRGB score and the 512-photo physical camera SNR use different observations, color spaces and targets. [Condition intervals and source characteristics](../../results/unified-repeat-targets/primary-attribution.json) · [Source-level rows](../../results/unified-repeat-targets/primary-attribution-rows.json.gz)

| sRGB PSNR difference from Quality, dB | ADC only | ISO 100 | ISO 1600 | ISO 12800 | Shadows | Highlights | Legacy noise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Read-noise-calibrated 16k | +0.261 | +0.007 | −0.003 | −0.008 | +0.002 | −0.111 | −0.005 |
| Joint optical 12k | +0.220 | −0.013 | −0.012 | −0.003 | −0.002 | −0.141 | −0.010 |
| Higher decoder rate 12k | +0.142 | −0.075 | −0.058 | −0.032 | −0.027 | −0.220 | −0.046 |

The 16k model's mean advantage was +0.028 dB in the quartile with the fewest bright pixels and +0.008 dB in the quartile with the most. Ranking the same photos by fine luminance contrast gave +0.024, +0.010, +0.019 and +0.029 dB. For these descriptive groupings, brightness and spatial contrast are measured on the ADC-only reference after the recorded camera matrix and white balance. No training samples or weights were selected from these comparisons. [Hash-bound grouping and scoring programs](../../results/unified-repeat-targets/primary-attribution-source.tar.xz)

## Circular-pupil decoder on six independent readings

The circular-pupil decoder and Quality each reconstructed six independent Bayer readings from 512 held-out photographs at each noise level. The historical metric uses a reference-white-limited target. The physical metric uses the integrated radiance before reference white. The third convention applies the same bounded transform to both predictions and the target. The repeat score measures variation across the six estimates. All differences below are in dB relative to Quality.

| Metric and domain | Low gain | Middle gain | High gain |
| --- | ---: | ---: | ---: |
| Historical reference white, total | -0.198 [-0.287, -0.113] | -0.253 [-0.339, -0.171] | -0.246 [-0.324, -0.175] |
| Physical radiance, total | +0.330 [+0.183, +0.479] | +0.207 [+0.077, +0.336] | +0.158 [+0.047, +0.269] |
| Physical radiance, repeat only | -0.248 [-0.411, -0.078] | -0.251 [-0.347, -0.151] | -0.260 [-0.322, -0.198] |
| Common bounded rendering, total | +0.099 [+0.055, +0.146] | +0.029 [+0.004, +0.053] | -0.002 [-0.019, +0.015] |
| Common bounded rendering, repeat only | -0.050 [-0.167, +0.068] | -0.171 [-0.227, -0.116] | -0.165 [-0.189, -0.141] |

Brackets give 95% source-paired intervals for individual comparisons. The physically defined total improves at all three noise levels. The fluctuations between individual reconstructions are larger at all three. This distinction matters for dark surfaces with weak texture. [Physical and bounded totals, repeat variance and individual crops](../../results/circular-pupil-576/target-domains.json) · [Exact companion reference-white replay](../../results/circular-pupil-576/physical-reference-white.json.gz) · [Native sky, mesh and exact targets](shared-decoder.md#training-the-decoder-on-circular-pupil-images)

## Longer camera and optical-teacher trajectories

At each checkpoint the two models saw six independently acquired Bayer observations of each of the same 512 photos at each noise level. Differences below are in dB relative to Quality.

| Standalone EMA | Total physical radiance, low / mid / high | Repeat only, low / mid / high | Common bounded render, low / mid / high |
| --- | --- | --- | --- |
| [Physical camera 24k](../../results/physical-camera-24000/target-domains.json) | +0.247 / +0.162 / +0.138 | -0.212 / -0.154 / -0.211 | +0.062 / +0.010 / -0.011 |
| [Optical teacher 24k](../../results/frame-teacher-24000/target-domains.json) | +0.318 / +0.200 / +0.129 | -0.388 / -0.278 / -0.263 | +0.109 / +0.040 / +0.009 |
| [PSF initialization 32k](../../results/psf-initialized-32000/target-domains.json) | +0.351 / +0.225 / +0.191 | -0.558 / -0.375 / -0.295 | +0.139 / +0.053 / +0.021 |

All three improve total sensor-radiance SNR while retaining greater repeat variance than Quality at each noise level. Each row links the paired uncertainty, individual measurements and target definitions. [Training histories and native-image reviews](optical-teacher-controls.md)
