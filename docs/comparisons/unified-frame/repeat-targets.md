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
