# Repeat-exposure noise and reference white

The 12k joint optical model trails Quality by 0.186 / 0.244 / 0.244 dB in total linear SNR on the 512-photo, six-exposure panel. Its performance varies with the amount of the crop above reference white. The groups below use the maximum RGB channel in the central 104×104 scoring area of each clean photo after exposure. Each source contributes one paired SNR difference per noise level. [Six-repeat canonical scores](../../results/measured-output-12000/confirm-snr.json) · [Group counts, intervals and six checkpoint identities](../../results/unified-repeat-targets/source-strata-summary.json)

| Fraction of pixels above reference white | Photos | Total SNR change vs Quality, low / middle / high (dB) | Random-only SNR change (dB) |
| --- | ---: | ---: | ---: |
| Zero | 368 | +0.104 / +0.054 / +0.020 | −0.182 / −0.283 / −0.200 |
| Positive, up to 1% | 27 | +0.005 / −0.082 / −0.056 | −0.043 / +0.028 / −0.088 |
| Over 1% | 117 | −1.141 / −1.218 / −1.115 | −0.865 / −0.314 / −0.527 |

On the brightest quartile by mean camera radiance, average total and random-only differences across the three noise levels are −0.821 and −0.454 dB. The darkest quartile gives +0.054 and −0.082 dB. An eight-fold, source-held-out regression on source brightness, clipping, color, contrast, detail and CFA pattern explains 35.0% of between-source variation in the total difference and 0.8% in the random-only difference. Exposure and the choice of reference white warrant separate measurements. Excess variability between repeated reconstructions remains visible even among the 368 sources that stay completely below white. [Grouped observations](../../results/unified-repeat-targets/source-strata.json.gz) · [Analysis source](../../results/unified-repeat-targets/accounting-code.tar.xz)
