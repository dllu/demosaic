# GFX100S dark exposures and the shot-noise crossover

**Shot noise dominates the illuminated ISO100 example.** Using a spatial noise floor from the supplied 30-second GFX100S dark frame and a shot slope from an independent 1/170-second GFX100S photograph, the median estimated shot contribution was **98.35% of variance**. Shot contributed over half in all 102,400 sampled phase blocks and over 90% in **98.38%**. Both captures are 14-bit ISO100. In the dark ISO6400 cab shadows, the estimated split depends strongly on which established camera noise profile is used. [Measurements, input SHA256 and method](results/packed-unfolded-v1/dark/gfx100s.json) · [Public RAWs and source checksums](results/packed-unfolded-v1/dark/public-sources.json)

![GFX100S dark-field spatial RMS by ISO and estimated ISO100 shot share by signal](results/packed-unfolded-v1/dark/dark-and-shot.png)

## What the seven darks measure

The November 29 captures DSCF3966–3972 are one lens-capped GFX100S RAF per ISO, each 30 seconds. All are 14-bit RGGB. For each file, 25 native 512 × 512 windows cover the visible sensor on a regular grid. The calculation preserves black-subtracted negative samples. It measures half the variance of disjoint same-phase pixel differences horizontally and vertically, then takes the median across windows within each phase. The table takes the median of the four phase variances, then converts its square root to DN16, where sensor white is 65,535. The four phases remain separate in the figure and receipt. The trimmed column discards the outer 0.1% at either end of the difference distribution within each window.

| ISO | Spatial dark RMS, DN16 | Trimmed spatial dark RMS, DN16 |
| ---: | ---: | ---: |
| 50 | 6.11 | 3.62 |
| 100 | 11.55 | 5.85 |
| 200 | 11.71 | 9.63 |
| 400 | 18.99 | 17.53 |
| 800 | 21.80 | 19.23 |
| 1600 | 40.71 | 38.15 |
| 3200 | 73.96 | 70.13 |

The measurements include electronic read noise, thermal/dark-current fluctuations, quantization and fine fixed-pattern differences present in these RAFs. “Shot share” here counts incident photons. Thermally generated electrons also exhibit Poisson fluctuations. [EMVA 1288 Linear, section 3.1](https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf) Differencing suppresses shared row or column offsets, and the trimmed estimates are less sensitive to sparse extremes. With one exposure per ISO, persistent hot sites and temporal outliers cannot be separated at that setting. Shorter and repeated exposures at fixed ISO would separate the short-exposure floor from long-exposure effects. The training runs used synthetic sensor augmentation. These seven RAWs were read for diagnosis and their pixels were kept out of training.

## Where shot noise wins

In normalized camera units the model is `variance = a × signal + b`. The two terms are equal at `signal = b/a`. For a comparison independent of the intercept fitted from the illuminated photo, the graph uses the slope `a = 2.7955 × 10⁻⁵` estimated from locally flat patches in the public GFX100S frame, and four spatial floors from the ISO100 dark. The red, green-on-red-row, green-on-blue-row and blue phase crossovers were **0.031%, 0.190%, 0.245% and 0.032% of sensor white**, respectively. The estimated fraction of phase blocks above 90% shot contribution ranges from 98.03% to 98.70% when substituting the ends of the fitted slope interval. This sensitivity check holds the single dark exposure fixed.

Each counted block averages 8 × 8 samples of one Bayer phase within a 16 × 16 sensor square. Blocks containing a same-phase sample at or above 0.99 of white are excluded. The variance fractions are model estimates. Texture can affect a single-photo fit, and the camera's 30-second processing can differ from its short-exposure processing.

Four public, CC0 RAWs were downloaded into a local cache and SHA256-verified. All fit positive shot slopes. The public GFX100S, GFX50R and Sony a7R II fits put their read intercept on the nonnegative boundary at zero. A well-lit scene alone gives little information about a small intercept. The Leica Q2 fit gave a positive intercept and a median shot share of **96.72%**. Only the GFX100S has a supplied dark at matching ISO. The archive asks for illuminated, cap-off scenes, making it appropriate for the light side of this comparison. [Raw sample repository](https://raw.pixls.us/) · [Files, licenses and hashes](results/packed-unfolded-v1/dark/public-sources.json)

## Underexposed platform and cab

The three standing railway RAFs gave insufficient intensity span for a fresh joint slope/intercept fit with the standard automatic estimator. For the two ISO6400 RAFs, the results below apply the existing nominal and nearby DSCF3879 profiles in sensor-linear units. The dark sweep ends at ISO3200 and these railway files use the 16-bit mode. Their results therefore describe sensitivity to the two established profiles.

| ISO6400 scene or region | Median shot share, nominal prior | Median shot share, nearby DSCF3879 prior |
| --- | ---: | ---: |
| Platform frame, sampled grid | 46.8% | 86.0% |
| Cab frame, sampled grid | 41.9% | 83.5% |
| Cab, left fine mesh | 44.9% | 85.1% |
| Cab, right fine mesh | 48.6% | 86.9% |

The nominal prior crosses at 0.512% of white and the nearby prior at 0.073%. Midtones are shot-dominated under either profile. For the nominal prior, electronic and other signal-independent noise accounts for just over half the estimated variance in the median cab block. This is the region where discarding the read term would most change restoration. [Existing GFX profiles](gfx-green-mesh.md) · [Restoration and native detail comparisons](packed-unfolded-review.md#native-capture-review)

## What changed in restoration

Corpus 100k EMA restored four different native dark windows at each ISO, with zero overlap with the windows used to estimate the noise floor. Both runs used the same nominal ISO-scaled shot slope. Replacing the nominal intercept with the mean measured spatial variance across phases changed RMS about black from 4.74 to 3.71 DN16 at ISO200, from 45.19 to 46.08 at ISO100, and from 52.63 to 52.66 at ISO3200. The change is mixed even on the dark frames. The spatial diagnostic remains separate from the default short-exposure noise profile. [All seven settings, black bias and centered RMS](results/packed-unfolded-v1/dark/restored-null.json)

The analysis can be replayed with `python scripts/analyze_dark_sweep.py OUTPUT.json --dark DARK_RAFS... --light LIT_RAWS...` and `python scripts/plot_dark_sweep.py OUTPUT.json`. Only derived statistics and source identities are published. [Analysis](../scripts/analyze_dark_sweep.py) · [Figure](../scripts/plot_dark_sweep.py)
