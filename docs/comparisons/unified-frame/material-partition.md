# Separating measured wire contrast from the residual prediction

Fitting against exact rendered materials improved the weak nominal left cab diagonal from 27.1% to 28.9% of the independently exposed ISO 100 reference. A separate penalty on out-of-bounds texture and opposing residual contrast reduced that diagonal to 24.6%. It weakened all eight registered wire measurements. The right nominal crossing was the clearest in the ordinary control. The left remained dominated by one direction below the crossbar.

| Nominal and station-fit ISO 6400 | Left, two diagonals | Right, two diagonals |
| --- | ---: | ---: |
| Nominal, Quality | 6.0% / 7.6% | 18.8% / 12.4% |
| Nominal, Initial | 48.0% / 27.1% | 57.1% / 46.7% |
| Nominal, Matched control | 49.7% / 28.9% | 58.8% / 49.8% |
| Nominal, Separate supervision | 43.7% / 24.6% | 51.5% / 42.0% |
| Station fit, Quality | 15.0% / 16.6% | 24.3% / 19.9% |
| Station fit, Initial | 45.0% / 36.4% | 54.4% / 46.3% |
| Station fit, Matched control | 46.5% / 38.1% | 56.0% / 48.9% |
| Station fit, Separate supervision | 42.0% / 33.8% | 50.1% / 42.5% |

The two registered RAW exposures differ in aperture, exposure time and subject motion. All eight columns retain their native pixels. The separate JPEGs are photographic references. The green post stays in place across both candidates. The control gives stronger crossings on the right, while the ISO 100 image shows thinner wires and more detail inside the openings. [Pixel coordinates, display exposures, conditioning, hashes and source code](../../results/unified-material-partition/provenance.json)

![Native left and right cab samples at the nominal and station-fit noise levels](../../results/unified-material-partition/cab.png)

## Training and independent source test

The initial weights combine the previously fitted optical decoder and six-row directional output in one 33M network. Starting from those weights, each arm trained 3,456 coefficients in the same output convolution for 384 updates on 1,536 exposures. The GB10 job took 731.65 seconds for both fits together, sharing the frozen forward pass. Both used new AdamW optimizers and separately tracked EMA weights. The 340 training shards and 86 held-out shards are disjoint. Camera test captures were excluded. The second arm adds a penalty when the RGB branch opposes a measured, target-aligned wire and when either branch changes past the end of the wire. [Control weights and training](../../results/partition-control-384/checkpoint.json) · [Separate supervision and training](../../results/partition-signed-384/training.json) · [Training objective](../../../scripts/material_partition_training.py)

We drew 172 new acquisitions from all 86 reserved shards. The exported weights differ only at the final convolution. A shared-trunk replay reproduced the complete individual model forwards exactly across 14 checks spanning photos, flats, optics and both materials. Intervals resample whole source shards. The signed response projects each predicted strand change onto the actual antialiased RGB change across four coupled material states. [All observations, checkpoint identities and intervals](../../results/unified-material-partition/heldout.json)

| Separate supervision minus control | Sensor PSNR, dB | Display PSNR, dB | Projected contrast, percentage points |
| --- | ---: | ---: | ---: |
| Factorial | +0.104 (-0.008 to +0.275) | +0.097 (+0.003 to +0.241) | -2.421 (-3.947 to -1.216) |
| Woven | -0.015 (-0.063 to +0.034) | -0.015 (-0.050 to +0.021) | -1.667 (-2.259 to -1.139) |
| Photo | +0.131 (-0.014 to +0.345) | +0.056 (-0.020 to +0.159) | — |
| Flat | +0.145 (-0.163 to +0.447) | +0.014 (-0.274 to +0.301) | — |
| Optics | -0.004 (-0.020 to +0.011) | +0.005 (-0.004 to +0.016) | — |

The fitted penalty improved on both finite materials. The separate supervision chiefly reduced the measured contribution to true strands. The change in the ordinary RGB contribution was below one tenth of a percentage point for each material. This explains why the synthetic objective could improve at the same time as the photographed mesh weakened.

![Native noisy, seed, matched control, separate supervision and exact architectural target](../../results/unified-material-partition/heldout-1.png)

![Native noisy, seed, matched control, separate supervision and exact optically sharp shaded target](../../results/unified-material-partition/heldout-4.png)

![Native noisy, seed, matched control, separate supervision and exact woven target](../../results/unified-material-partition/heldout-6.png)

## Real skies, lettering and other cameras

Both fits preserve a smooth overcast station sky. Dark diamond interiors remain visible in the platform chain-link fence and fine foliage edges merge sooner than in the ISO 100 reference. The +4 EV IFC open sky looks smooth at conditioning ISO 700, 1600 and 2500. At ISO 700 the visible helipad struts are easier to follow than at 2500. Both fits reduce the colored rims at the plaque stars relative to Quality. The camera JPEG resolves more of the embossed numerals. On the exact targets both lose roof detail in Almaty and retain the dark Handorf timber edges. On the separate Q2 / Sony / GFX 50R crops the Q2 shadow gradient remains smooth, the highlight on the aircraft clips, and the masonry seam remains visible. [Control station](../../results/partition-control-384/platform.png) · [Separate supervision station](../../results/partition-signed-384/platform.png) · [Control plaque profiles](../../results/partition-control-384/plaque-profiles.json) · [ISO 700 IFC](../../results/partition-signed-384/ifc-iso700.png) · [ISO 1600](../../results/partition-signed-384/ifc-iso1600.png) · [ISO 2500](../../results/partition-signed-384/ifc-iso2500.png) · [Other cameras](../../results/partition-signed-384/three-cameras.png)

The control scored 37.253 dB on 427 photos and 54.319 / 53.941 dB on known / unseen cameras. Quality scored 37.247 and 54.337 / 53.978 dB on the same inputs. [Matched photo and camera observations](../../results/partition-control-384/paired-primary.json) · [All checkpoint comparisons and six-read results](optical-teacher-controls.md)


## Texture past a physical strand ending

In 96 controlled crossings with shared photon and read draws, the control had 20.24% absolute signed transfer at the 95th percentile, 6–12 pixels beyond a strand. Separate supervision reduced it to 15.35%. Quality measured 4.53% on the same observations. The reduction comes with lower contrast on the real cab. [Control junctions](../../results/partition-control-384/crossing-leakage.json) · [Separate-supervision junctions](../../results/partition-signed-384/crossing-leakage.json)

The existing detector computes complementary green-phase templates before summing their local agreement. We tested whether keeping each signed phase score separately could predict the remaining green error. A linear calibration used 140 training draws. On 172 new draws from 86 disjoint shards, adding separate green scores to pooled support changed green PSNR by −0.015 dB on finite planar strands, −0.004 dB on woven strands and +0.037 dB on photographs. Every interval crossed zero. Both calibrations also lost to the unmodified decoder on these three groups. These results support keeping the existing single-pass inputs while working on the common restoration weights. [Source-paired measurements](../../results/unified-material-partition/green-phase-prediction.json) · [Control and alternative, per acquisition](../../results/unified-material-partition/green-phase-rows.json.gz) · [Reproduction program](../../results/unified-material-partition/green-phase-program.tar.xz)

On photographic backgrounds, 95th-percentile absolute transfer 6–12 pixels past the boundary was 7.60% for the control, 7.69% with separate supervision and 5.67% for Quality. From 12–24 pixels it was 2.10% for both fits and 5.41% for Quality. The short-range improvement on controlled crossings therefore did not carry over to photographic boundaries. On 96 flat-field draws, 95th-percentile green/chroma high-pass RMS measured 11.41/11.75 DN16 for the control, 12.48/12.06 for separate supervision and 11.48/10.94 for Quality. [Photographic boundary observations](../../results/partition-signed-384/photographic-leakage.json) · [Matched control](../../results/partition-control-384/photographic-leakage.json) · [Flat-field observations](../../results/partition-signed-384/flat-nulls.json)

## Three spectral windows on the same RAW exposure

The faint nominal ISO 6400 left diagonal reached 31.8% of the ISO 100 exposure when three Slepian tapers supplied the detection statistic. The original circular-pupil decoder gave 29.0%. All three use the same two green lattices and one neural forward pass. Two alternative tapers constructed by shifting the original Hann transform gave 30.7%. In both variants the original Hann coefficients determine the reconstructed phase and amplitude. Only the decision about which frequencies have support changes. The thresholds were calibrated on independent flat fields and slanted edges. [Definitions of the Slepian windows](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.dpss.html) · [Frozen implementation, sensor trials and native arrays](../../results/unified-multitaper/observations.tar.xz)

| Inference on the circular-pupil checkpoint | Nominal left | Nominal right | Station-fit left | Station-fit right |
| --- | ---: | ---: | ---: | ---: |
| Original Hann detection | 49.6% / 29.0% | 58.8% / 49.8% | 46.7% / 37.5% | 56.4% / 48.9% |
| Hann plus two shifted tapers | 50.3% / 30.7% | 58.5% / 49.8% | 46.2% / 37.9% | 55.9% / 48.7% |
| Three Slepian tapers | 50.3% / 31.8% | 58.4% / 49.8% | 47.0% / 38.2% | 56.0% / 48.7% |

Across 208 independently generated crossings with an eligible weak direction, the original detector identified that direction in 16 cases, shifted tapers in 28, and Slepian tapers in 42. Each detector's threshold was set using separate flat and edge simulations. On 256 fresh flats the three methods registered peaks anywhere in the search band on 2.7%, 5.1% and 3.5% respectively. This test measures detection at matched nominal calibration. An independent 96-pair test measures the final reconstruction at a physical obstruction. [Per-trial measurements and thresholds](../../results/unified-multitaper/summary.json)

On the 96 interrupted crossings, the three Slepian tapers raised average intact transfer from 100.9% to 102.9% of the injected contrast. Average signed transfer 6–12 pixels beyond the occluder rose from 9.17% to 9.65% (paired 95% increase 0.23 to 0.76 percentage points). The 95th percentile of absolute exterior transfer moved from 16.96% to 16.46%, with a paired interval for the change of −2.04 to +1.01 points. Blank-region high-pass noise fell by 0.16 DN16. Among source-weighted ordinary photographs with multiple recurring structures, signed response at the second direction changed by −0.02 percentage points and sensor PSNR by −0.003 dB. [Paired intervals, including both material controls](../../results/unified-multitaper/summary.json)

![Native noisy cab, camera JPEGs, three detection methods and independently demosaiced ISO 100](../../results/unified-multitaper/cab.png)

The right crop retains more crossings than the left. Beneath the left rail the second family remains faint. All 37 fixed cases were rendered and inspected at native scale. The overcast sky and western IFC sky at the three priors had identical display values to the parent. The IFC truss softens as conditioning increases. Dark pits persist in the platform fence, and the camera JPEG shows more relief on the plaque. The tapered plaque differed from the parent by at most one 8-bit display level. [Registered crop coordinates, noise and exposures](../../results/unified-multitaper/fixed-run.json) · [Pixel differences and tower-edge locations](../../results/unified-multitaper/native-change.json) · [Platform and plaque](../../results/unified-multitaper/station-plaque.png) · [Tower edge at all three priors](../../results/unified-multitaper/tower-edge.png) · [Exact bark, fur, rooftop and façade targets](../../results/unified-multitaper/exact.png)

The same checkpoint with three tapers scores 37.26758 dB on the 427 photographs and 54.29409 / 53.89177 dB on known / unseen cameras. Relative to the original detector, the photo change is −0.00039 dB (paired 95% interval −0.00053 to −0.00028). The gain over Quality is +0.02010 dB. The extra tapers improve one photographed diagonal, with slightly greater mean transfer past interrupted strands. The original detector remains the research default. [Full panel and paired source intervals](../../results/unified-multitaper/paired-primary.json) · [A100 evaluator and inference policy](../../results/unified-multitaper/primary-device.json)
