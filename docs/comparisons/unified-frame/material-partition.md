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
