# Why NAFNet leaves dark specks on the Ochanomizu cab

**A very negative green measurement reaches the output through a direct path. The network learns to undo most of the drop, but leaves enough to turn a shadow pixel black.** At Stage 1B +20k every detected spot on this photograph coincides with an unusually negative green sensor site. An isolated sample on a simulated uniform field produces the same failure. The newer checkpoint partly compensates through the features it computes before its last convolution.

![Single-site green response on a uniform field and crossed feature and output weights on the cab](response.png)

## What happens to one sample

At an observed green site, the [NAFNet wrapper](../../../src/demosaic/unified_backbone.py) starts with the measured green in [signed generalized Anscombe coordinates](../../../src/demosaic/unified_gat.py). It adds a learned correction. The pretrained RGB input is clipped to its working range. The separate measurement input and the direct path still carry the depth of the negative sample. On all selected green sites below, the original measurement already lies below that RGB input range.

For shot coefficient `a` and read variance `b`, the conventional square root reaches zero at `−b/a − 3a/8`. [Quality](../../../src/demosaic/pretrained_rgb.py) [limits the input](../../../src/demosaic/vst.py) there before interpolation in its main branch. Its context preview can still see the original observation. From just below the endpoint to −0.026, the four-background mean for Quality changes by less than 0.06 DN16 under either profile. With context disabled it stays constant.

For an isolated test, hold a noisy RGGB field at a true linear value of 0.008 (524 DN16) and vary just one measured green sample. These are means at that site across four 128 × 128 backgrounds, two per green phase, before clipping or display. All models use the same draws, with no supplied lens offsets.

| RAW input, ISO 6400 | NAFNet 80k | Stage 1B +20k | Quality | Circular-pupil 576 |
| --- | ---: | ---: | ---: | ---: |
| +0.008 | 525 | 522 | 527 | 529 |
| −0.0056, root endpoint | 536 | 539 | 521 | 523 |
| −0.016 | 151 | 191 | 521 | 529 |
| −0.026 | −115 | −68 | 521 | 529 |

Circular-pupil also uses a signed transform. Its [read-noise model](../../../src/demosaic/read_likelihood.py) pulls implausible negatives toward the median of four neighboring samples of the same Bayer phase. At −0.026, disabling that module leaves 503 DN16 at nominal ISO and 507 with the station fit. The remaining network already rejects most of this impulse. Applying the same input treatment to the frozen +20k NAFNet gives 522 and 524 DN16 respectively. [Origin of the calibration](../../comparisons/unified-frame/read-likelihood.md)

## Where the improvement lives in the weights

Select green sites from the RAW alone. Each must be below the root endpoint and more than four modeled standard deviations below its 5 × 5 same-phase median, with the median above the endpoint. This gives 22 sites at nominal ISO and 29 under the station fit. They coincide exactly with 17/17 and 23/23 detected +20k spot centers. At 80k the corresponding overlaps are 18/25 and 25/25. This green-site trace leaves some nominal 80k spots unexplained individually.

In each 224 × 224 patch with the registered lens field, change the selected green sites together from their medians to the endpoint, then to their original values. Capture the 64 features entering the [output convolution](../../../src/demosaic/backbones/native_nafnet.py). Multiply the 3 × 3 neighborhoods by each checkpoint's green filter and add its bias. Both matched reconstructions agree with the model within 0.000002 in transformed units. These local traces use different boundaries from the full-grid count below.

The chart measures the increase in the learned correction divided by the drop on the direct path, summing over sites in transformed coordinates. A value of 100% would cancel the entire drop. For the nominal 80k network, cancellation falls from 89.7% between the median and the endpoint to **63.7%** below the endpoint. At +20k it falls from 94.2% to **75.0%**. The average remaining green drop below the endpoint shrinks from 321 to 255 DN16.

* **Feature extractor.** Keeping the 80k output filter and using +20k features raises nominal cancellation to 79.6%. The station fit gives 74.5%, up from 65.1%.
* **Output filter.** The two 576-coefficient green filters have cosine similarity 0.9934. Their L2 norms are 0.5283 and 0.4708. Pairing the newer filter with the old features reduces cancellation to 60.0% and 61.6%. For both feature sets, the newer filter offsets part of the gain. The mixed models have no independent exposure or quality evaluation.
* **Channels.** At nominal ISO, channels 8, 10, 15 and 58 together supply about 61% of net compensation at 80k and 59% at +20k, summed over the nine filter positions. The center position across all channels supplies 51% and 55%. These are signed contributions to a change in output. They do not identify a single defective weight.

The checkpoint comparison cannot isolate the effect of the synthetic negative tail. Sampling, optimization and other losses changed together in [Stage 1B](../../nafnet-continuation.md).

## Why the input treatment belongs before both paths

The most negative selected site at sensor (886, 6499) reads −0.02626. With nominal conditioning, +20k gives −232 DN16 there. Substituting the local median before inference gives 312. Limiting the input to the square-root endpoint gives 289. **Changing just the direct path would overshoot to 1,976.** That last number uses the inverse transform on the endpoint anchor plus the correction computed for the original RAW. The network was already trying to compensate for the extreme sample.

![Native cab crops at both noise settings with each original, square-root floor and read-noise treatment](cab.png)

These are native 160 × 160 crops from the held-out GFX100S DSCF3842 ISO 6400 RAF, left (806, 6489) and right (1026, 6449), all with the same +4 EV display. The [full-grid replay](cab.json) evaluates only the tiles intersecting the two crops on the original sensor grid, with embedded lens calibration, 512 px tiles, 128 px overlap and CPU FP32. The [detector](../../../scripts/audit_native_cab_specks.py) counts connected regions where displayed green falls more than 35 codes below the local 5 × 5 median. The floor applies to every Bayer phase at −0.005600 nominal and −0.001281 station fit. The likelihood uses the [circular-pupil checkpoint's](../circular-pupil-576/checkpoint.json) fixed parameters before NAFNet, without tuning on this image.

| Conditioning | 80k original | +20k original | Quality | Floor, both checkpoints | Read likelihood, both checkpoints |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal ISO 6400 | 25 | 17 | 0 | 0 | 0 |
| Station fit | 25 | 23 | 0 | 0 | 0 |

Quality counts come from the [previous matched audit](../native-nafnet-warm-corpus-v2-020000/shadow-specks/vs-80k.json). [Noisy input, Quality and earlier median control](../native-nafnet-warm-corpus-v2-020000/shadow-specks/cab-specks.png) · [Camera JPEGs and independent DSCF3835 ISO 100 reference](../native-nafnet-warm-corpus-v2-020000/cab-review/cab.png). The ISO 100 exposure differs in aperture, shutter speed and subject motion. It provides a directional contrast reference, never exact ground truth.

Both treatments remove the purple-black pits. A bright point remains low on the left, and the right lattice still looks mottled with broken crossings. On +20k, the two directions on each side give the following coherent green contrasts as percentages of the independent reference.

| Conditioning | Input | Left | Right |
| --- | --- | ---: | ---: |
| Nominal ISO 6400 | Original | 19.2 / 24.4 | 31.9 / 35.6 |
| | Floor | 18.7 / 23.7 | 30.5 / 38.6 |
| | Read likelihood | 18.1 / 22.5 | 29.3 / 38.6 |
| Station fit | Original | 16.4 / 18.8 | 28.9 / 28.5 |
| | Floor | 18.5 / 20.3 | 29.3 / 30.2 |
| | Read likelihood | 16.4 / 18.2 | 28.3 / 28.7 |

At nominal ISO, the floor and likelihood move 89 and 94 of 51,200 RAW samples by more than one DN16. Under the station fit they move 755 and 267. A wire contrast score can change when an isolated spot disappears. The next discriminating test is a paired set of known dark wires, holes and uniform patches with and without identical injected outliers. Compare false marks, missing holes, crossing shape and leakage past wire ends before choosing an inference change.

On simulated flat fields without injected outliers, the largest change in mean channel bias from +20k was 1.67 DN16 for the floor and 0.05 DN16 for the likelihood. Neither increased RGB RMS error in these eight conditions. These checks use the central 96 × 96 pixels in four noisy 128 × 128 draws per light level (0, 0.001, 0.002 and 0.008) and profile.

## Reproduction

The [weight trace](weights.json) records checkpoint hashes, noise, input values, transformed anchors, output corrections, filter contributions, single-sample sweeps and flat controls. The 80k and +20k models are frozen EMAs at 80k and 100k cumulative updates. Both scripts read the existing local checkpoints and registered cache. Use a new output directory to preserve the receipts.

```bash
source scripts/env.sh
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:scripts OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d .cache/speck-replay.XXXXXXXX)
.venv/bin/python scripts/trace_nafnet_speck_weights.py "$out"
.venv/bin/python scripts/probe_nafnet_specks.py "$out"
```

This mechanism study leaves training, checkpoint weights, inference defaults and [published image-quality scores](../native-nafnet-warm-corpus-v2-020000/review.md) unchanged.
