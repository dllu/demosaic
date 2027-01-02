# Matched trials after General4

January 1, 2027. [Anchor28](../native-nafnet-anchor28-012000/report.md) completed training, evaluation, timing and visual review. [Pairs28](../native-nafnet-pairs28-012000/report.md) also finished. [Noise28](../native-nafnet-noise28-012000/report.md) finished training and review. Export timings are running. Profile28 and Encoder30 are next. See the [photo analysis and follow-up tests](#remaining-reconstruction-gaps). Flat28 qualifies. Synthesis remains conditional. [Expanded queue](expanded-handoff.json) · [Original handoff](handoff.json) · [Operation and restart](../../nafnet-detail.md#operation)

## Anchor28 at 12k

The [paired 427-photo test](anchor28-vs-general28.json) found a gain of 0.0124 dB over General28 12k across seven conditions and 0.0095 dB on the five ordinary conditions. This recovers about 82% of the drop after 6k. Both camera means remain below General28 at 6k. Anchor28 clears the [combination criterion](#conditional-training). Synthesis needs one more qualifying change. The [native review](../native-nafnet-anchor28-012000/report.md#native-comparisons) shows little change in calibrated star width, left mesh gaps and residual grain.

## Pairs28 at 12k

[Pairs28](../native-nafnet-pairs28-012000/report.md) finished at 37.363 dB. The [matched change](pairs28-vs-general28.json) against General28 is −0.0016 dB with a paired 95% interval of [−0.0074, +0.0025]. Distant response to a changed strand fell 12.3%, but [all eight mesh readings weakened](../native-nafnet-pairs28-012000/report.md#ochanomizu-fences). The 128/32 pooling replay strengthens the left and weakens the right. Keep the training change out of Synthesis. [Cab crops](../native-nafnet-pairs28-012000/cab-comparison.png) · [Platform crops](../native-nafnet-pairs28-012000/platform-comparison.png)

## Noise28 at 12k

The [matched panels](noise28-vs-general28.json) put Noise28 at 37.36348 dB. Full427 changes by −0.00130 dB versus General28 and ordinary PSNR by +0.00062 dB. Both intervals include zero. [High-noise repeat SNR](../native-nafnet-noise28-012000/confirm-snr.json) gains 0.016 dB, leaving a 1.29 dB deficit to Quality. [Flat high-pass RMS](../native-nafnet-noise28-012000/flat-nulls.json) remains 10.35 and 10.67 DN16, so Flat28 meets its trigger. [Native review](../native-nafnet-noise28-012000/report.md#native-comparisons) · [Next experiments](../nafnet-recovery/report.md)

## Remaining reconstruction gaps

I matched all 11,956 photo observations per model to Quality using the 427 source IDs, condition, Bayer pattern and input hashes. The [CPU analysis](photo-gaps.py) verifies the archived [Quality](../full-corpus-long100k-primary-v1/primary.json) records and each EMA’s scored rows. Four Bayer phases count as one source. For each condition, I sorted sources by the mean absolute adjacent difference in square-root clean green, averaged over horizontal and vertical directions and phases. This measures structure over a crop. It can vary with brightness and subject matter. It is only available for analysis. [Results and source hashes](photo-gaps.json)

The next table shows sRGB PSNR changes against Quality in dB. Low and high are the least and most structured quarters, 107 and 106 photos. The last column is an arithmetic scenario in which only the ISO 12800 and shadow means equal Quality, while the five other conditions remain unchanged. No such model was evaluated.

| EMA | ISO 12800 low / high | Shadows low / high | Actual full427 | Scenario |
| --- | ---: | ---: | ---: | ---: |
| Stage 2 | −0.129 / −0.051 | −0.148 / −0.110 | 37.542 | 37.576 |
| Directional | −0.105 / −0.036 | −0.119 / −0.090 | 37.545 | 37.573 |
| General28 12k | −0.265 / −0.132 | −0.247 / −0.176 | 37.365 | 37.424 |
| Gentle28 12k | −0.262 / −0.132 | −0.248 / −0.177 | 37.379 | 37.439 |
| Anchor28 12k | −0.259 / −0.126 | −0.242 / −0.171 | 37.377 | 37.435 |
| Pairs28 12k | −0.266 / −0.129 | −0.244 / −0.174 | 37.363 | 37.422 |

Anchor28 beats Quality on two of the 107 least structured ISO 12800 photos and 27 of the most structured 106. Directional wins 18 and 44 respectively. The gap extends beyond smooth regions. About 82% of the 0.168 dB difference between Directional and Anchor28 comes from the **other five** conditions. Matching Quality in the two hardest noise conditions alone would add 0.028 dB to Directional. The [Directional camera scores](../native-nafnet-directional-024000/paired-primary.json) trail Quality by 0.612 and 0.339 dB, with large losses on 7D-1 and the bedroom tapestry. All photo scores use the original zero-prior policy. The [fitted Quality 2 mode](../quality2-preview/report.md) needs a separate comparison.

At 3k the [Noise28 preview](nafnet-noise28-003000.json.gz) gains 0.00345 dB on 80 ordinary observations versus [General28](../nafnet-depth/nafnet-general28-003000.json.gz). ISO 12800 gains 0.00093 dB (11/16 wins), shadows 0.00045 dB (8/16). These 16 development sources are separate from full427. The [12k results](#noise28-at-12k) now cover both repeat and flat panels.

### Follow-up tests

The [recovery service](../nafnet-recovery/report.md) now schedules these follow-ups separately. The existing refinement queue and its selection policy are unchanged.

1. Compare the trained 30-block engine and full-depth Directional FP8 with matched FP16 controls. Separate changes from precision, tile layout and lens policy. On the cropped panels compare the common sensor correction and zero lens field, keeping full-frame lens validation separate wherever the necessary context is absent. Compare the actual public modes on both RAWs. Repeat the CLI measurements with interleaved controls, including startup, lens estimation and TIFF output. Target headroom below 30 s on each scene. Use the [384/32 replay](#native-fp8-at-full-depth) path at the selected 448/32 layout too. Shift the grid across sky, tower lights and wires. Retain the normal precision checks.
2. Compare the strongest backbone with and without training-only guidance from Quality on high-noise, low-structure areas. On paired clean training images, use the error across independent reads to decide which teacher is more accurate locally in each frequency band. Keep the clean target primary. Penalize excess low-frequency color variation on weak-signal areas and retain Directional guidance on fine structure only where it helps. Compare with identical sampling and clean-target training alone. No second network is needed at export.
3. Test intact, interrupted and absent strands against identical backgrounds. On repeated draws, penalize error in the **mean signed response** at the true orientation and phase. Penalize random variation separately in blanks and gaps. Keep independent training backgrounds and vary contrast, pitch, defocus and CFA phase. Require both stronger intact transfer and low false continuation. Verify on held-out natural textures and both cab profiles. Keep the registered scenes out of training.
4. Check star alignment, width and all five rows before including Profile28. Try a short optical-head-only pass with the trunk frozen if a joint update harms ordinary PSNR. Compare peak rates of 0.00003 and 0.00006 with the same anchoring before extending training. Check the 6k, 9k and 12k EMAs. Lengthen only if the trend supports it.

The existing selector excludes Gentle28 because of −0.00085 dB in shadows. The paired 95% source interval is [−0.00205, +0.00037] dB. This leaves the sign uncertain. Its higher worst star overshoot and weaker nominal left contrast also warrant review. Use a matched follow-up for close calls, with practical tolerances chosen from repeated measurements before the next comparison. The current automatic Synthesis remains an exploratory control.

## Pairs28 at 9k

These previews use 80 ordinary observations on 16 development photos. The inputs match by hash. All previews through 6k used CUDA IEEE FP32. At 9k General28 used CPU IEEE FP32, while Pairs28 and Anchor28 used CUDA IEEE FP32. The 12k column uses those same observations from the larger panels.

| Model | 3k | 6k | 9k | 12k |
| --- | ---: | ---: | ---: | ---: |
| [General28](../nafnet-depth/report.md#development-previews) | 37.550 | 37.559 | [37.544](general28-009000.json.gz) | 37.539 |
| Anchor28 | [37.551](nafnet-anchor28-003000.json.gz) | [37.559](nafnet-anchor28-006000.json.gz) | [37.552](nafnet-anchor28-009000.json.gz) | [37.547](../native-nafnet-anchor28-012000/primary-rows.jsonl.gz) |
| Pairs28 | [37.552](nafnet-pairs28-003000.json.gz) | [37.553](nafnet-pairs28-006000.json.gz) | [37.546](nafnet-pairs28-009000.json.gz) | [37.547](../native-nafnet-pairs28-012000/primary-rows.jsonl.gz) |

[Nominal mesh comparison](pairs28-cab-9k.png) · [CPU measurements, checkpoint hashes and profiles](pairs28-cab-9k.json). The CPU FP32 check uses the original 512/128 sensor grid, embedded lens correction and registered 160 px ROIs on DSCF3842 at +4 EV with nominal ISO 6400. Values give coherent contrast in two wire directions as percentages of the independent DSCF3835 ISO 100 reference. Aperture, exposure time and moving subjects differ. Neither that photo nor the JPEGs provide exact GT.

| Checkpoint and channel pooling | Left | Right |
| --- | ---: | ---: |
| General28 9k, 96/32 | 16.42 / 18.42 | 36.54 / 35.95 |
| Pairs28 9k, 96/32 | 16.11 / 18.12 | 35.51 / 35.01 |
| Pairs28 9k, 128/32 | 16.90 / 19.20 | 35.01 / 33.92 |

Wider pooling helps both nominal left directions and weakens both on the right. The upper left still has missing intersections, patches of color and a blue point. These are interim diagnostics. The [12k evaluation](#pairs28-at-12k) covers both profiles, leakage, broad panels and both fixed replays.

## Deployment tests first

**Full-depth Directional reached the time target with native FP8 at 384/32.** All times are mean CLI seconds over two optical CUDA Graph exports of each cached 102 MP RAW on GB10. Tile size and overlap are in sensor pixels. Each model and layout produced byte-identical RGB16 TIFFs across eager and graph replays for each scene. The table links the engines and export receipts.

| Model | Tile / overlap | Cab | Platform | Quality control, cab / platform |
| --- | ---: | ---: | ---: | ---: |
| [General28 FP16](nafnet-general28-012000/tile-384/engine.json) | 384/32 | [32.92](nafnet-general28-012000/tile-384/cab-graph.json) | [32.86](nafnet-general28-012000/tile-384/platform-graph.json) | 37.80 / 34.58 |
| [General28 FP16](nafnet-general28-012000/tile-448/engine.json) | 448/32 | [41.94](nafnet-general28-012000/tile-448/cab-graph.json) | [48.60](nafnet-general28-012000/tile-448/platform-graph.json) | 40.13 / 45.26 |
| [Directional FP16](nafnet-directional-024000/tile-384/engine.json) | 384/32 | [32.55](nafnet-directional-024000/tile-384/cab-graph.json) | [31.27](nafnet-directional-024000/tile-384/platform-graph.json) | 34.40 / 33.19 |
| [Directional deep FP8](nafnet-directional-024000/tile-384-e4m3/engine.json) | 384/32 | [29.43](nafnet-directional-024000/tile-384-e4m3/cab-graph.json) | [29.35](nafnet-directional-024000/tile-384-e4m3/platform-graph.json) | 31.13 / 31.08 |
| [Directional FP16](nafnet-directional-024000/tile-416/engine.json) | 416/32 | [46.73](nafnet-directional-024000/tile-416/cab-graph.json) | [44.48](nafnet-directional-024000/tile-416/platform-graph.json) | 32.20 / 31.62 |
| [Directional deep FP8](nafnet-directional-024000/tile-416-e4m3/engine.json) | 416/32 | [30.70](nafnet-directional-024000/tile-416-e4m3/cab-graph.json) | [30.45](nafnet-directional-024000/tile-416-e4m3/platform-graph.json) | 31.63 / 30.90 |
| [Encoder30 init FP16](encoder30-init/tile-384/engine.json) | 384/32 | [29.70](encoder30-init/tile-384/cab-graph.json) | [29.33](encoder30-init/tile-384/platform-graph.json) | 31.07 / 31.25 |
| [Encoder30 init FP16](encoder30-init/tile-416/engine.json) | 416/32 | [29.57](encoder30-init/tile-416/cab-graph.json) | [29.85](encoder30-init/tile-416/platform-graph.json) | 30.95 / 31.02 |
| [Encoder30 init FP16](encoder30-init/tile-448/engine.json) | 448/32 | [27.74](encoder30-init/tile-448/cab-graph.json) | [27.87](encoder30-init/tile-448/platform-graph.json) | 30.85 / 31.08 |

Control times varied substantially, especially during General28. These timings establish which configurations met the budget during this session. They do not isolate a causal speedup. All three [Encoder30 layouts passed](encoder30-decision.json). These are initialization weights only. Retest the trained checkpoint.

### Native FP8 at full depth

The [384](nafnet-directional-024000/tile-384-e4m3/engine.json) and [416](nafnet-directional-024000/tile-416-e4m3/engine.json) TensorRT inspectors each identify 88 actual E4M3 compute layers. The other hidden layers use FP16 and the sensor and RGB path uses FP32. With synthetic input deviations 0.01, 0.25 and 0.6, RMS error measured 0.000112, 0.001525 and 0.004368 at 384, and 0.000154, 0.001962 and 0.005498 at 416. All four individual 384/32 FP8 CLI runs were below 30 s, from 29.28 to 29.53 s.

Across [37 matched 384/32 crops](nafnet-directional-024000/tile-384-e4m3/vs-fp16.json), median change against FP16 was 2.26 DN16 RMS in linear space and 0.25 display codes RMS. The largest crop RMS was 27.12 DN16 at the ISO 2500 helipad. Individual pixels differed by up to 1,223 DN16 near tower lights. The [416 comparison](nafnet-directional-024000/tile-416-e4m3/vs-fp16.json) peaked at 30.61 DN16 RMS. The FP8 engine has no measured 427-photo or camera score. The 37.545 dB teacher score uses FP32. Keep FP8 experimental.

![Native noisy, Directional FP16, Directional deep FP8 and reference](directional-384-comparison.png)

Both [FP16](nafnet-directional-024000/tile-384/fixed-run.json) and [FP8](nafnet-directional-024000/tile-384-e4m3/fixed-run.json) use Directional 24k EMA `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`. The [registry](../../../configs/fixed-qualitative.json) specifies all sources and ROIs. Bark and fur use ISO 12800, shot 0.00256, read variance 0.0000262144, ROI (48, 48, 160, 160) and +0 EV. Almaty and Handorf use ISO 6400. All four have exact targets. The cab uses DSCF3842 at nominal ISO 6400 and +4 EV with independent DSCF3835 as a qualitative reference.

I inspected both [384/32 replays](dec31-review.json) across the fixed cases. The upper left mesh remains broken. [Left contrast](nafnet-directional-024000/tile-384-e4m3/cab-contrast.json) moved from 16.86 / 22.23% to 16.98 / 22.35%. [Embedded star width](nafnet-directional-024000/tile-384-e4m3/plaque-profiles.json) changed from 2.697 to 2.706 px and the worst bright excursion from 4.43% to 4.58%. The blue tower lights, faint helipad arcs and fine sky texture at ISO 700 look similar. I saw no new conspicuous bands or grid seams. Other timed layouts have numerical receipts only in this review.

### Test setup

1. Time General28 at 384/32 and 448/32, then Directional at 384/32 and 416/32. Each number pair specifies tile size and overlap in sensor pixels.
2. Repeat both Directional layouts with [explicit E4M3FN quantization](../../../scripts/native_fp8.py). Compare each against FP16 on the same grid. The [384](fp8-384-scales.json) and [416](fp8-416-scales.json) exports use the same synthetic calibration. They quantize inputs and weights of 88 deep pointwise convolutions, leaving other layers unchanged. The [TensorRT experiment](../../../scripts/benchmark_native_engine.py) records the inspector output, requires evidence of FP8 compute and reports the selected tactics. Count actual compute layers separately from conversions.
3. Test [Encoder30 at initialization](../../../scripts/prepare_encoder30.py) at 384/32, 416/32 and 448/32. Keep all eight final encoder blocks and bottleneck indices 0, 1, 2, 9, 10 and 11. Include 96/32 overlapping channel means, zero-initialized stage modulation and the bounded optical head. Its timing checkpoint is separate from the training directory.

The [CPU preflight](preflight.json) checked all five new graphs. The [FP8 simulation](fp8-cpu.jsonl.gz) used the exported scales with FP32 accumulation. The 16-photo ordinary mean fell 0.00583 dB against the [intact teacher](../nafnet-depth/probe.jsonl.gz). On clipped synthetic noise, adding independent stress draws to calibration reduced the worst observed RMS from 0.0127 to 0.00442. This still exceeds the FP16 limit of 0.001. The research-only CLI option `--benchmark-deep-fp8` permits timing at respective RMS limits 0.001, 0.003 and 0.006 for synthetic input deviations 0.01, 0.25 and 0.6. The normal path rejects these experimental engines. Both GPU engines passed the research limits. The normal FP16 threshold is still exceeded.

The [frozen 30-block bypass](encoder30-bypass.jsonl.gz) scored 37.564 dB on those 16 photos, 0.047 above the older split-depth variant and 0.123 below Directional. It gained 0.521 dB on 7D-1 and 0.346 on the bedroom tapestry across [both acquisitions](encoder30-camera.jsonl.gz) compared with [Directional](../native-nafnet-directional-024000/primary-rows.jsonl.gz). That bypass kept the original teacher pooling. The timing probe uses the planned student pooling. Neither is a trained endpoint or a full427 result.

## Compare saved weights

The [General28](general28-curve.json) and [Gentle28](gentle28-curve.json) comparisons cover identical Bayer inputs at 6k, 9k and 12k. The first two are intermediate EMAs. [General4](../native-nafnet-general4-012000/report.md) is the completed four-scale experiment. All scores use CUDA IEEE FP32 with zero lens prior.

| Checkpoint | All seven | Ordinary | Known | Unseen | Shadows | ISO 12800 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [General28 6k](../native-nafnet-general28-006000/report.md) | 37.3799 | 37.3992 | 54.1797 | 53.9017 | 40.0023 | 33.7362 |
| [General28 9k](../native-nafnet-general28-009000/report.md) | 37.3686 | 37.3935 | 54.1053 | 53.8162 | 39.9994 | 33.7320 |
| [General28 12k](../native-nafnet-general28-012000/report.md) | 37.3648 | 37.3877 | 54.0039 | 53.7506 | 39.9959 | 33.7301 |
| [Gentle28 6k](../native-nafnet-gentle28-006000/report.md) | 37.3861 | 37.3961 | 54.1651 | 53.9340 | 39.9980 | 33.7310 |
| [Gentle28 9k](../native-nafnet-gentle28-009000/report.md) | 37.3812 | 37.3973 | 54.0864 | 53.8634 | 39.9985 | 33.7310 |
| [Gentle28 12k](../native-nafnet-gentle28-012000/report.md) | 37.3793 | 37.3945 | 54.0453 | 53.8260 | 39.9950 | 33.7304 |
| [General4 12k](../native-nafnet-general4-012000/report.md) | 37.0439 | 37.1136 | 54.0338 | 53.7123 | 39.7488 | 33.4920 |

General28 at 6k beats its final weights by 0.0152 dB on the full photo panel, 0.0115 on ordinary noise and 0.176 / 0.151 on known / unseen cameras. All nine camera scenes improved. Gentle28 at 6k has the highest seven-condition score among the six snapshots, though its paired interval against its final score includes zero. Its ordinary mean peaks at 9k. These results support testing the teacher fade after 6k. They cannot isolate its effect from the other schedule changes.

### Native comparisons

All five newly evaluated EMAs have [37-case reviews](dec31-review.json). [Platform](platform-comparison.png) · [Fine cab mesh](cab-comparison.png) · [Bark, fur, rooftop and façade](exact-comparison.png). The boards retain original pixel coordinates and transforms. The platform uses +2 EV. The cab uses +4 EV under both profiles. The independent ISO 100 photographs and camera JPEGs are qualitative references. Each linked report includes both JPEGs, the calibrated plaque and two exact-target triplets.

| EMA | Nominal left mesh, % | Nominal right mesh, % | Distant leakage, DN16 RMS | Calibrated width, px | Worst peak | High-noise repeat SNR vs Quality, dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [General28 6k](../native-nafnet-general28-006000/report.md#ochanomizu-fences) | 14.15 / 15.88 | 34.71 / 34.56 | 0.816 | 2.433 | 6.82% | -1.272 |
| [General28 9k](../native-nafnet-general28-009000/report.md#ochanomizu-fences) | 16.43 / 18.39 | 36.53 / 35.91 | 0.909 | 2.463 | 6.72% | -1.275 |
| [General28 12k](../native-nafnet-general28-012000/report.md#ochanomizu-fences) | 14.68 / 16.15 | 33.70 / 31.59 | 1.022 | 2.436 | 6.86% | -1.309 |
| [Gentle28 6k](../native-nafnet-gentle28-006000/report.md#ochanomizu-fences) | 14.04 / 16.21 | 34.49 / 35.54 | 0.785 | 2.513 | 6.68% | -1.241 |
| [Gentle28 9k](../native-nafnet-gentle28-009000/report.md#ochanomizu-fences) | 15.29 / 17.32 | 35.66 / 36.48 | 0.905 | 2.506 | 6.74% | -1.281 |
| [Gentle28 12k](../native-nafnet-gentle28-012000/report.md#ochanomizu-fences) | 14.38 / 15.64 | 34.87 / 33.85 | 0.961 | 2.470 | 7.20% | -1.279 |
| [General4 12k](../native-nafnet-general4-012000/report.md#ochanomizu-fences) | 12.09 / 13.37 | 26.33 / 28.26 | 0.526 | 2.612 | 7.26% | -1.700 |

General28 at 9k has the strongest nominal left mesh and both 9k EMAs recover more right lattice than at 12k. Gaps remain near the post. General4 leaves smeared diagonals where the other students resolve individual crossings. It also shows more mottling around the dim helipad. Its small distant response comes with weak detail. None closes the high-noise gap. The 28-block students still leave around 10–11 DN16 of green and chroma RMS on flat targets versus Quality’s 3.91 and 3.75.

On the grouped high-noise test, [General28](nafnet-general28-012000/repeat-bins.json) and [Gentle28](nafnet-gentle28-012000/repeat-bins.json) at 12k show 18% and 16% more random variance than Quality on dark flat pixels. On dim flat pixels the excess is 30% and 29%. Total MSE rises about 4% and 5% in those respective groups because bias partly offsets the extra variance. These are pooled per-pixel ratios, separate from the mean per-source SNR.

### Development previews

[General28 at 12k](../native-nafnet-general28-012000/report.md) beat Generalbase on 415 of 427 ordinary photo means. Yet on the same 80 development observations, its mean fell from [37.55867 dB at 6k](../nafnet-depth/nafnet-general28-006000.json.gz) to [37.54408 at 9k](general28-009000.json.gz) and [37.53884 at 12k](../native-nafnet-general28-012000/primary-rows.jsonl.gz). Only three of 16 source means improved from 6k to 9k and none from 6k to 12k. The 9k check used CPU IEEE FP32, the others CUDA IEEE FP32. Inputs matched by photograph, noise condition and Bayer tensor digest. The subset helped select the experiments.

At [9k](gentle28-009000.json.gz), Gentle28 reached 37.55165 dB on the same inputs, 0.00758 above General28. At [12k](../native-nafnet-gentle28-012000/primary-rows.jsonl.gz) it reached 37.54764 dB on the same 80 observations with CUDA IEEE FP32. Both schedules had their best preview means at 6k.

On the [matched 12k panels](../native-nafnet-gentle28-012000/paired-general28.json), the lower peak rate improved both photo means, both camera means and ISO 12800. Shadows fell by 0.00085 dB. That change is very small, but it excludes the lower rate under the [existing selection rule](#conditional-training). The four matched trials retain the original peak rate of 0.00006.

The [diagnostics](../../../scripts/run_nafnet_refinement.py) compare the saved General28 and Gentle28 6k and 9k EMAs with their own 12k controls. They use the full 427 photographs, measured camera panels and the same optical, repeat, PixelShift, wire, sky, flat and native evaluations as the control. They record paired differences by source and scene, separating ordinary noise from the full seven conditions. These are intermediate checkpoints. Choosing a checkpoint on these results makes the comparison exploratory.

The [six-read evaluation](../../../scripts/confirm_spectral_snr.py) also records sums in six brightness and texture groups at each noise level on the frozen 512 sources. Divide each error sum by that group’s pixel count. Variance uses the sample correction. The squared bias estimate subtracts variance divided by six from squared mean error and can be negative. The sum of those two components equals mean squared error. The previous 12k panels stay intact, with separate replays bound to the earlier observation hashes.

## Inference diagnostics

The [General28](nafnet-general28-012000/gain/summary.json) and [Directional](nafnet-directional-024000/gain/summary.json) unity replays matched their original calibrated linear outputs. Cutting gain from 1 to 0 reduced worst overshoot only from 6.86% to 6.44% and 5.44% to 5.31%, respectively. Width grew from 2.436 to 2.614 px and 2.680 to 2.934 px. Reducing gain alone leaves most ringing intact. Keep gain 1 and test Profile28.

- **Stars.** On General28 and Directional, test gains 1, 0.75, 0.5 and 0 on the learned directional second differences. Keep Bayer guidance, bounds, calibrated lens offsets, blur, detector thresholds and 512/128 layout fixed. Compare width, RGB midpoint spread and the largest bright excursion across five registered DSCF3689 rows. Check the unity replay against the original linear output. The default remains 1.
- **Throughput.** Compare 448/32 for General28 and 416/32 for Directional with matched 384/32 controls. These use 588, 713 and 850 tiles respectively on the padded 11,680 × 8,768 frame. Directional’s 384 px stride preserves 128 px pool alignment away from the final boundary. The static export accounts for partial trailing windows. The GPU trial compares FP16 TensorRT against FP32, times graph replay on and off twice per scene, and checks identical RGB16 hashes within each layout. It also captures lamp transfer, origin shifts and fixed native outputs against 384/32. Different layouts can change pixels.
- **Interpretation.** The 30 s target includes CLI startup, RAW decoding and TIFF writing on both cached 102 MP inputs. A faster tile layout still needs visual inspection. Optional inference failures are logged independently so training can continue.

## Training order

Each [recipe](../../../configs/nafnet-detail.json) starts from the Directional 24k EMA with SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`. The first four inherit General28’s retained blocks, seed, 3,944 ordinary photo updates, peak rate 0.00006, 12,000 updates and batch of 24. Only Pairs28 changes the independent background count on strand batches. The [losses](../../../scripts/nafnet_refinement.py) add no inference layers.

| Trial and CPU check | Change from General28 | Main measurements |
| --- | --- | --- |
| [Anchor28](anchor28-cpu.jsonl) | Keep half the original teacher output and feature weights after step 6,000 only on photo batches. Other non-optical batches finish fading by 8k. Optical batches receive no teacher loss. | Late ordinary PSNR, camera scores and high ISO |
| [Pairs28](pairs28-cpu.jsonl) | Use two states of one background with two independent reads each. Couple shot, read and tail draws between matching states. Keep the signed change and leakage losses. Add within-state repeat risk with coefficient 0.12. Vary pitch, blur, curvature, isolated strands, gaps and local photographic texture. | Both wire directions under both profiles, intact and missing segments, distant leakage, fur and rooftop spokes |
| [Noise28](noise28-cpu.jsonl) | Mix the existing four-read loss equally with risk grouped by clean local brightness and texture. Normalize by shot plus read variance with a small floor. Keep mean error, random variation and coarse fluctuations separate in the loss. Limit relative weights to 0.5–2 before support weighting. | High ISO and shadow PSNR, six-read bias and variance, flat color noise, IFC sky and true texture |
| [Profile28](profile28-cpu.jsonl) | Add 0.025 times the worst 5% of nine-sample RGB profiles along target edge normals. Use slope centroid and spread, direct shape and out-of-range excursions. Apply 75% to the final optical result and 25% to the proposal before bounds. | All five plaque rows, alignment, small lettering, slants, tapered tips, highlights and halos |

Brightness breaks are 0.005 and 0.04 in linear camera RGB. A local high-pass energy above 0.04 in units of sensor variance defines texture. The groups use clean targets. The new controls are hypotheses. A real-camera noise fit or a longer combined run would need further evidence.

The [Pairs28 replay](nafnet-pairs28-012000/pool128/vs-96.json) compared 128/32 and 96/32 channel pooling across all fixed cases at the original 512/128 tile layout. In the [General28 CPU diagnostic](pooling-cpu.jsonl.gz), wider pooling raised nominal left mesh contrast from 14.64/16.12% to 15.60/17.17% and reduced right contrast from 33.66/31.57% to 32.87/30.48%. The missing left crossings and bright point persisted. Both noise profiles use DSCF3842 at +4 EV. The independent ISO 100 exposure supplies a qualitative reference only.

## Conditional training

Each trial starts independently from Directional and runs 12k updates if selected. Decisions are recorded alongside the experiment.

| Trial and CPU check | When it runs | What changes |
| --- | --- | --- |
| [Encoder30](encoder30-cpu.jsonl) | [Qualified at all three layouts](encoder30-decision.json). One tested layout must average at most 30 seconds of CLI wall time on each of the two 102 MP files, two graph exports apiece | Restore both remaining encoder blocks in General28. Retest the trained weights at 384 and all qualifying layouts. |
| [Flat28](flat28-cpu.jsonl) | Noise28 exceeds Quality on mean high-pass green or opponent chroma RMS over 96 paired surfaces | Add 0.03 times a robust log-power cost to Noise28. Subtract the clean constant or slope in linear RGB, then a Gaussian of sigma 4 px. Give equal weight to green and the R−G/B−G pair with a 4 DN16 scale. Retain all 240 exact-flat updates and all photo slots. |
| [Synthesis](synthesis-all-cpu.jsonl) | At least two distinct changes qualify | Combine selected changes and test their interaction. The linked synthetic check exercises every option together. The final choice remains open. |

The [selection code](../../../scripts/nafnet_selection.py) compares completed 12k student evaluations with General28. Depth and teacher anchoring each require gains on ordinary and seven-condition PSNR. The 0.00003 peak also requires no regression on either camera mean, shadows or ISO 12800. The untrained 36-block FP8 experiment stays separate from this student comparison.

Pairs28 needs better contrast on the weaker nominal left direction and across the eight mesh values, without increased distant leakage. Profile28 needs a lower worst star peak, width at most 3 px and no increase in RGB midpoint spread. Noise28 or Flat28 needs better shadow and ISO 12800 PSNR and high-noise repeat SNR without increasing combined green and chroma error. Prefer Flat28 if it improves both flat metrics over Noise28 and passes those checks. The selection receipt binds the input panels and recipe on resume. This is exploratory selection. Inspect native photographs and independent references before drawing a deployment conclusion.

## Verification and review

The four original trainers use revision `6e7ebafd`, the three conditional trainers use `5dbfe271`. CPU synthetic checks used 48 px patches, finite losses and gradients for repeat, fine detail and optics. The 416 and 448 px CPU optical forwards and static ONNX checks used the real EMA weights. GPU gradient checks at 256 and 320 px precede each new run. Previews are scheduled at 100, 3k, 6k and 9k. The optimizer saves every 500 steps.

At 12k the queue runs the normal numerical and native suite, pairs the scores with General28 and times the standard export paths. Training completion, numerical evaluation and actual visual inspection have separate records. The registered captures and siblings remain outside training. No public inference setting changed.
