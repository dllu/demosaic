# Sensor architecture experiments

December 29, 2026. **All seven original trials are deferred.** The [earlier frozen-weight study](../nafnet-context/report.md) motivated these changes. Neither public mode changes.

## Comparisons

The [priority supervisor](../../../scripts/run_nafnet_reconstruction.py) retains the frozen recipes and runs [General4 versus Generalbase](../nafnet-depth/report.md#matched-training-trials) in place of Four versus Mosaic. This keeps the broader geometry and restored photo allocation in both models. Attributing gains to individual loss and pooling changes would still require matched controls. [Operations and recovery](../../nafnet-detail.md#operation)

Each [recipe](../../../configs/nafnet-detail.json) independently starts from [Directional 24k](../native-nafnet-directional-024000/report.md) EMA `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364` with the Profiles data schedule, FiLM, optical charts, supervision weights and teacher fade. Each receives 10k updates at 256 px and 2k at 320 px, batch 24 in groups of four. The 117,213-photo release, 277 training-only RAW caches and original measured banks stay local. Protected photographs and siblings stay outside the training sets.

| Run | Compare against | Change under test |
| --- | --- | --- |
| Overlap | Profiles | Use a 96 px neighborhood sampled every 32 sensor pixels at every scale. |
| Mosaic | Overlap | Add clean detector supervision at weight 0.025. |
| Edges | Mosaic | Add the monotone edge candidate. |
| LocalFit | Edges | Fit short periodic detail to nearby sensor readings with a fixed 0.75 gain before the learned mixing strength. |
| Precision | LocalFit | Replace 0.75 with a smooth, bounded spatial gain. |
| Four | Mosaic | Retain the auxiliary loss and replace the deep stages with a 384-channel bottleneck at eighth resolution. |
| Combined | Four and Precision | Use the complete experimental decoder on the four-scale backbone. |

Each comparison uses independently initialized runs with matched training draws. The four-scale models transfer selected channels from the last retained encoder and decoder, including corresponding halves of both multiplicative gates. They distill quarter-resolution encoder and decoder features because the old bottleneck has no counterpart. Four versus Mosaic therefore also tests the changed feature targets. [Trunk construction](../../../src/demosaic/sensor_architecture.py) · [Training](../../../scripts/train_nafnet_detail.py)

## Reconstruction

- **Overlapping averages** use one disjoint mean per 32 px cell and a 3 × 3 mean over cells. The hidden input pads to a multiple of 32. Distillation excludes extra bottom and right padding relative to the teacher. The 352 px export stride advances by exactly 11 cells.
- **[Auxiliary supervision](../../../scripts/sensor_supervision.py)** predicts a correction to the noisy signed GAT reading at each original Bayer position. For simulated lens pairs the target is the integrated, aberrated sensor expectation before adding noise. Both optical targets share that measurement. Clipped sites, measured pairs and PixelShift are excluded. The 65 auxiliary parameters are resumable and omitted from the exported EMA.
- **[Edge profile](../../../src/demosaic/sensor_decoder.py)** estimates a shared transition fraction between local RGB side levels along the stronger axis. A positive exponent sharpens its monotone mapping when blur is supplied. Low contrast, disagreement between channels and direction reversals reduce the mixing weight. Only the candidate is monotone. Changing the mixing weight or the endpoints across a row can still produce overshoot.
- **Local periodic fit** solves a constant plus sine and cosine in a 9 × 9 window for each of four orientations, separately for each color. A 5 × 5 mean estimates local shot variance. Clipped sites are masked. The phase uses the supplied lens displacement with a first-order inverse. A Gaussian attenuation approximates the supplied optical blur on pixel-integrated radiance. Ill-conditioned fits and low evidence give zero weight. Up to two orientations can contribute per color. The mixer subtracts the corresponding local band of the current image to avoid adding it twice.
- **Noise context** maps aggregated per-phase mean, noise and variance statistics to a single interpolated factor in [0.5, 1] shared by all fitted components. Its initial value is 0.75. This branch cannot supply signed texture. The existing RGB base and edge gate still use broader context. A local fit can mistake noise for structure, and it covers only a few pitches. The full model has no hard locality or artifact guarantee.
- **Sensor safeguards** preserve the previous ADC-only output and fully clipped cores. The fitted correction stays within the previous output and the nearby base range. The models retain the original lens estimation, CA correction and both learned optical heads. The experiment tests a new readout on top of those components.

## Execution checks

[CPU reload](reload.jsonl) used the real parent weights and a synthetic paired optical batch with a 48 px edge chart. All seven initializations reproduced their predictions exactly after strict reload, including the 32 versus 16 px padding case. Combined has 10,976,884 inference parameters and Precision has 64,735,988. Static ONNX checking at 384 px passed for the Overlap and Combined trunks with feature and conditioning inputs and 52 and 40 average pools respectively. The decoder runs outside the TensorRT trunk.

[CPU Combined](combined.jsonl) and [CPU Precision](precision.jsonl) passed the synthetic gradient check. The [Colab T4 replay](colab-t4.jsonl) used [these sources](source.json), random model weights, FP32 and activation recomputation. No project photos or trained weights were sent. Timings below are median seconds for a forward and backward pass on four examples after excluding the first of five measurements. Memory is cumulative peak allocated GPU memory per model process.

| Model | Size | Repeat | Fine strands | Optical | Peak GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined | 256 | 1.49 | 1.50 | 1.58 | 2.24 |
| Precision | 256 | 1.73 | 1.75 | 1.81 | 2.52 |
| Combined | 320 | 2.58 | 2.59 | 2.73 | 3.46 |
| Precision | 320 | 2.95 | 3.02 | 3.16 | 3.78 |

The checks exclude dataset I/O, teacher passes, optimizer updates and inference timing. A T4 would spend at least about nine seconds on six 256 px microbatches at the measured rate. Keep the full runs on the GB10 with their original data and BF16 training path. Both T4 sessions terminated.

From the repository root, the following reproduces the CPU checks with the local Directional endpoint.

```bash
source scripts/env.sh
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
.venv/bin/python scripts/check_nafnet_sensor.py
.venv/bin/python scripts/benchmark_nafnet_pilot.py --stage combined --cpu
.venv/bin/python scripts/benchmark_nafnet_pilot.py --stage precision --cpu
.venv/bin/python -m pytest -q tests/test_sensor_architecture.py
```

## Local fit at initialization

A [CPU FP32 probe](initial-fit-source.py.gz) adds the initial edge and local fit modules to [Envelope 12k](../native-nafnet-envelope-012000/report.md) without training. The control shares the edge weights and omits the local fit. The [observations](initial-fit-photo.json) cover 16 development photos at zero lens prior. Averaging each photo over the five ordinary conditions, the added fit lowers sRGB PSNR on all 16. The [mean change](initial-fit-deltas.json) is −0.0734 dB and the median is −0.0361 dB. The mean starts at 37.5536 dB with the edge control and falls to 37.4802 dB. The untouched Envelope mean is 37.5582 dB.

Training the trunk and mixing weights could change the outcome. This initialization result lowers the priority of testing LocalFit, Precision and Combined.

## Pending decisions

The [test suite](../../../tests/test_sensor_architecture.py) checks held-out green phases, shifted color patterns, null support, padding, weight transfer, supervision and handoff. It uses controlled inputs. For every trained endpoint compare the full 427-photo and measured-camera panels, shadows, clipped highlights, flats and interrupted strands. Review the [37 native cases](../../fixed-qualitative.md), both fences and the calibrated plaque across all five rows. Time both cached 102 MP files end to end. In particular, the dense local fits may use much of the time saved by reducing the backbone. Model selection, native inspection and export timing remain separate decisions.
