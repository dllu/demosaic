# Experiment status and workflow

Reviewed January 1, 2027. [Choose a model](current-model.md) · [Compare all six checkpoints on the same observations](comparisons/unified-stage2/README.md) · [Research checkout](../research/README.md)

## Active and unresolved work

[Noise28 12k](results/native-nafnet-noise28-012000/report.md) completed training, all three numerical panels and the 37-case visual review. Full-frame timings are in progress. The [recovery queue](results/nafnet-recovery/report.md) is waiting behind refinement. Quality 2 remains the preferred local installation.

| Study | Evidence so far | Pending |
| --- | --- | --- |
| [Quality 2 inference](results/quality2-preview/report.md) | Stage 2 weights with the training-only sensor fit and spatially checked CA. Replayed the 37 registered cases. The model directory controls the local default. | Check general photo and measured-camera PSNR, throughput and the separate Leica, Sony and GFX50R panel before replacing the benchmark reference. |
| [Full-depth FP8](results/nafnet-refinement/report.md#native-fp8-at-full-depth) | Directional 384/32 took 29.43 and 29.35 s on two 102 MP RAWs. All 88 targeted layers used FP8. The 37-case review shows similar mesh and star detail to FP16. | Check broad panels and extreme noise before deployment. The FP32 teacher score does not measure FP8. |
| [Refinement trials](results/nafnet-refinement/report.md) | Anchor28 improves ordinary photo PSNR. Pairs28 loses mesh contrast. Noise28 exceeds the flat residual thresholds. Encoder30 qualified at initialization. | Finish the Noise28 single-pass and local timings. Pairs28 is the last completed 384/32 timing. Profile28, Encoder30 and Flat28 follow. Synthesis depends on their measurements. |
| [Reconstruction and deployment](results/nafnet-recovery/report.md) | Verified nine frozen trainers and CPU preflights. The successor service waits for refinement. | Compare corrected Quality 2 and actual FP16/FP8 engines, then test depth, learning rate, guidance, texture and optical heads. Attention, quantization training and 36k depend on the preceding results. |
| [Sensor architecture trials](nafnet-detail.md#sensor-architecture-trials) | The initial local fit cost 0.0734 dB. Both trunk sizes passed CPU reload and static ONNX checks. | The original seven sensor runs, Profiles and Sustain are deferred. |

## Completed comparisons that guide the next work

| Completed study | Result and limitations |
| --- | --- |
| [Noise28 12k](results/native-nafnet-noise28-012000/report.md) | 37.36348 dB, −0.00130 versus General28. High-noise repeat SNR gains 0.016 dB and still trails Quality by 1.292 dB. Left mesh crossings are incomplete. |
| [Pairs28 12k](results/native-nafnet-pairs28-012000/report.md) | 37.363 dB. Lower distant leakage, weaker contrast in all eight cab measurements. Wider pooling trades right contrast for left. CLI means were 32.43 and 31.16 s. |
| [Anchor28 12k](results/native-nafnet-anchor28-012000/report.md) | Beats General28 12k by 0.0124 dB overall and 0.0095 on ordinary noise. CLI averages were 29.29 and 29.53 s. Repeat SNR still trails Quality by 1.31 dB. |
| [General4 12k](results/native-nafnet-general4-012000/report.md) | 37.044 dB overall. The platform export took 31.35 s and right cab diagonals smear. |
| [General28 and Gentle28 at 6k and 9k](results/nafnet-refinement/report.md#compare-saved-weights) | General28 at 6k gains 0.0115 dB on ordinary noise against 12k. At 9k its left mesh reaches 16.43 / 18.39%, still incomplete. High-noise repeat SNR trails Quality by at least 1.24 dB. |
| [Gentle28 12k](results/native-nafnet-gentle28-012000/report.md) | Gains 0.015 dB on full427 over [General28 12k](results/native-nafnet-general28-012000/report.md). Both CLI exports averaged 29.4 s. The left mesh still breaks up, the calibrated star peak reaches 7.20% and high-noise repeat SNR trails Quality by 1.28 dB. |
| [Generalbase 12k](results/native-nafnet-generalbase-012000/report.md) and [Innovation 12k](results/native-nafnet-innovation-012000/report.md) | [Paired results](results/nafnet-innovation/report.md#completed-pair) show 0.810 and 0.799 DN16 distant leakage with weak left mesh. Generalbase finishes both exports under 30 s. Innovation adds 0.001 dB on full427 and exceeds 30 s on both. |
| [Multiscale 12k](results/native-nafnet-multiscale-012000/report.md) | Full427 gains 0.0076 dB over FiLM. Both measured panels regress. Distant leakage falls 29%, but both left mesh directions weaken. All 37 native cases reviewed. |
| [FiLM optical graph replay](results/nafnet-innovation/report.md#full-frame-timings) | The 102 MP cab repeat and platform averaged 28.77 and 28.81 s, with identical RGB16 files against the same 384/32 engine without replay. Initial cab timings showed substantial load drift. Quality at this layout and speed on new architectures remain open. |
| [Balance 12k](results/native-nafnet-balance-012000/report.md) and [FiLM 12k](results/native-nafnet-film-012000/report.md) | All panels and 37 native cases reviewed per model. FiLM improves seven of eight cab contrasts versus Balance. Both pilots give up 0.13 dB on ordinary photos versus Quality and increase distant response versus Fade. |
| [Fade 12k](results/native-nafnet-fade-012000/report.md) | Full panels and 37 native cases reviewed. Both camera panels improve versus Envelope. Photo PSNR falls 0.0335 dB and worst star overshoot rises to 7.26%. |
| [Envelope 12k](results/native-nafnet-envelope-012000/report.md) | The combined bound cuts center-row star overshoot from 2.61% to 1.76% but raises the five-row maximum from 5.76% to 6.81%. Photo PSNR stays near Locality. The fastest [102 MP means](results/native-nafnet-envelope-012000/report.md#102-mp-export) are 30.29 and 30.34 s. The separate [three-camera gallery](cross-camera-qualitative.md) still ends at Stage 2. |
| [Locality 12k](results/native-nafnet-locality-012000/report.md) | Distant response on wire crossings falls 1.8% versus Bands. Intact signal falls 0.7% and distant boundary response stays flat. Ordinary photos and cab mesh remain close to Bands. |
| [Compact](results/native-nafnet-compact-012000/report.md) and [Bands](results/native-nafnet-bands-012000/report.md), 12k each | Training, three panels and 37-case reviews complete. Better camera scores than Directional and clearer cab mesh than the 18-block student. Both trail Quality on ordinary noise. Fastest 102 MP means of 31.7–32.7 s still need quality evaluation at 32 px overlap. |
| [18-block student, 84k](results/native-nafnet-detail-student-084000/report.md) | Training, three panels and 37-case review complete. The 384 px TensorRT path averaged 29.4 s on each 102 MP scene. The FP32 photo panel trailed Quality by 0.712 dB. Weaker fine mesh than Directional. Full quality checks at the fast export settings remain open. |
| [Directional NAFNet, 24k](results/native-nafnet-directional-024000/report.md) | Training, three panels and native review complete. Same zero-prior scores as Detail. Refined star edges narrow from 2.86 to 2.68 px. Worst bright overshoot remains 5.44%. |
| [Detail NAFNet, 72k](results/native-nafnet-detail-072000/report.md) | Training, three panels and native review complete. Stronger fine mesh and +0.009 dB under ordinary noise versus Stage 2. More distant wire response and −0.192 dB on unseen cameras. |
| [NAFNet Stage 2, 24k](results/native-nafnet-corpus-v2-optics-024000/report.md) | Training, 427 photos, both camera panels and 37-case native review complete. Preserves Stage 1B’s ordinary photo lead. Refined CA sharpens the plaque. Dark points, ringing and lost wires remain. [Six models](comparisons/unified-stage2/README.md) · [Additional photographic tests](comparisons/unified-stage2/README.md#additional-captures) |
| [NAFNet Stage 1B, 240k](results/native-nafnet-warm-corpus-v2-240000/report.md) | Training, three panels and native review complete. Gains 0.079 dB over Quality under ordinary photo noise and 0.295 dB across seven conditions. Shadows, ISO 12800 and both measured camera panels favor Quality. |
| [Warm NAFNet, 80k](results/native-nafnet-warm-080000/report.md) | Training, three panels and native review complete. The 36.744 dB photo result motivated the [corpus-v2 continuation](nafnet-continuation.md). A direct path from extreme sensor values explains the [dark specks](results/nafnet-speck-paths/report.md). |
| [102 MP Stage 2 exports](results/native-nafnet-corpus-v2-optics-024000/report.md#gb10-speed-and-spatial-support) | The local 384 px layout cuts cab export time from about 66 to 38 s. The changed tile geometry still needs broad and native evaluation. |
| [Bundled sensor-frame DRUNet](comparisons/unified-frame/README.md) | Narrow stars and less interference from distant highlights. Lower photo PSNR than Quality and weak left cab mesh. [Camera measurements and detail controls](comparisons/unified-frame/single-decoder-comparison.md) |
| [Spectral CA](comparisons/spectral-ca/README.md) | Strong cab contrast with false continuation at wire ends. [Boundary controls](comparisons/spectral-boundary/README.md) and [single-pass optics](comparisons/ca-optical-inverse/README.md) test that tradeoff. |
| [Fast](native-corpus-budget.md) and [Quality](full-corpus-long100k.md) | Fast remains the throughput choice. Quality supplies the fixed chart reference. [Smooth-sky study](comparisons/smooth-sky/README.md) · [Clipped-light study](comparisons/clipped-lights/README.md) |

[Comparable PSNR history](performance-history.md) · [Native review protocol](fixed-qualitative.md) · [Earlier studies and unresolved questions](history/experiments-through-stage2.md) · [Research rationale](research.md)

## Running an experiment

For the current NAFNet run use the [training schedule and operation notes](nafnet-detail.md#operation). The example below runs a smaller cached-head experiment in a full research checkout. Its recipe binds local inputs, operators and checkpoints by checksum.

```bash
source scripts/env.sh
uv sync --locked --extra dev --extra nonlocal
uv run --no-sync python -m demosaic.experiments.cli prepare configs/experiments/shared-edge.json \
  .cache/experiments/shared-edge
uv run --no-sync python -m demosaic.experiments.cli inspect .cache/experiments/shared-edge
uv run --no-sync python -m demosaic.experiments.cli audit-cache .cache/experiments/shared-edge
uv run --no-sync python -m demosaic.experiments.cli train .cache/experiments/shared-edge --stop-after 8
uv run --no-sync python -m demosaic.experiments.cli train .cache/experiments/shared-edge --resume
```

Use a fresh output directory for a new experiment. Preparation snapshots the
package and binds all inputs. Training uses that snapshot. Each committed row
includes head weights, Adam, EMA, RNG and frozen-state identity. Resumption skips
the completed prefix. `launch` starts a detached worker with the same options.
[Historical experiment interfaces](research-architecture.md).

Reusable recipes include [V200 replay](../configs/experiments/v200-replay.json),
[shared-edge](../configs/experiments/shared-edge.json),
[competing orientations](../configs/experiments/orientation-balanced.json) and
[complementary proposals](../configs/experiments/complementary.json).
Their original completed runs and a fresh invocation of a recipe are separate
experiments. Training starts with the explicit train command.

Quality review needs numerical checks and actual native viewing, including
present/absent detail, quiet/flat controls, natural photos and both GFX families.
A completed numerical producer is not a completed qualitative review.
[Evaluation protocol](evaluation.md).

## Historical experiment catalogue

The [catalogue through Stage 2](history/experiments-through-stage2.md) preserves the detailed entries on architecture, training recipes, weak-wire measurements and completed controls. Older records include the [pre-cleanup index](history/before-2026-11-17-cleanup/experiments.md), [research notes](history/before-2026-11-17-cleanup/research.md), [V200-era index](history/experiments-through-v200.md) and [timestamped diary](../diary/index.md).
