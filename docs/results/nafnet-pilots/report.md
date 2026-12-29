# Post-Envelope experiments

December 28, 2026. [Envelope 12k](../native-nafnet-envelope-012000/report.md) completed training and evaluation. [Fade 12k](../native-nafnet-fade-012000/report.md) has completed all panels and native review. [Balance 12k](../native-nafnet-balance-012000/report.md) and [FiLM 12k](../native-nafnet-film-012000/report.md) completed training, all three panels and native review. Both lose 0.13 dB against Quality under ordinary noise. [Quality 2](../quality2-preview/report.md) remains the recommendation.

## Development checks

On the same 16 development photos, the [Fade 9k EMA](fade-009000.json) scores 37.530 dB on ordinary noise versus 37.552 for [Envelope 9k](envelope-009000.json) in CPU FP32. Separately, halving the pooling window on Envelope 12k reduced distant response in all 96 synthetic wire pairs, with a small cost in shadows. [Paired measurements](pooling-probe.json) · [Method and limitations](../../../diary/2026-12-27-11-04-23-nafnet-pooling-probe.md)

## Completed controls

The [read-correction replay](read-panels.json) and [full diagnostics](diagnostics.json) use the same frozen observations for all three models. For Envelope, disabling correction gave 26 dark-component detections summed over the four cab cases, which include two noise profiles of the same crops. Both the current correction and the −3.5σ gate gave zero. On 7D-1 disabling correction cost 0.036 dB. The gate gained 0.0019 dB there and 0.0010 on the bedroom tapestry versus the current correction. The two measured scenes give little reason to switch. The IFC flags cluster on the tower and helipad across correction settings. None appeared on open sky or platform.

The [calibrated star replay](../native-nafnet-envelope-012000/report.md#union-pacific-plaque) found a 2.84% peak before optical correction on the worst edge, 5.49% after the first head, then 6.81% before and after the joint bound. Balance tests losses on the unclipped proposals. It changes other training settings too.

The [Envelope screen](speed/screen.json) tested nine configurations. [Directional](speed-directional/screen.json) repeated the selected batch-four policy. Each time below averages two complete 102 MP RGB16 exports in seconds. The 512 / 64 batch-four and batch-one policies also use different TensorRT builder levels.

| Model, batch and builder level | Cab | Platform |
| --- | ---: | ---: |
| Envelope 1, level 2 | [34.45](speed/trial-512-b1-l2-cab.json) | [34.37](speed/trial-512-b1-l2-platform.json) |
| Envelope 4, level 4 | [37.50](speed/trial-512-b4-l4-cab.json) | [37.61](speed/trial-512-b4-l4-platform.json) |
| Directional 4, level 4 | [39.88](speed-directional/trial-512-b4-l4-cab.json) | [39.98](speed-directional/trial-512-b4-l4-platform.json) |

[Envelope at 384 / 32](../native-nafnet-envelope-012000/report.md#102-mp-export) remained faster. Batch eight and CUDA Graph results are screening estimates only.

## What the existing data support

- Compact, Bands, Locality and Envelope score within 0.002 dB on the [427-photo panel](../../performance-history.md). They share architecture, initialization, distillation and most training examples. That comparison alone cannot identify which factor limits PSNR. The published 37.543 dB figure describes [Stage 2](../native-nafnet-corpus-v2-optics-024000/report.md). Quality 2 adds read correction and lens selection. Its full policy still needs a comparable evaluation.
- The [Locality update log](../native-nafnet-locality-012000/updates.jsonl.gz) has 1,414 repeat and 1,242 strand updates in 12,000. The optical override takes every fourth step. Only 55% of all steps can become photo, repeat or strand batches. Expanding these two tasks costs ordinary photo draws. Check ordinary noise, ADC-only and highlights separately.
- The older native bank supplies linear targets for synthetic reacquisition. Adding it would not directly supply measured high-ISO noise. Keep the verified 277-source camera release, 117,213-photo corpus, original paired bank and PixelShift split. All observation panels and protected captures stay evaluation-only.
- The [input audit](read-inputs.json) covers 18 signed Bayer patches per scene. On 7D-1, 2,822 of 4,718,592 readings fall below −3.5σ. On the bedroom tapestry just 43 do. Replacing the fitted correction with the gated version changes the average by 0.045 and 0.030 DN16 respectively. The corresponding RMS changes are 1.43 and 0.57 DN16. Turning correction off altogether changes the 7D-1 input by 99.50 DN16 RMS. Large isolated changes warrant checking specks separately. These measurements precede reconstruction and include unscored border sites.

## Order and controls

The [supervisor](../../../scripts/run_nafnet_pilots.py) waits for the existing queue lock, terminal status, verified Envelope EMA and numerical review. A separate GB10 gradient check precedes the work below. Optional diagnostic or timing failures get explicit pending records. Training failures stop the sequence after retries. The existing pause and resume commands in [the queue guide](../../nafnet-detail.md) cover this service too.

1. [Replay controls](../../../scripts/audit_nafnet_pilots.py) compare the current, disabled and −3.5σ read correction on Quality 2, Directional and Envelope. The camera patches use FP32 without lens metadata. The GFX crops use the same embedded prior for all three. Candidate dark components on detailed edges still need inspection. Compare the calibrated plaque base, optical head, combined unclipped proposal and final output with the same row profiles. Measure 384/32 and 512/64 differences against 384/64 on overlap bands and interiors across the two fences, platform, IFC sky and tower. A 448 px stride shifts the phase of the 128 px pooling windows.
2. Screen 512/64 at batch one plus 384/64 and 512/64 at batches four and eight, each with and without CUDA Graph replay of the TensorRT trunk. The batched engines use a 1/4/8 profile, builder level four and a timing cache. The eager heads receive varying lens offsets. Require FP32 RMS error at most 0.001 on all three probes and the singleton fallback. A tile-based estimate only selects a candidate. Run repeated full RGB16 exports with paired Quality on both cached 102 MP RAWs for the control, selected batched policy and the same batched policy on unpruned Directional. Report actual end-to-end time.
3. Train the [three pilots](../../../configs/nafnet-detail.json) independently from Directional 24k EMA `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`. Each keeps Envelope’s 26 blocks, joint optical bound, seed and 12,000 × 24 example budget. Check previews at 100, 3k and 6k. Every endpoint runs the normal numerical panels, fixed renders and timing suite. Review native files separately before closing the record.

| Pilot | Matched comparison | Change |
| --- | --- | --- |
| Fade | Envelope | Exclude optical batches from distillation. Hold output and feature weights at 0.12 and 0.08 through 4k, then linearly reduce both to zero by 8k. Keep peak LR 3e−5. |
| Balance | Fade | Peak LR 6e−5, EMA 0.999, measured-pair weight 0.30. Use repeat weight 0.22 with pooled error variance and bias at 2×, 4× and 8×. Add bounded phase offsets and keep row and column noise. Penalize excess beyond 0.4% of the target range on the optical proposal, combined proposal and final output with a noise-scaled Huber loss. |
| FiLM | Balance | Add a shared metadata encoder and nine zero-initialized gain/bias projections at the first normalized block of each scale. Carry the per-image code through every patch and the TensorRT input. |

Balance and FiLM have 3,016 repeat updates, 1,228 low-contrast diagonal lattice updates, 1,202 broader strand updates and 1,154 ordinary photo updates. The strand weight is 0.12. The narrow examples use 0.35–1.2 px widths, 2.5–6 px pitch with a longer-pitch subset up to 9.5 px, high-gain profiles and −4 to −1.5 EV. Missing segments and empty controls retain the distance penalty. Measured, native, PixelShift, exact flat and optical slots are unchanged. Balance tests a combined recipe. Individual changes would require follow-up controls.

## Preflight and limits

A CPU FP32 test with the pruned Directional weights found zero change at FiLM initialization on a paired optical batch and after checkpoint reload. The ONNX checker accepted a 512 px export with dynamic batch axes for features, conditioning and output. [Colab T4 measurements](t4-recompute.jsonl) use synthetic data and random weights with nonzero residual gains. They test forward and backward execution only. Four 256 px crops fit in FP32. The first 320 px attempt exhausted memory. Recomputing block activations let all six cases pass with a peak of 3.76 GB. No project images or weights were uploaded.

The training supervisor uses the original local dataset and BF16 path. A longer run, spatial attention, FP8 calibration and full optical graph capture remain separate decisions. Compare all seven photo conditions, known and unseen cameras, flat residuals, repeated reads, distant leakage, calibrated star profiles, false color, shadow specks and the registered native references before selecting a model. A 30 s export and 37.65 dB remain unverified targets.
