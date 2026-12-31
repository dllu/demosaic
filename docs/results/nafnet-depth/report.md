# How much does restoring encoder depth help?

December 31, 2026. [Gentle28](../native-nafnet-gentle28-012000/report.md) gains 0.0067 dB on ordinary photos over [General28](../native-nafnet-general28-012000/report.md) at 12k. [General4](../native-nafnet-general4-012000/report.md) finished 0.244 dB below Generalbase on ordinary photos.

## Development previews

[Paired measurements](paired-dec30.json) use the same 16 development photos, one Bayer pattern per photo and five ordinary noise conditions. Values are sRGB PSNR in dB with zero lens prior. This small selection informed the architecture decision and cannot replace a full evaluation.

| Model | 3k | 6k | 12k on the same 80 inputs |
| --- | ---: | ---: | ---: |
| General28 | [37.550](nafnet-general28-003000.json.gz) | [37.559](nafnet-general28-006000.json.gz) | [37.539](../nafnet-refinement/report.md#compare-saved-weights) |
| Gentle28 | [37.551](nafnet-gentle28-003000.json.gz) | [37.561](nafnet-gentle28-006000.json.gz) | [37.548](../nafnet-refinement/report.md#compare-saved-weights) |
| General4 | [37.154](nafnet-general4-003000.json.gz) | [37.249](nafnet-general4-006000.json.gz) | [37.270](../native-nafnet-general4-012000/primary-rows.jsonl.gz) |
| Generalbase | [37.507](../nafnet-innovation/nafnet-generalbase-003000.json.gz) | [37.519](../nafnet-innovation/nafnet-generalbase-006000.json.gz) | 37.501 |
| Compact | [37.530](nafnet-compact-003000.json.gz) | [37.547](../nafnet-innovation/nafnet-compact-006000.json.gz) | 37.561 |

[General4 at 9k](nafnet-general4-009000.json.gz) reaches 37.262 dB on those 80 observations. This is 0.282 below [General28](../nafnet-refinement/general28-009000.json.gz) and 0.289 below [Gentle28](../nafnet-refinement/gentle28-009000.json.gz). All 148 observation hashes match across the three 9k CPU IEEE FP32 checks. General4 also trails Gentle28 by 0.061 and 0.062 dB on the known and unseen camera previews. The 3k and 6k checks used CUDA IEEE FP32. At 12k the same 80 inputs reached 37.270 dB. The full 427-photo result was 37.044 dB across seven conditions. CLI times were 29.30 and 31.35 s.

Restoring two encoder blocks gained 0.040 dB over Generalbase at 6k, improving all 16 source means. Against 6k Compact the gain is 0.012 dB on average, with 13 wins. ISO 12800 and shadow scores rose to 33.787 and 40.194 dB versus Compact at 33.779 and 40.178. Small known and unseen camera previews moved in opposite directions, −0.081 and +0.066 dB.

Against finished Compact, General28 at 6k wins eight sources and averages 0.003 dB lower. It trails original Stage 2 by 0.109 dB and Directional by 0.129 dB. Neither reference measures the fitted Quality 2 policy. At 3k the two 28-block rates differ by just 0.001 dB, with seven wins for Gentle28. [Generalbase and Innovation](../nafnet-innovation/report.md#completed-pair) both lost ground after 6k. Both 28-block schedules also give lower preview means at 12k than at 6k.

## Which gap?

[Directional 24k](../native-nafnet-directional-024000/report.md) has 36 residual blocks and scores 37.545 dB over all seven conditions on 427 photos. [Compact 12k](../native-nafnet-compact-012000/report.md) retains 26 blocks and scores 37.400 dB after distillation. On [five ordinary noise conditions](../native-nafnet-compact-012000/ordinary.json) the difference is 37.533 versus 37.408 dB. Compact also gains 0.393 and 0.162 dB on the two small measured camera panels. Both architecture and training differ.

At the **same 26 blocks**, changing the schedule from [Fade](../native-nafnet-fade-012000/report.md) to [Balance](../native-nafnet-balance-012000/report.md) costs 0.108 dB on full427. The number of ordinary photo batches falls from 3,944 to 1,154 alongside changes to learning rate, EMA and other losses. [FiLM](../native-nafnet-film-012000/report.md) adds modulation and scores 37.254 dB. [Generalbase and Innovation](../nafnet-innovation/report.md) restore the photo allocation at 26 blocks. This helps distinguish the effects of depth and sampling, although geometry, supervision and pooling also change.

## Frozen-weight comparison

The [CPU FP32 probe](probe.py.gz) bypasses whole residual blocks in Directional EMA `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`. The 26-block control keeps final encoder indices 0, 1, 2, 7 and bottleneck indices 0, 1, 2, 9, 10, 11. All other groups stay intact. Extra indices below are zero-based. No optimizer or distillation is involved.

[Individual scores and omitted indices](probe.jsonl.gz) use the same 80 observations across 16 development photos, five ordinary conditions and zero lens prior. The two extremes reproduce the [earlier probe](../nafnet-student-preview/selective-init.jsonl) exactly. These photos have been used for architecture selection. This is a development diagnostic and has no full427 ranking.

| Blocks | Extra encoder | Extra bottleneck | Parameters (M) | Mean sRGB PSNR | Change vs 26 |
| ---: | --- | --- | ---: | ---: | ---: |
| 26 | — | — | 64.35 | 37.251 | — |
| 28 | 3, 6 | — | 68.05 | 37.462 | +0.211 |
| 28 | — | 3, 8 | 79.09 | 37.317 | +0.066 |
| 28 | 3 | 3 | 73.57 | 37.373 | +0.122 |
| 30 | 3, 6 | 3, 8 | 82.80 | 37.517 | +0.266 |
| 36 | 3–6 | 3–8 | 116.00 | 37.688 | +0.437 |

The two encoder blocks help all 16 source means. They gain 0.176 dB at ISO 12800 and 0.185 dB in shadows. The full teacher still leads this variant by 0.226 dB. The [same observations from completed CUDA IEEE FP32 panels](matched.json), matched by source, condition, CFA and input hash, give 37.561 dB for trained Compact. Training the smaller model has already recovered 0.311 dB on this subset. The teacher CPU and GPU scores differ by at most 0.000008 dB per observation. Adding the initial 0.211 dB directly to a trained score would double count some recovery.

## Full-frame depth timings

The [GB10 test](../../../scripts/probe_nafnet_depth.py) used two subsets of the Directional 24k EMA without retraining and the intact 36-block teacher. Each ran on 850 TensorRT tiles of 384 px at 32 px overlap with optical CUDA Graph replay. The two RGB16 TIFFs per model and scene matched byte for byte. Each pair ran between two Quality controls. Times are means in seconds. CLI wall time includes process startup.

| Engine | Cab export | Platform export | Cab CLI | Platform CLI |
| --- | ---: | ---: | ---: | ---: |
| [26 blocks](engine-26.json) | [30.91](cab-26.json) | [28.94](platform-26.json) | 31.46 | 29.50 |
| [28 blocks](engine-28.json) | [28.93](cab-28.json) | [28.80](platform-28.json) | 29.47 | 29.35 |
| [36 blocks](engine-36.json) | [30.27](cab-36.json) | [29.92](platform-36.json) | 30.82 | 30.45 |

The first 26-block cab export took 32.95 s and the second 28.88 s. Quality also moved from 34.96 to 31.77 s. Both measurements count. The load variation makes any small difference between 26 and 28 blocks inconclusive. All four 28-block exports fit the 30 s budget, including CLI startup. The full teacher missed on both cab exports and on CLI wall time for both files.

These depth tests lack the new pooling and conditioning. [FiLM replay](../nafnet-innovation/report.md#full-frame-timings) is a separate trained comparison. The [queue](../../nafnet-detail.md#operation) now times the actual learned models on both scenes and checks identical output with and without graph replay using the same checkpoint, RAW and engine. That check only establishes replay equivalence. Quality at the accelerated tile layout still needs separate evaluation.

## Matched training trials

Each [trial](../../../configs/nafnet-detail.json) starts independently from Directional 24k with the [Generalbase](../nafnet-innovation/report.md) draws, restored photo sampling, broader geometry and losses. Each gets 12k updates of 24 examples. [CPU reload](checks.jsonl) reproduced all outputs exactly. The linked gradient checks use small synthetic crops.

| Trial | Comparison | Question |
| --- | --- | --- |
| [General28](general28.jsonl) | Generalbase plus encoder blocks 3 and 6 | Does the initial gain survive training and the 30 s budget? |
| [Gentle28](gentle28.jsonl) | General28 with peak learning rate 0.00003 instead of 0.00006 | Does a smaller update preserve more of the teacher’s photo quality without slowing recovery too much? |
| [General4](general4.jsonl) | Generalbase with [four scales](../sensor-trials/report.md#comparisons) and quarter-resolution feature targets | Can a 10.97M parameter trunk keep useful fine detail and save export time? |

Both 28-block models have 68.44M inference parameters and identical initial predictions. Both reached 3k before General28 resumed. Final decisions require the full photo and measured-camera panels, shadows, high ISO, false crossings, both fences, calibrated stars, leakage and export timings. All three trials are complete. The [full 6k and 9k evaluations](../nafnet-refinement/report.md#compare-saved-weights) show both 28-block schedules beat their own final camera means at 6k.
