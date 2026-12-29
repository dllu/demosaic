# How much does restoring encoder depth help?

December 29, 2026. **Try 28 blocks first.** Restoring two of the four missing blocks in the last encoder recovers more of the initial ordinary-photo loss than the other two-block variants. The trained gain and deployment cost remain open.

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

## Timing and next comparison

[FiLM optical graph replay](../nafnet-innovation/report.md#full-frame-timings) used 28.77 and 28.81 s on two 102 MP frames. That leaves about 1.2 s for additional work, or about 1.4 ms per tile across 850 tiles. Including CLI startup leaves about 0.6 s. FiLM uses different conditioning and an optical bound.

The [depth timing script](../../../scripts/probe_nafnet_depth.py) waits for the GB10 training lock. It compares two untouched subsets of the Directional EMA and the full teacher with the same optical path, 384 px TensorRT tiles, 32 px overlap and full optical graph capture. Each depth gets two RGB16 exports per scene with paired Quality controls. Results are pending in `.cache/unified-v11/dec26/depth-replay/`. Reuse the same files with `PYTHONPATH=src:scripts .venv/bin/python scripts/probe_nafnet_depth.py --time` after sourcing `scripts/env.sh`.

If the measured time permits, compare a 28-block student with the matched 26-block learned recipe, keeping the exact draws, teacher, learning rate, EMA and losses. Verify full427, shadows, measured cameras, both fences, star profiles, leakage and two-scene timings. No additional training has been scheduled for this screen.
