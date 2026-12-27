# Test shorter NAFNet pooling windows on wire crossings

Recorded: 2026-12-27T11:04:23-08:00 (America/Los_Angeles).

The [9k Fade EMA](../docs/results/nafnet-pilots/fade-009000.json) averaged 37.530 dB on 80 ordinary development observations versus 37.552 for [Envelope at 9k](../docs/results/nafnet-pilots/envelope-009000.json). Both used the same CPU FP32 evaluator. The gap grew from 0.014 dB in the matched CUDA 6k previews to 0.022 dB after teacher guidance ended at 8k. These 16 photos give a learning curve only. Fade is still training.

## Shorter pooling windows

I replayed the [Envelope 12k EMA](../docs/results/native-nafnet-envelope-012000/report.md) twice on CPU FP32, changing only the pooling window used for channel attention. The [paired measurements](../docs/results/nafnet-pilots/pooling-probe.json) cover all 96 continuing-wire pairs from the [original test](../docs/results/native-nafnet-envelope-012000/crossing-leakage.json) and the 112 photo observations from the development check.

| Measure | 128 px | 64 px |
| --- | ---: | ---: |
| False response at 48–96 px, DN16 RMS | 2.200 | 0.985 |
| False response at 6–12 px, DN16 RMS | 9.582 | 9.159 |
| Signed transfer on intact wires | 0.502 | 0.522 |
| Intact region error, DN16 RMS | 55.608 | 55.548 |
| Control background error, DN16 RMS | 43.658 | 44.054 |
| Ordinary photos, dB | 37.558 | 37.549 |

Distant response fell and signed transfer rose in all 96 cases. The paired 95% interval for intact region error straddles zero. The smaller window beats Quality’s 1.340 DN16 on the distant measure, while Quality’s 8.382 remains better near the boundary. On 16 development photos the change cost 0.017 dB at ISO 12800 and 0.018 in shadows. No full-panel, real mesh, seam or speed claims follow from this check.

To reproduce, load the same checkpoint independently for each pass. For the second pass halve `block.sca[0].window` in every [NAFBlock](../src/demosaic/backbones/native_nafnet.py) before inference. Use [the leakage evaluator](../scripts/audit_spectral_leakage.py) with coupled photons and continuing wire enabled, replacing the CUDA tensor placement in `run_model` with CPU. Score the photo records from [the development evaluator](../scripts/preview_native_backbone.py) with `_primary_batch` on CPU. The largest difference between the CPU control and the archived CUDA distant RMS was 0.000032 DN16 after rounding up.

The next comparison should vary the pooling window by scale to preserve shadow averaging. Also test training on the shorter windows with the ordinary photo budget held constant. The GB10 queue and shipping policy are unchanged.
