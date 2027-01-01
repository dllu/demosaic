# Anchor28 review and Pairs28 progress

Recorded: 2027-01-01T07:35:58-08:00 (America/Los_Angeles).

[Anchor28 12k](../docs/results/native-nafnet-anchor28-012000/report.md) completed training, numerical evaluation and native inspection. Keeping half the teacher weight on ordinary photos after 6k recovered about 82% of General28’s late photo PSNR loss. It qualifies for Synthesis if another factor passes. Both CLI exports averaged under 30 seconds. [PSNR history v74](../docs/performance-history.md) includes the completed endpoint.

The [platform](../docs/gfx-qualitative.md) still loses lower links and the [left mesh](../docs/gfx-green-mesh.md) has gaps. Calibrated worst bright overshoot reaches 7.05%. Repeat SNR still trails Quality by 1.31 dB. Keep Quality 2 for general use.

The [Pairs28 9k preview](../docs/results/nafnet-refinement/report.md#pairs28-at-9k) is close on 16 photos. On the nominal CPU cab replay, widening channel pooling trades right contrast for left. The 12k run and evaluation continue as scheduled.
