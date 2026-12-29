# Review Multiscale and test smaller reductions in encoder depth

Recorded: 2026-12-29T10:39:50-08:00 (America/Los_Angeles).

[Multiscale 12k](../docs/results/native-nafnet-multiscale-012000/report.md) completed training, the photo and measured-camera panels, and native inspection of all 37 cases. [History](../docs/performance-history.md) includes it in registry 69. The 202 previous points remain unchanged. The generator suite passed 127 tests. Distant crossing response fell 29% versus FiLM, but the [cab mesh](../docs/gfx-green-mesh.md) weakened on the left and the [platform](../docs/gfx-qualitative.md) still lost lower links and foliage detail. The small unseen preview lead reversed. Keep Quality 2 as the local recommendation.

[Generalbase and Innovation](../docs/results/nafnet-innovation/report.md#paired-3k-preview) are effectively tied on ordinary noise at 3k. [Restoring two final encoder blocks](../docs/results/nafnet-depth/report.md) recovers 0.211 dB at initialization, compared with 0.066 for two bottleneck blocks. Trained Compact already recovers 0.311 dB on the same observations. The trained gain requires a controlled comparison.

The 26/28/36-block export screen waits on the existing training lock at a natural boundary. The 26- and 28-block checkpoints contain subsets of the original Directional EMA with zero additional updates. The 28-block variant passed CPU reload and static 384 px ONNX export. All 63 NAFNet and sensor tests passed. No training order, inference default or protected source changed.
