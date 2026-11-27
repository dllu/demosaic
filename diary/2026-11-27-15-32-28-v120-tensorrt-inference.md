# Compile V120 DRUNet and DINO for 102 MP inference

Recorded: 2026-11-27T15:32:28-08:00 (America/Los_Angeles).

Added cached TensorRT 11 execution to inference, benchmark and DNG export.
Both V120 and Corpus 100k restored the 101.996 MP GB10 test frame in 19.27 s
with cached engines. Interleaved comparisons reduced tile-loop time by
28.75% and 30.17%, respectively. The fixed 427-photo means changed by
−0.00010 and −0.00015 dB. The V120 FP32 highlight guard took 50.92 s
and stayed within 0.054 DN16 RMS of FP32 near saturation.

Viewed two exact highlight triplets and all eight standing GFX crops for
each checkpoint. Eager and compiled views retained the same foliage softness
and weak cab-mesh crossings. Keep V120 for general inference and Corpus
100k for exposure recovery. This was an inference-only change to two
existing EMA checkpoints. [Timing, fixed panels and native evidence](../docs/v120-tensorrt.md) ·
[Main GFX review](../docs/gfx-qualitative.md) · [Cab mesh review](../docs/gfx-green-mesh.md) ·
[Checkpoint history](../docs/performance-history.md).
