# Accelerate the anchored FP32 measurement projection

Recorded: 2026-11-27T15:56:09-08:00 (America/Los_Angeles).

The [residual-depth profile](../docs/v120-residual-depth.md) identified the
measurement projection as a 5.5 ms stage on a four-tile forward. A specialized
FP32 CUDA kernel uses the single observed CFA channel and preserves the dense
accumulation order. Including the mask in the first fused multiply-add was
enough to change downstream FP16 output, so the kernel rounds that product
first.

All 109,488,111,616 audited projection values and every stored channel on both
102 MP TIFFs matched the dense path. The paired compiled tile loop fell by
2.49% on V120 and 2.66% on Corpus. Warm restores took 18.75 s and 18.74 s.
The shaded sky, missing mesh crossings and highlight color tradeoffs remain
visible in the same native evidence. Both guarded TIFF and edited linear
DNG reproduced the prior channel codes. [Current report](../docs/v120-tensorrt.md#faster-fp32-measurement-projection) ·
[Exact checks, sources and timings](../docs/results/anchored-projection-v1/publication.json).
