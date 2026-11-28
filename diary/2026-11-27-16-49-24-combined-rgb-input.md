# Combine the anchored Bayer projection and DRUNet input convolution

Recorded: 2026-11-27T16:49:24-08:00 (America/Los_Angeles).

Computing the 4→64 RGB/noise convolution alongside the Bayer measurement projection removes two 64-channel intermediate tensors. Matching the existing 36 FP32 fused multiply-adds in order preserved all 54,744,055,808 checked input features per checkpoint and all fixed photo, highlight and camera scores. [Report and native crop triplets](../docs/drunet-output-speed.md#combined-input-and-output-convolutions)

The two kernels together shortened the paired V120 tile loop by 9.82% and the Corpus 100k loop by 9.88%. Dedicated GB10 restores of the cached 102 MP frame took 17.04 s and 16.94 s. Peak PyTorch CUDA allocation fell from 1.99 GB to 1.27 GB. Both full-frame RGB16 outputs and the native GFX crops matched their previous renders. The ADC-detail TIFF, guarded TIFF, editable DNG and edited JPEG also matched across all image channels. [Frozen timing and validation](../docs/results/combined-rgb-head-v1/publication.json) · [Main GFX](../docs/gfx-qualitative.md) · [Cab mesh](../docs/gfx-green-mesh.md)

This was an inference change to two existing checkpoints. The [PSNR chart](../docs/performance-history.md) already contains their training endpoints.
