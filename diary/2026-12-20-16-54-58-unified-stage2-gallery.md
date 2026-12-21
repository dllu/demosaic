# Unified Stage 2 and the native comparison gallery

Recorded: 2026-12-20T16:54:58-08:00 (America/Los_Angeles).

The [quickstart](../README.md) now distinguishes the research Unified Stage 2 EMA from the V7 DRUNet selected by `--mode unified`. I verified both in a fresh sparse checkout. Fast stays the CLI default and Quality remains the reference in the [PSNR history](../docs/performance-history.md). This documentation update reuses completed scores. It adds no training endpoint or chart row.

The [six-model comparison](../docs/comparisons/unified-stage2/README.md) covers 37 fixed cases and 43 boards. Rebuilding reproduced the PNGs, [registration receipt](../docs/comparisons/unified-stage2/gallery.json) and [cab contrast](../docs/comparisons/unified-stage2/cab-contrast.json) byte for byte. The [platform](../docs/gfx-qualitative.md) and [cab](../docs/gfx-green-mesh.md) maps lead with these comparisons. The earlier review lists are linked from each map. The [model guide](../docs/current-model.md) and [experiment index](../docs/experiments.md) link the previous catalogues.

[Stage 2](../docs/results/native-nafnet-corpus-v2-optics-024000/report.md) improves on Quality by 0.079 dB across the five ordinary conditions and 0.295 dB across seven. The two measured camera panels still favor Quality. At native scale the refined plaque has narrower transitions with some ringing, the dark cab still loses crossings and the night sky shows more texture under residual amplification. Spectral CA has much higher wire contrast but can extend a strand beyond a real gap.

I replayed [Leica, Sony and GFX50R](../docs/cross-camera-qualitative.md) on the CPU. The historical camera scripts used the same configuration values as either multipliers or stops. Both new boards use the same linear predictions and show the two exposure conventions explicitly. The brighter display hides a faint Sony panel seam. On the separate [ornament lights](../docs/comparisons/clipped-lights/README.md) the clipped center is less cyan than V7 and still short of Quality’s white.

The [corpus-v2 credit download](../docs/credits/README.md) preserves all 117,213 Commons rows and the original attribution checksum. The [ongoing training](../docs/nafnet-detail.md) continued on the GPU throughout.
