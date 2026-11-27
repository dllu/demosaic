# Test DINO on clipped tiles and fuse the CUDA noise inverse

Recorded: 2026-11-27T14:54:08-08:00 (America/Los_Angeles).

The fixed photo panel uses one white balance. Omitting DINO on heavily
clipped tiles improves two-stop recovery by 0.155 dB for V120 and
0.154 dB for Corpus 100k there. The first saturation-only rule lost
0.026 dB on 128 varied-camera Corpus photos at the recommended tile size.
A two-thirds-stop neutral clipping check recovered much of the largest
development losses. On 192 additional test photos the final Corpus
gain was 0.014 dB, with 90 improved, 50 worse and 52 tied. V120 gained
0.072 dB. Both intervals span zero. The new route is opt-in.

The fused CUDA expectation-table inverse reproduced every V120 floating
tile output and the complete platform TIFF. Forward time dropped 2.03%.
On the twelve overexposed 1152-pixel photographs the separate context
bypass saved 15.3% across warmed Corpus restores. Reviewed both standing
GFX families and the one qualifying DSCF3842 sign tile. The general
model and chart continue to describe the frozen native DINO checkpoints.

[Measurements and transfer photos](../docs/clipped-context.md) ·
[Main GFX](../docs/gfx-qualitative.md) · [Cab mesh](../docs/gfx-green-mesh.md) ·
[Checkpoint PSNR history](../docs/performance-history.md).
