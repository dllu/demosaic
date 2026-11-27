# Preserve editable highlights and accelerate DNG export

Recorded: 2026-11-27T14:36:53-08:00 (America/Los_Angeles).

Compared the exported camera-linear TIFF with the clean photograph before
simulated overexposure. Preserving values above white gains 3.75 dB on
average for V120 at −2 EV, improving 426 of 427 photographs. Corpus 100k
gains another 0.65 dB on this target. Updated the highlight-editing
recommendation after inspecting the dahlia and robe at native scale.
Local Bayer color-ratio extrapolation reduced mean quality. Both frozen
models still soften fine detail. The historical seven-condition PSNR
chart measures floating predictions and the standard bounded target.

The cached 102 MP GFX100S frame also retained brighter cyan sign strokes.
The standing coarse fence and both cab mesh profiles showed the same
limits on fine detail. The V120 FP16 DNG and edited JPEG took 39.27 s
end to end versus 127.95 s with autotuned FP32.

[Headroom and native targets](../docs/v120-linear-headroom.md) ·
[Main GFX review](../docs/gfx-qualitative.md) · [Cab mesh review](../docs/gfx-green-mesh.md) ·
[DNG batch timing](../docs/dng-export.md#v120-batch-timing) · [PSNR history](../docs/performance-history.md).
