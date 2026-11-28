# Speed up the FP32 DRUNet output convolution

Recorded: 2026-11-27T16:38:19-08:00 (America/Los_Angeles).

Profiling V120's compiled DRUNet showed 13 ms per four 512-pixel tiles for the final skip and RGB convolution. An ordered FP32 kernel reduced this to 4.18 ms. Independent per-tap sums were faster but introduced rounding differences. The released kernel gained 6.60% on the paired V120 tile loop and 6.53% on Corpus. Both full 102 MP exports matched in every RGB16 channel. [Performance report and native crops](../docs/drunet-output-speed.md)

All 3,162 canonical batches per model were replayed, including photos, known/unseen measured-camera panels and highlight recovery. Their FP32 tail outputs and recorded scores matched. Both standing GFX families were inspected at their published native ROIs. The guarded TIFF, DNG and edited JPEG reproduced the previous export codes. No training ran or broad scores changed. [Main GFX](../docs/gfx-qualitative.md) · [Cab mesh](../docs/gfx-green-mesh.md) · [Version history](../docs/performance-history.md) · [Archived measurements](../docs/results/ordered-rgb-output-v1/publication.json)
