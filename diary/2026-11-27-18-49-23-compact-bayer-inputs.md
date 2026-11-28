# Reduce Bayer input assembly time and memory on GB10

Recorded: 2026-11-27T18:49:23-08:00 (America/Los_Angeles).


Compared the stabilized Bayer features against the frozen implementation at `3eae5ecd`. The positive-noise and ADC-only proxies are constant per image. Carrying one scalar and projecting directly from the packed phases removed dense memory traffic at the DRUNet input. The FP32 projection keeps its accumulation order. In training, dense measurement construction stays before photometry to preserve the tested input gradients.

At 1152 pixels with cached FP16-encoder plans, V120 restored DSCF3879 in 12.89 s and Corpus 100k in 13.09 s. Both 512-pixel quickstarts also used less peak CUDA memory. The 10-second target remains open. [Report and timing intervals](../docs/gb10-bayer-inputs.md#full-frame-speed) · [Frozen evidence](../docs/results/compact-proxy-v1/evidence.tar.xz)

Replayed the fixed 427-photo, known72 and unseen90 panels. Every individual score matched. The two existing EMA checkpoints keep their entries in the [performance history](../docs/performance-history.md). Reviewed [platform foliage, sky, building and fence](../docs/gfx-qualitative.md) and [both cab mesh priors, ROIs and JPEGs](../docs/gfx-green-mesh.md) for both checkpoints at both tile sizes. The fine mesh still has missing crossings. Eight complete TIFF comparisons were exact, as was the edited Corpus DNG decoded with LibRaw. The [README](../README.md) now uses the measured compact-input timings.
