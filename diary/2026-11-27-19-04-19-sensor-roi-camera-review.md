# Render native regions on the full sensor tile grid and review three cameras

Recorded: 2026-11-27T19:04:19-08:00 (America/Los_Angeles).


The existing three-camera gallery ended at V115. Recreated the fixed 512-pixel inputs from the cached RAWs and verified all five input tensors against the previous fingerprints. Ran V120, Corpus 100k, V131 and V132 with their EMA weights on CPU in FP32. The current checkpoints retain finer-looking GFX50R wall texture than both released RawNIND variants. Dark Q2 relief and Sony window edges remain soft. These six regions have no clean reference. [Native three-camera boards](../docs/cross-camera-qualitative.md)

Added `infer --roi` for inspecting a visible-sensor region with the original full-frame tile context and batch slots. A 512 × 512 region on the three cameras took 1.07–1.56 s to restore and 3.08–3.52 s through the linear TIFF. All 9,437,184 RGB16 channel values matched across 12 paired exports at fixed headroom. An early local halo for partial clipping changed a few FP32 values at a corner. Matching the interpolation blocks fixed the discrepancy. The edited 102 MP lamp ROI matched both prior full TIFFs with six of 88 tiles. The ten-second full-frame target remains open. [Feature, commands and timings](../docs/sensor-roi.md)

Both checkpoints reproduced the [platform](../docs/gfx-qualitative.md) and [cab mesh](../docs/gfx-green-mesh.md) display pixels under their standing inputs and profiles. The six synthetic photo crops matched the full-canvas float predictions. No weights were trained and the [training score history](../docs/performance-history.md) retains the evaluated endpoints. The [publication](../docs/results/sensor-roi-v1/publication.json) binds the comparisons, rendering and focused tests.
