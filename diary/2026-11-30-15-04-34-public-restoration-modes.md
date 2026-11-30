# Release two restoration modes with native comparisons and Commons credits

Recorded: 2026-11-30T15:04:34-08:00 (America/Los_Angeles).

The public CLI now selects Fast by default and Quality on request, verifies the published EMA safetensors, estimates noise and supports user-selected output paths. The installed wheel contains the restoration runtime. The source checkout keeps the research interfaces and archived workflows. [Inference](../docs/usage.md) · [Model identities](../docs/current-model.md) · [Research checkout and original paths](../research/README.md)

Full 101.996 MP DSCF3842 exports from the wheel took 8.64 s for Fast and 31.98 s for Quality on the GB10 with cached models and engines. Timing includes automatic noise handling, writing the linear TIFF and process exit. The two native cab crops compare those TIFFs with the released pre-upsampled RawNIND prediction, darktable AMaZE plus default profiled wavelets and the separate ISO 100 reference. The darktable pre-demosaic samples reproduced both complete Bayer regions exactly after applying the sensor-origin offset. Quality recovers some right-hand diagonal texture and all restorations miss fine crossings. [Comparison and provenance](../docs/comparisons/README.md)

The Commons attribution CSV contains the complete 95,336-source manifest split, including 90,778 training photographs. This release packages existing endpoints. Their research panel scores and the Quality chart reference still refer to the original measured weights. [Credits](../docs/credits/README.md) · [Quality reference before the CLI release](../docs/history/public-modes/quality-reference.json) · [Performance history](../docs/performance-history.md)
