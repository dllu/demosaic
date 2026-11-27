# Preserve highlight range through darktable DNG edits

Recorded: 2026-11-27T15:14:38-08:00 (America/Los_Angeles).

Added opt-in highlight headroom to the RAW/XMP batch exporter. A DNG
baseline-exposure tag alone left the darktable ramp dark. Calibrating the
sidecar's RAW white point restored midtones and preserved the photographer's
−2 EV edit. LibRaw and TIFF decoding agreed across all 305,987,556 samples
on DSCF3879. The brightest LED in the nominal JPEG also changed hue, so
scale 1 remains the default. V120 remains the general model and Corpus 100k
the highlight alternative. [Report and native comparisons](../docs/dng-headroom.md)

Shared a bounded interleaved strip buffer between TIFF and DNG export.
Verified identical sample bytes against the previous DNG writer. The
[timing receipts](../docs/results/dng-headroom-v1/validation.json) isolate this cost
from model inference and storage.

Rechecked the [main platform](../docs/gfx-qualitative.md) and both profiles
on the [green cab mesh](../docs/gfx-green-mesh.md). All eight native DNG
views reproduce the previous auto TIFF displays. This run changes export
and darktable handling. The trained weights and comparable measurements in
the [model history](../docs/performance-history.md) still apply.
