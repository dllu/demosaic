# Traced the Guangzhou IFC helipad loss and night-sky halos

Recorded: 2026-11-30T17:08:30-08:00 (America/Los_Angeles).


Compared the released Fast and Quality checkpoints on the cached GFX100S RAF and the camera JPEG. The original helipad loses its outer rim in Fast. A shadow-variance fit from the RAW gives denoising ISO 700, independently reproduced within four ISO units on opposite sides of the sky. The saved RawPuppy edit exported with Quality at 700 preserves the rim and several braces.

The strongest sampled east-side halo was 10.17% below its measured Bayer green mean in Fast. Moving the tile grid 128 pixels moved the halo’s horizontal edge. Disabling the final filters left most of the error. Quality at 700 was within 0.08% of the same patch mean. The photographer approved publication of the small native comparisons. [Photographic report](../docs/comparisons/guangzhou-ifc/README.md) · [Measurements and hashes](../docs/comparisons/guangzhou-ifc/measurements.json)
