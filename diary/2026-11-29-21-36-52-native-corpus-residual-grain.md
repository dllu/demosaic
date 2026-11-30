# Reduce residual grain while retaining faint luminance

Recorded: 2026-11-29T21:36:52-08:00 (America/Los_Angeles).

The 18k native mixed export reaches 30.580 dB on the 102 MP photographic sheet with the optional noise-conditioned filter. Four repeated ISO6400 draws show 47.4% less residual variance and 1.53 percentage points less signed faint contrast. I inspected the two standing GFX scenes, the six other camera windows, the repeated-draw boards and two additional exact high-ISO subjects. The isolated runtime comparison is scheduled at the training endpoint. [Report and source receipts](../docs/native-corpus-grain.md) · [Training history](../docs/native-corpus-100k.md)

The CPU suite passed 5,934 tests with 55 CUDA skips. All 98 focused CUDA, alignment, fast-scene and TensorRT checks passed. The odd-origin ROI matched the full 16-bit TIFF at all 75,831 channel codes on each of the GFX100S and H6D.
