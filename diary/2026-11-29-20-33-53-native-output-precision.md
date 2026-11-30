# Measure FP16 output and limited previews on clipped 102 MP photos

Recorded: 2026-11-29T20:33:53-08:00 (America/Los_Angeles).

The native 5k output convolution can use FP16 operands with an FP32 accumulator. The mean absolute change against ordered FP32 was below one linear DN16 code on all four 100 MP inputs. Six of eight fresh mixed-output launches met ten seconds. Both 32× digital-gain stress launches exceeded it. A separate frame-wide DINO preview limit improved the independent 18-photo mean at +1 and +2 EV. Some individual photos regressed. The combined export’s latest timings include concurrent GPU training. [Full report, two exact triplets and native GFX comparisons](../docs/native-output-precision.md)

The revised flat-shading application and RAW reader each reproduced all 16 paired TIFFs in their respective checks. The native run has durably advanced beyond its 13k resume. Numerical evaluation and image review are supervised separately at updates 18k, 50k and 100k. [Training status](../docs/native-corpus-100k.md)

The CPU suite passed 5,925 tests with 49 skipped. All 60 CUDA-enabled native-alignment, flat-shading and mixed-output tests passed, alongside the 25 TensorRT regression tests.
