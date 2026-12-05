# Test native spectral evidence and sensor consistency in a single restoration model

Recorded: 2026-12-05T10:50:20-08:00 (America/Los_Angeles).


Started the [native-resolution experiment](../docs/comparisons/unified-frame/native-sensor.md) against the [64k matched branches](../docs/comparisons/unified-frame/spectrum.md). An ADC-only backward pass exposed a nonfinite gradient through an inactive square root. Its numerical identity and exact gradient now have a regression test. Four Bayer layouts retain the phase of a colored sinusoid with negative blue correlation. The GB10 began the full-bank pilot while Colab allocated an L4 after two A100 capacity failures.

On the [matched 2,500-update ablation](../docs/results/unified-native-sensor-v10/packed2500-diagnostics.json), native spectrum increased cab contrast, and changing the signed-GAT input anchor explained more of the uniform-field noise than eliminating either spectrum or the detector update. A second training fork starts with all 64k attention weights, widens its native input convolution and trains the entire network on the new mixture. The slower full-resolution NAF control was suspended at its saved 500-update optimizer and EMA after 3,278 measured seconds.
