# Trace the black spots through NAFNet’s green residual

Recorded: 2026-12-11T16:35:43-08:00 (America/Los_Angeles).

I traced the [Ochanomizu black spots](../docs/results/nafnet-speck-paths/report.md) through the frozen 80k and Stage 1B +20k EMAs on CPU. In the nominal cab patches the learned correction cancels 64% and 75% of the drop below Quality’s square-root endpoint. Applying both output filters to both sets of hidden features placed the gain before the last convolution. A one-sample sweep on flat synthetic input reproduces the collapse in green. [Response and weight swaps](../docs/results/nafnet-speck-paths/response.png) · [Per-site measurements](../docs/results/nafnet-speck-paths/weights.json)

The [registered native replay](../docs/results/nafnet-speck-paths/cab.png) compares two input treatments with the original data. Limiting the RAW at the root endpoint removes the detected spots under both noise profiles, with mixed changes to directional contrast. Limiting only the direct path would overcorrect the most extreme measurement. Keep the calibrated read likelihood as a candidate for independent testing on real dark details. Training, default inference and the protected observations are unchanged.
