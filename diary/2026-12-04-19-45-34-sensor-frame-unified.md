# Train a sensor-frame joint restorer with phase-shared conditioning

Recorded: 2026-12-04T19:45:34-08:00 (America/Los_Angeles).


Built the [sensor-frame architecture](../docs/comparisons/unified-frame/README.md) with a shared full-resolution CFA stem, calibrated clipping and camera metadata, noise-anchored scale, one local-window attention block inside DRUNet, and a robust frame-wide blind lens fit. The backbone and lens start from separately identified FP32 EMA checkpoints. The [64,000-update schedule](../docs/results/unified-frame-v7/launch.json) includes a complete shuffled traversal of the 108,934-source native bank. The earlier [Bayer-geometry and independent-repeat controls](../docs/comparisons/unified-physics/README.md) retain their own source and weight identities.
