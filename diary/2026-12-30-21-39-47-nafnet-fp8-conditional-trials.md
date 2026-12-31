# Queue Directional FP8, full encoder timing and conditional NAFNet trials

Recorded: 2026-12-30T21:39:47-08:00 (America/Los_Angeles).

The [expanded queue](../docs/results/nafnet-refinement/expanded-handoff.json) was waiting behind General4 at Gentle28 step 10,774. The priority supervisor and GPU trainer kept their locks while the waiting service reloaded. The original four trainers remain frozen at `6e7ebafd`. The three conditional trainers use `5dbfe271`. [Restart instructions](../docs/nafnet-detail.md#operation)

The [tests and decisions](../docs/results/nafnet-refinement/report.md) put actual 102 MP timing ahead of further depth decisions. Encoder30 keeps the full final encoder. The speed test includes the student conditioning and pooling, unlike the initial block bypass. Both 36-block FP8 graphs and all three Encoder30 graphs passed full ONNX checking. E4M3 simulation with broader calibration lost 0.00583 dB on 16 development photos. Extreme synthetic noise still exceeded the usual error limit. The timing experiment requires explicit opt-in and logs the engine inspector. GPU speed and quality remain unknown.

The 9k Gentle28 advantage was 0.00758 dB over General28. Keep the matched four trials at the original learning rate. Wider pooling helped the left mesh slightly and hurt the right. Repeat after Pairs28. Flat28 changes only the high-frequency residual term relative to Noise28. Synthesis combines distinct gains only if the measured comparisons support them. No global attention or increased flat sampling in this round.

The targeted run passed 527 tests with 25 skips and three ONNX warnings. The checks covered selection, training gradients, timing provenance, lock handoff, deployment comparisons and [history](../docs/performance-history.md). No new training endpoint finished. [General28](../docs/results/native-nafnet-general28-012000/report.md) remains the latest reviewed trial for the [platform](../docs/gfx-qualitative.md) and [cab mesh](../docs/gfx-green-mesh.md). Numerical evaluation and actual viewing of future runs remain separate. Quality 2 remains recommended.
