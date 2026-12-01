# Fix tile-dependent shadows and freeze native comparison crops

Recorded: 2026-11-30T17:57:56-08:00 (America/Los_Angeles).

The 128-column tile displacement reproduced a brightness error beside Guangzhou IFC. An initial plane substitution reduced the sky error and weakened fine wires. The final policy requires a 128-pixel supported neighbourhood before extending a smaller fit, tests contours on independent greens, and tapers around exceptional measurements at their physical sites. The two existing checkpoints supply the predictions. Training updates were zero.

On the fixed +4 EV review, Quality 1600's green RMS difference under grid displacement fell from 3.62 to 0.48 DN16. Quality 700's open-sky residual fell from 0.921 to 0.065 DN16 and its helipad response was 1.002. Fast's halo mean recovered from 303.36 to 335.91 against 337.71 measured. All 48 old/new IFC export-versus-ROI checks matched at 16 bits. The two fixed fence families and four exact-target crops retained the previous displayed detail. Published native boards and reviewed local inputs for all 36 cases per mode. [Report](../docs/comparisons/smooth-sky/README.md) · [Cache and replay](../docs/fixed-qualitative.md) · [Training bookkeeping](../AGENTS.md#bookkeeping-after-every-completed-training-run)

This is an inference-policy change. The original broad-panel measurements and checkpoint registry remain the evidence for the [training history](../docs/performance-history.md). RawPuppy integration is handled in its own project.
