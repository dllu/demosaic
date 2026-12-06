# Trace repeat noise and mesh cancellation in the unified decoder

Recorded: 2026-12-05T17:40:30-08:00 (America/Los_Angeles).

Four EMA endpoints completed the fixed photographic and camera panels and native review. Occluded-material training reached 37.206/54.401/53.801 dB and removed the black pit beside the cab post. Balanced gradients reached 37.209/54.383/53.770 dB. The packed proximal/color control retained colored noise. The selected restoration modes remain the same. [Four endpoint receipts, native exact targets and artifact review](../docs/comparisons/unified-frame/training-controls.md) · [Source-bound PSNR history](../docs/performance-history.md) · [Platform review](../docs/gfx-qualitative.md) · [Cab review](../docs/gfx-green-mesh.md)

Six independent readings on 128 sources traced most excess high-noise variance to the decoder. The real cab decomposition separately showed 7–12 percentage points of learned cancellation by update 4,000. Added a matched teacher/student variance experiment and verified the encoder TensorRT path against the native engine with explicitly nonzero optical inputs. [Noise decomposition](../docs/results/unified-repeat-attribution/summary.json) · [Cab interventions](../docs/results/unified-repeat-attribution/cab-decomposition.json) · [Engine parity](../docs/results/unified-repeat-attribution/engine-optics.json)
