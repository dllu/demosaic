# Local native backbone training with a circular-pupil reference

Recorded: 2026-12-06T13:04:20-08:00 (America/Los_Angeles).

The circular-pupil fit improved 298 of 427 photographs over Quality and narrowed the plaque-star transitions while recovering more of the weak nominal cab diagonal. It anchors the two local training runs. The matched plan budgets 80k updates each for X-Restormer and native NAFNet on the GB10. Both consume the same admitted source order, physical observations, optimizer schedule and objectives. [Experiment and coverage](../docs/comparisons/unified-frame/native-backbones.md)

A channel window in every attention layer still transferred a clipped lamp into distant shadows at initialization. Bounding the composed decoder isolated the lamp. Two NAF diagnostic segments exposed out-of-range donor activations and frequent severe gradient clipping on photographs. They stopped after 12 and 34 updates respectively. Their original optimizer states, update logs and recipes are preserved under `.cache/unified-v11/nafnet-unbounded-diagnostic/` and `.cache/unified-v11/nafnet-range-diagnostic/`. The full NAF schedule started with bounded local features. [Hardware receipts](../docs/results/v11-backbone-gate0/)

At 50 updates, the X-Restormer EMA trailed circular-pupil on the 16-photo development subset. Full training and native review are separate milestones. The historical chart and standing fence galleries currently cover the completed circular-pupil endpoint. [Development measurements](../docs/results/v11-backbone-gate0/xrestormer-preview-000050.json) · [PSNR history](../docs/performance-history.md) · [Platform fence](../docs/gfx-qualitative.md) · [Cab mesh](../docs/gfx-green-mesh.md)
