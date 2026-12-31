# General28 review and four queued refinement trials

Recorded: 2026-12-30T20:44:06-08:00 (America/Los_Angeles).

[General28](../docs/results/native-nafnet-general28-012000/report.md) finished 12k updates in 9.23 active hours. The [v71 history](../docs/performance-history.md) includes its 37.365 / 54.004 / 53.751 dB panels. On ordinary photos it improved 415 of 427 source means over Generalbase. The 16-photo preview declined after 6k, and the 102 MP CLI times reached 31.19 and 31.17 s. Quality 2 remains the local recommendation.

I inspected the 37 registered cases. The [cab](../docs/gfx-green-mesh.md) improved under nominal ISO 6400 but lost contrast with station conditioning. The [platform](../docs/gfx-qualitative.md) sky stayed smooth and lower links still merged. The calibrated plaque had a 2.436 px transition and 6.86% peak on the worst row. [Review bindings](../docs/results/native-nafnet-general28-012000/review.json) and [exact targets](../docs/results/native-nafnet-general28-012000/exact-comparison.png) preserve the comparison.

The [new queue](../docs/results/nafnet-refinement/report.md) leaves Gentle28 and General4 intact. I verified the [handoff](../docs/results/nafnet-refinement/handoff.json), the four intermediate EMA histories and the frozen trainers at `6e7ebafd`. First compare 6k, 9k and 12k on the full panels. Then test optical gain and tile geometry, followed by four independent 12k trials. Reconsider a longer combined run after inspecting the tradeoffs. The new trainers and larger tiles passed CPU checks. GPU measurements and all four new training results remain pending.
