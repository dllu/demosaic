# Pairs28 review and remaining reconstruction gaps

Recorded: 2027-01-01T14:00:08-08:00 (America/Los_Angeles).


[Pairs28](../docs/results/native-nafnet-pairs28-012000/report.md) completed 12,000 updates in 9.01 active hours. Its 37.363 dB full427 result is close to General28. Known and unseen camera means improve slightly. The [history](../docs/performance-history.md) now includes 214 endpoints.

I reviewed the 37 cases for both 96/32 and 128/32 channel pooling. Distant leakage is lower, intact transfer falls and all eight original-pool [cab readings](../docs/gfx-green-mesh.md) weaken. The wider pool trades right contrast for left. The [platform](../docs/gfx-qualitative.md) still loses fine shaded detail. Both timed exports exceed 30 s.

The [matched 427-source analysis](../docs/results/nafnet-refinement/report.md#remaining-reconstruction-gaps) finds a larger high-ISO deficit on smoother targets. Most of the full427 difference between Anchor28 and Directional comes from the five conditions outside ISO 12800 and shadows. Prioritize a matched full-depth deployment comparison and test separate training guidance for smooth areas and recoverable texture. Noise28 passed 3k. Keep the existing queue and public modes unchanged.
