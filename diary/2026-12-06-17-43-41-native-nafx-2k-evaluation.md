# First full-panel evaluation of the warm NAF-X

Recorded: 2026-12-06T17:43:41-08:00 (America/Los_Angeles).

The one-block warm NAF-X completed 2,000 of its planned 80,000 local updates. This EMA averaged 31.800 dB over 427 photos and 50.865 / 49.160 dB on known / unseen camera scenes. Quality led on every photo average. Training continues independently of the slower X-Restormer. The numerical result and all 37 native cases are bound to checkpoint `1d3bc26c74aadd8cd6d274eb53e0e691e8e2911e3880e4863e97f4569753e23c`. [Study and training receipt](../docs/comparisons/unified-frame/native-nafx-2000.md) · [Performance history](../docs/performance-history.md)

I inspected the registered plaque, four exact targets, all three IFC conditioning settings and both standing Ochanomizu comparisons. Relative to 500 updates, the plaque’s bright overshoot falls from 2.04% to 0.57% with little change in transition width. Overcast-sky variation falls to 87.6 DN16 and the nominal left wire contrasts fall to 27.2% / 34.0%. The remaining color specks and weak mesh crossings are visible at normal sensor scale. [Cab](../docs/results/native-nafx-warm-002000/ochanomizu/cab.png) · [Platform](../docs/results/native-nafx-warm-002000/ochanomizu/platform.png) · [Native noisy, restored and exact targets](../docs/results/v11-backbone-gate0/photo-crops-nafx-warm-002000.png)
