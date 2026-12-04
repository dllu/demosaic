# Learn lateral chromatic aberration directly from the Bayer mosaic

Recorded: 2026-12-03T20:26:34-08:00 (America/Los_Angeles).


The previous sign experiment rewarded step width and zero overshoot on three painted stars. Its material fit gave every star a constant interior. Nearby green photosites within the faces covary, and the raw 10th–90th percentile spans reach 1,320–1,564 DN16. A finite-area sensor and an aligned radiance target preserve the tonal signal that the step criterion erased. [Absolute profiles and native crops](../docs/comparisons/direct-ca/README.md#what-the-raw-green-sites-say-about-the-stars)

Trained the standalone Direct CA network from random initialization on all 90,778 QI training sources plus procedural imagery, redrawing optics, camera, field and noise each pass. The 40,860-update EMA endpoint completed 1,307,208 observations in 971.32 s. The whole plaque improved in color alignment. The gold type and wreath gained less than the date and shields. On 128 distinct validation photographs the conditioned network gained 1.67 dB over the same weights followed by a geometric warp. Quality plus a warp won the 48-scene procedural panel. [Training, optical tests and triplets](../docs/comparisons/direct-ca/README.md)

Finished the fixed427 and both camera panels, registered their lower scores and regenerated the chart. Quality remains preferred for general use. Viewed the two standing fences under their frozen profiles, all four exact targets and IFC at ISO 700, 1600 and 2500. Cab mesh loss and sky mottling are the largest real-scene regressions. [Performance history](../docs/performance-history.md) · [Platform review](../docs/gfx-qualitative.md) · [Fine cab mesh review](../docs/gfx-green-mesh.md) · [IFC and exact targets](../docs/comparisons/direct-ca/README.md#general-denoising-and-standing-scenes)
