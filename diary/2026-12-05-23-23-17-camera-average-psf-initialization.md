# Weight averaging and PSF initialization on registered photos

Recorded: 2026-12-05T23:23:17-08:00 (America/Los_Angeles).

The single camera-weight average scores 37.26833 dB on the fixed 427 photographs. It improves on Quality by 0.02086 dB, wins 294 images, and trails Quality on all five unseen camera scenes. Its independent low/middle/high repeat SNR differences are −0.188/−0.242/−0.227 dB. The PSF-initialized 12k endpoint scores 37.25514 / 54.29964 / 53.78553 dB. [Training receipts, paired differences and two exact crop triplets per model](../docs/comparisons/unified-frame/optical-teacher-controls.md)

Both complete fixed replays include DSCF3879/3880, the smaller cab fence and both JPEGs, the full three-prior IFC set and all four controlled exact targets. The averaged network leaves an even station sky. Dark openings in the larger fence and missing diagonal strands below the cab crossbar persist. At the embedded lens profile V7 preserves finer plaque lettering. The separate six-crop camera panel is tracked independently. [Main station](../docs/gfx-qualitative.md) · [Cab and both photographic references](../docs/gfx-green-mesh.md) · [Q2, Sony and GFX 50R](../docs/cross-camera-qualitative.md)

Registry v45 adds both sets of independently measured 427-photo and known/unseen-camera results and binds their original source and checkpoint receipts. The chart includes 152 endpoints and 501 source records. [Performance history](../docs/performance-history.md)

Two training-only changes have matched controls in progress. Antialiased cylindrical strands have independent local occlusion and shading. The second experiment crosses known changes in actual photographic detail with electronic read perturbations at identical Bayer positions. Each of its four measurements has the calibrated photon and read marginals. Both forks preserve the original single-pass inference architecture.
