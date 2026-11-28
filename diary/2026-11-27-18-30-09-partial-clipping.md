# Correct flat, partly clipped Bayer channels from the measured saturation fraction

Recorded: 2026-11-27T18:30:09-08:00 (America/Los_Angeles).

The previous ISO100 resonator crop had roughly half the green Bayer sites at white, yet the Corpus prediction averaged 1.125 for exact green 1.000. Estimate a flat channel from the clipping fraction and check the deficit below white. Publish the resulting edit as opt-in for low-noise, nearly uniform highlights.

The [study and native triplets](../docs/partial-clipping.md) include fixed 427-photo and known/unseen camera results, 64 and 12 large photos and 128 additional source-disjoint ISO100 photos. The latter means gained 0.164 dB with V120 and 0.134 dB with Corpus. Removing the largest gain still leaves 0.070/0.042 dB. The radio backdrop loses cyan and a separate camera backdrop develops pink. High-ISO chrome can acquire a cyan patch. Keep V120 Small as the general checkpoint and leave the edit off by default.

Checked the [platform](../docs/gfx-qualitative.md) and [cab mesh](../docs/gfx-green-mesh.md) at native size with both noise profiles and independent references. All standing display crops reproduced their previous pixels. Restricting correction work to RAW regions with clipped sites gave byte-identical full-frame FP32 results and took about 82 ms on the platform frame. The edited Corpus DNG decoded exactly to its TIFF. All 130 focused tests passed. The [training chart](../docs/performance-history.md) retains its established endpoint policy. [Source-bound publication](../docs/results/partial-clipping-v1/publication.json)
