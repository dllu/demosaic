# Reduce color casts in jointly saturated white highlights

Recorded: 2026-11-27T17:06:25-08:00 (America/Los_Angeles).

A darker DINO preview did not consistently improve recovery. Moving jointly saturated white pixels halfway toward their brightest restored display channel helped on the varied-camera pilot. A hard cutoff could toggle a large pixel edit at reference white. We replaced it with a one-eighth-stop transition, compared both implementations and checked another 192 source-disjoint photographs at multiple noise levels. [Rule, native triplets and losses](../docs/neutral-highlights.md) · [Frozen studies](../docs/results/neutral-highlights-v1/publication.json)

The optional post-blend edit improves V120 and Corpus 100k two-stop recovery by 0.829 and 0.767 dB on the fixed 427 photos. A blue sky loses color, so full DINO with the original colors remains the default. The CPU edit took 0.234 and 0.235 seconds on the 102 MP platform frame. Full TIFF codes were reproduced and both DNG/JPEG export paths were checked. The ordinary broad camera scores matched the existing endpoints. [PSNR history](../docs/performance-history.md)

Native inspection covered the lit sign, sky, building, foliage, chain-link fence and both green cab meshes at both noise profiles. Embossed shell texture and some fine fence crossings remain missing. [Main GFX](../docs/gfx-qualitative.md) · [Fine cab mesh](../docs/gfx-green-mesh.md)
