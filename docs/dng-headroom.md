# Editing highlights in a linear DNG

Use `--linear-headroom auto` with the [RAW/XMP batch exporter](dng-export.md)
to retain camera-linear predictions above reference white. A fixed scale of
4 reserves two stops across a batch. The default scale of 1 gives the finest
shadow quantization. Increasing the scale from 1 to 4 makes each integer
step four times larger throughout the image.

Each DNG stores the scaled camera RGB and records the scale in its image
description. Its white level is 65535. The standard `BaselineExposure` tag
gives the nominal exposure shift in stops, log₂(scale). On the tested
darktable build, that tag alone left the preview dark. The exporter therefore
sets the adapted history's RAW-preparation white point to round(65535/scale),
with zero black and zero crop. This restores nominal brightness before
the photographer's exposure and color edits. Keep the exported `.dng.xmp`
alongside the DNG when editing in darktable. Other editors may interpret
baseline exposure differently. [Adobe DNG specification, BaselineExposure](https://www.kronometric.org/phot/processing/DNG/dng_spec_1.4.0.0.pdf)

## Two stops down in darktable

In darktable 5.5.0+1479, a neutral exposure edit gave the same sampled green
midtones at both scales. A −2 EV edit separated three brighter input patches
that had collapsed to a single code in the conventional DNG. An exposure-only
source XMP gave the same results as a history containing RAW preparation. These
are measured sRGB JPEG codes from the centers of constant patches.
[RGB readings and edit fixtures](results/dng-headroom-v1/validation.json)

| Camera-linear patch | 0.20 | 0.50 | 1.00 | 1.50 | 2.00 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scale 1, −2 EV | 54 | 86 | 156 | 156 | 156 |
| Scale 4, −2 EV | 54 | 86 | 156 | 199 | 232 |

## Native photo comparisons

Both triplets show noisy Malvar, V120 with an auto-scale DNG, and the exact
original before simulated overexposure. We decoded the DNG samples with
LibRaw, applied the recorded scale and rendered every column with the same
matrix and white balance. Both are native 160×160 crops at [48,48] in the
256×256 RGGB context, scene exposure ×4, display ×0.25, shot/read
0.00008/2.56e−8, V120 FP32 EMA SHA256
`a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`.
[Source, coordinates, scales and file hashes](results/dng-headroom-v1/native.json)

**Dahlia ‘Moonfire’** gains yellow petal shading at scale 3.01047. The outer
veins remain softer than the original. Dominicus Johannes Bergsma, CC BY-SA
4.0. [Source photograph](https://commons.wikimedia.org/wiki/File:Dahlia_'Moonfire'_005.JPG) ·
[Unit and auto comparison](images/dng-headroom-v1/dahlia-comparison.png)

![Noisy dahlia, auto-scale DNG, exact original](images/dng-headroom-v1/dahlia-triplet.png)

**Saint François Xavier** loses the pink cast on the robe at scale 1.99748.
The original shows finer gold embroidery. Joseph-Marie Vien, CC0 source.
[Source photograph](https://commons.wikimedia.org/wiki/File:Saint_Fran%C3%A7ois_Xavier_Versailles_1753_Joseph_Vien_Versailles_MV9044.jpg) ·
[Unit and auto comparison](images/dng-headroom-v1/median-comparison.png)

![Noisy robe, auto-scale DNG, exact original](images/dng-headroom-v1/median-triplet.png)

## Full-frame GFX100S and cab mesh

On DSCF3879 ISO6400, V120 FP16 restored 102 MP in **27.11 s** on the GB10.
The complete batch export took **38.42 s** including startup, DNG, full-size
JPEG, sidecar, EXIF copy and hashing. An earlier run took 38.45 s and
produced the same JPEG pixels. Both used a neutral XMP,
512-pixel tiles, 64 overlap, batch four and shot/read 0.00128/6.5536e−6.

Auto chose scale **2.717597**, giving a baseline exposure of +1.442332 EV
and a darktable nominal white code of 24115. All **305,987,556** stored
DNG channel codes matched the earlier auto TIFF. Of these, 237,606 were more
than half a quantization step above reference white. Pulling the exposure
down two stops in darktable changes the inner blue sign strokes by up to
47 JPEG codes. The second neon crop changes by at most seven. Both exports
still show soft sign edges. [Full-frame receipts](results/dng-headroom-v1/frame.json) ·
[LibRaw release replay](results/dng-headroom-v1/replay.json) ·
[Blue sign, native](images/dng-headroom-v1/gfx-4692-1796.png) ·
[Second sign, native](images/dng-headroom-v1/gfx-9060-2050.png)

At the original exposure the two darktable JPEG exports differed by a mean
0.174 of an 8-bit code per channel. The 99th percentile was two codes.
On the train’s bright orange destination sign the largest change was in
blue, from 153 to 2 at [7722,3143]. The character looks yellower in the
auto export. The true color of that clipped LED is uncertain.
[Native zero-EV sign comparison](images/dng-headroom-v1/gfx-nominal-peak.png) ·
[JPEG comparison](results/dng-headroom-v1/validation.json)

Decoded DNGs reproduced every displayed code of the earlier auto TIFFs in
all eight standing views. In DSCF3879 the sky is smooth, the coarse fence
retains its crossings and foliage stays soft. For DSCF3842 we restored the
768-pixel cab context under each established noise profile. The transferred
profile shows diagonal texture on the right, but many crossings remain
missing. The independent ISO100 AHD images and camera JPEGs are qualitative
references with different capture conditions. [Eight native comparisons and hashes](results/dng-headroom-v1/standing.json) ·
[Standing boards with ISO100 and camera JPEGs](v120-linear-headroom.md#full-frame-and-standing-gfx-checks)

The TIFF and DNG writers now interleave the model's planar output into a
reusable strip buffer. In six alternating runs on the same decoded 102 MP
frame, median DNG validation and quantization took **0.306 s** versus
**0.536 s** before the change. Both produced the same SHA256 for 611,975,112
sample bytes. These timings exclude storage and neural inference.
[Writer timings, sources and measurements](results/dng-headroom-v1/validation.json)
