# DINO context on clipped Bayer tiles

For white highlights with a cast in a negative exposure edit, the separate [neutral highlights option](neutral-highlights.md) reaches 26.54 dB on the fixed Corpus 100k two-stop panel with full DINO.

A Bayer tile with broad clipping can lose most of its highlight color in the
sRGB preview supplied to DINO. The restoration network still has the
individual sensor readings, noise prior and camera calibration. The optional
`--skip-clipped-context` runs that network without DINO when at least 1/16
of the tile's normalized sensor samples reach 0.98 and the median camera
white-balance gain is at most 1.5874 times the lowest. For a neutral
surface, the first two channels then reach white within two thirds of a
stop of each other. Tiles with zero shot
and read noise always use DINO. The sidecar records how many tiles qualified.

For Corpus 100k, the fixed 427-photo exposure-recovery gain is 0.154 dB.
On 192 further photos with varied camera color responses and overlapping
512-pixel tiles the gain is 0.014 dB, with some visible regressions.
Full DINO remains the general recommendation. Pair the bypass with `--linear-headroom auto` to retain the reconstructed
range in a 16-bit camera-linear TIFF. Apply the recorded scale when decoding
the TIFF. The separate `--fused-vst` option accelerates the numerical
inverse of the noise transform on NVIDIA CUDA. [Headroom encoding and decoding](v120-linear-headroom.md) ·
[CUDA timings](#cuda-timings)

## Fixed photos and measured cameras

Both runs used the original EMA weights with CUDA FP16. On every canonical
batch we measured native DINO and, wherever required, the same checkpoint
with its context omitted. We selected the output per tile from the observed
RAW. These fixed photo inputs have a 256×256 native context and an eight-pixel
scoring border. Each photo carries four Bayer patterns and equal weight.
The recovery score compares the floating result displayed two stops down
with the original clean scene. The standard highlight and seven-condition
photo scores use the usual reference-white target.

| Checkpoint and panel | Native DINO | Clipped tile bypass | Change |
| --- | ---: | ---: | ---: |
| V120, two-stop recovery | 25.12659 | 25.28111 | +0.15452 dB |
| Corpus 100k, two-stop recovery | 25.77566 | 25.92950 | +0.15383 dB |
| V120, standard highlights | 34.82171 | 34.83582 | +0.01411 dB |
| Corpus 100k, standard highlights | 35.12789 | 35.13011 | +0.00222 dB |
| V120, all seven conditions | 37.04012 | 37.04151 | +0.00140 dB |
| Corpus 100k, all seven conditions | 37.24744 | 37.24691 | −0.00053 dB |

The rule activated on 1,636 of 1,708 overexposed observations and 124
observations across the other six conditions. Corpus 100k improved exposure
recovery on 357 of 427 photos and regressed on 52. Its worst four-pattern
source loss was 2.51 dB. Zero tiles qualified across the 72 known-camera
and 90 unseen-camera observations. The V120 known/unseen measured-CFA means
were 54.31284/54.00815 dB and Corpus 100k scored 54.33719/53.97850 dB.

A smaller DINO preview was also tested on 387 photographic observations.
Half-resolution DINO saved 22 ms on a four-tile forward but cost 0.023 dB
on that photo subset. The clipped-tile rule was chosen after inspecting
the sparse pilot and some V120 results. The initial saturation rule was
fixed before testing Corpus 100k. The camera-spacing refinement below
keeps all the fixed photo decisions, since all 427 photos use the same
white balance [2,1,1.5]. [V120 panel](results/clipped-context-v1/v120.json) ·
[Corpus panel](results/clipped-context-v1/corpus.json) · [Configuration, sources and raw measurements](results/clipped-context-v1/publication.json)

## What the native crops show

Corpus 100k retains more of the dahlia's yellow shading with the bypass,
scoring 29.06 dB versus 27.70 dB with native DINO. The robe scores
28.76 versus 28.47 dB. Fine petal veins and the robe's embroidery
remain soft. Both triplets show noisy Malvar, the routed Corpus 100k
auto-scaled TIFF and the exact original before simulated clipping.
The shared RGGB crop is [48,48,160,160], shot/read 0.00008/2.56e-8,
scene exposure ×4 and display exposure ×0.25. Corpus EMA SHA256 is
`87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`.
V120 EMA SHA256 is `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`.
[Crop coordinates, sources and transforms](results/clipped-context-v1/corpus-native.json)

**Dahlia ‘Moonfire’**, Dominicus Johannes Bergsma, CC BY-SA 4.0.
[V120 comparison](images/clipped-context-v1/v120-dahlia-comparison.png) ·
[Corpus comparison](images/clipped-context-v1/corpus-dahlia-comparison.png)

![Noisy dahlia, routed Corpus 100k, original clean dahlia](images/clipped-context-v1/corpus-dahlia-triplet.png)

**Saint François Xavier**, Joseph-Marie Vien, CC0 source.
[V120 comparison](images/clipped-context-v1/v120-median-comparison.png) ·
[Corpus comparison](images/clipped-context-v1/corpus-median-comparison.png)

![Noisy robe, routed Corpus 100k, original clean robe](images/clipped-context-v1/corpus-median-triplet.png)

## Overlapping 512-pixel tiles

On 12 source-checked 1152×1152 photos with fresh simulated cameras and
fourfold exposure, saturation alone qualified 99/108 tiles and mean
Corpus recovery fell 0.065 dB. With the camera check, 84 tiles qualify
and the mean falls 0.007 dB. The Pinakothek facade scored 26.29 versus 26.61 dB. Both
methods soften the fine brickwork. On the cycling jersey, both give the
white cuff a pink cast and lose blue intensity. The bypass scored 20.60
versus 20.93 dB. Native 160×160 crops cross a blend band at [400,400]
in the context. The camera matrix, exposure and display are shared across
columns. [Facade, AuHaidhausen, CC BY 4.0](images/clipped-context-v1/wide-0-comparison.png) ·
[Cyclist, Granada, CC BY-SA 4.0](images/clipped-context-v1/wide-3-comparison.png)

### Transfer across camera color responses

A separate 128-photo panel used two 512-pixel tiles with a 64-pixel
overlap on each scene. Saturation alone lowered Corpus mean recovery by
0.026 dB. The worst case lost 4.79 dB. Several large losses had both red
and blue white-balance gains well above green, so the other channels
could retain measurements long after green clipped. We used these 128
photos to choose the two-thirds-stop check. On them it gained 0.093 dB
for Corpus and 0.096 dB for V120 over native DINO.

We then froze the rule and tested **192 further source-disjoint photos**.
The two-tile canvases measure 960×512 or 512×960, with the same native
resolution and overlap as the GB10 quickstart. Source IDs come from the
test split and exclude the training manifest, fixed photos, 12 wide
sentinels and all 128 development images. The recipe assigns each photo
a new color matrix, white balance and CFA, applies fourfold exposure and
draws fresh noise. Both arms pass through the auto-scaled RGB16 rounding
and decoding arithmetic. We score the full canvas inside an eight-pixel
border and a 16-pixel band at the center of the overlap.

| 192-photo mean change vs native DINO | V120 | Corpus 100k |
| --- | ---: | ---: |
| Recovery at −2 EV, whole canvas | +0.07174 dB | +0.01407 dB |
| 95% paired photo-bootstrap interval | −0.00440 to +0.13577 | −0.05598 to +0.07673 |
| Recovery at −2 EV, center of overlap | +0.08979 dB | +0.03174 dB |
| Standard highlight target, nominal display | −0.03302 dB | −0.07216 dB |

273/384 tiles qualified. Corpus improved on 90 photos and regressed on
50. On the Assisi photo its largest gain was 1.40 dB. A pink cast in
the sky remains visible against blue GT. Its worst loss was 2.81 dB on
the stork photo, where the sky goes from a muted blue toward purple.
The boards show the 160×160 region with the largest local change of
the corresponding sign. [Assisi, Berthold Werner, public domain](images/clipped-context-v1/transfer-gain-comparison.png) ·
[Stork, Bernard Gagnon, CC BY-SA 4.0](images/clipped-context-v1/transfer-loss-comparison.png) ·
[Exact ROI and source](results/clipped-context-v1/outliers.json) ·
[Paired measurements and intervals](results/clipped-context-v1/summary.json)

## Standing GFX scenes

Both checkpoints produced identical floating outputs under the ordinary and
routed settings on all four standing DSCF3879 contexts and both DSCF3842
mesh ROIs under both established noise profiles. None of those tiles
qualified. The sky is smooth, the coarse fence is continuous and foliage
is soft. Some diagonal strands reappear under the transferred mesh profile,
but many crossings remain missing. The ISO100 AHD captures have different
aperture, exposure and subject motion. The mesh boards include both camera
JPEGs. [Sky](images/clipped-context-v1/corpus-main-overcast-sky.png) ·
[Building](images/clipped-context-v1/corpus-main-building-detail.png) ·
[Foliage](images/clipped-context-v1/corpus-main-foliage.png) ·
[Coarse fence](images/clipped-context-v1/corpus-main-chain-link-fence.png) ·
[Nominal left](images/clipped-context-v1/corpus-mesh-nominal-fine-green-mesh-left.png) ·
[Nominal right](images/clipped-context-v1/corpus-mesh-nominal-fine-green-mesh-right.png) ·
[Transferred left](images/clipped-context-v1/corpus-mesh-profile3879-fine-green-mesh-left.png) ·
[Transferred right](images/clipped-context-v1/corpus-mesh-profile3879-fine-green-mesh-right.png)

One of the 520 full-frame DSCF3842 tiles did qualify. It contains a bright
blue and white sign. In a native crop of that tile the two Corpus outputs
have similar lettering and soft edges. This view has no clean reference.
[Sign at −2 EV](images/clipped-context-v1/corpus-real-clipped.png) ·
[Selection and settings](results/clipped-context-v1/bright-real.json)

## CUDA timings

A profile on four native 512-pixel DSCF3879 tiles placed roughly 138 ms of
a 189 ms FP16 forward in the RGB trunk and 33 ms in the DINO pyramid.
In a separate precision check on those bright tiles, running only the
decoder in FP32 lowered near-white RMS difference from 8.52 to 7.66 DN16
against an IEEE FP32 forward. Those values use unrounded camera RGB. The
existing highlight precision guard still runs the entire selected tile in
FP32. [Full-frame guard comparison](v120-guarded-precision.md)

The fused inverse keeps the FP64 table search, linear interpolation,
high-count tail and final float32 cast in one Triton kernel. On V120,
all 408,944,640 floating output values matched the ordinary path on the
520 overlapping tiles of the 102 MP DSCF3879 frame. Alternating the order
on each group of four, forward time summed to **24.73 s versus 25.24 s**,
a **2.03% reduction**. The paired batch-bootstrap interval is 1.81–2.24%.
One fresh CLI restore with both options took 26.85 s through blending and
produced a byte-identical headroom TIFF. Zero tiles triggered the context
bypass on that frame. [Timing and export receipts](results/clipped-context-v1/publication.json)

On the 12 overexposed 1152-pixel contexts, the Corpus bypass cut warmed
restoration from **5.49 to 4.65 s (15.3%)**, using the faster inverse in
both arms. Each source ran twice per arm, reversing order within the
scene. The estimate uses the second run of each arm per source and
includes Bayer packing, transfers and tile blending. The paired
photo-bootstrap interval is 11.1–19.0%.
It excludes export. [Paired measurements](results/clipped-context-v1/summary.json)
