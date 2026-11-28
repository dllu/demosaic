# Preserving V120 highlights in a 16-bit linear TIFF

For white highlights with a cast in a negative exposure edit, the separate [neutral highlights option](neutral-highlights.md) reaches 26.54 dB on the fixed Corpus 100k two-stop panel with full DINO.

V120 estimates some camera-channel intensities above sensor white. The
ordinary linear TIFF clips these at 1. On the fixed 427 photographs exposed
two stops brighter, reserving two stops in the TIFF raises mean sRGB PSNR
from **21.38 to 25.13 dB** when the exposure is brought back down. The
unquantized V120 predictions score 25.13 dB on the same comparison.

Use `demosaic infer ... --linear-headroom auto` for a TIFF that fits the
positive prediction range, or `--linear-headroom 4` to use the same two stops
for a series of images. Auto chooses the larger of 1 and the largest
camera-channel value across the final frame. A reader must multiply decoded
linear RGB by the recorded scale before applying exposure, white balance
and the color matrix. A viewer that ignores the scale shows a darker image.
The default scale of 1 retains the finest spacing for ordinary in-range
images. The separate sRGB preview uses the floating prediction.

## How the targets differ

The synthetic sensor observes four times the original scene intensity,
with camera spectral mixing, Bayer sampling, shot/read noise and ADC
clipping. The standard benchmark bounds each exposed linear-sRGB component
at reference white before transforming it back to camera RGB. That target
answers how the photograph should look at the increased exposure. Darkening
it afterwards cannot recover texture or color already clipped by that step.

Here we also have the original clean RGB *before* that clipping. To test
exposure recovery, we decode camera-linear RGB16, apply its scale, lower
exposure to ×0.25 and render against the original clean photograph. That
target contains the original petal and fabric colors. Neither target is
passed to inference or used to select the export scale.

## Paired export measurements

All policies reuse the same frozen V120 Small EMA, SHA256
`a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`.
Each column averages four Bayer patterns per photograph and then 427
photographs. Each context is 256×256, with an eight-pixel scoring border.
The table uses archived IEEE FP32 predictions and evaluates the writer's
clip, scale and round-to-even arithmetic. The two native comparisons below
also pass through actual TIFF files and verify every decoded integer code.

| V120 output | Overexposed then −2 EV, original clean GT | Overexposed at nominal display, bounded GT | ISO12800 at ordinary exposure |
| --- | ---: | ---: | ---: |
| Floating prediction | 25.12603 | 34.82164 | 33.84220 |
| RGB16, scale 1 | 21.37825 | 32.63914 | 33.84233 |
| RGB16, scale 2 | 25.12040 | 34.82608 | 33.84204 |
| RGB16, scale 4 | 25.12602 | 34.82156 | 33.84193 |
| RGB16, auto | 25.12603 | 34.82163 | 33.84206 |

Automatic scaling improves the exposure-recovery score on 426 of 427 photos
and ties on the other. The median gain is 3.43 dB. The camera-linear code
spacing increases from 1/65535 to 4/65535 at scale 4. At ISO12800 the mean
cost of reserving these two stops is 0.00040 dB. This comparison covers two
of the seven fixed photo conditions. The historical full427 chart measures
floating network predictions across all seven.

A fresh CUDA FP16 pass on all 3,416 observations gives the same conclusion for
the quickstart precision. On the overexposed photos, exposure recovery scores
21.37826 dB at scale 1 and 25.12659 dB with auto. At ordinary ISO12800 the
auto mean is 0.00026 dB lower. [FP16 scores](results/v120-linear-headroom-v1/fp16.json)

A separate trial estimates clipped channels using color ratios from adjacent
unsaturated Bayer cells. The fit uses 17×17 packed windows, weights each
guide by its local goodness of fit, and applies the correction near clipping.
At scale 4 this changes the mean exposure-recovery score by −0.00398 dB
and the standard highlight score by −0.02722 dB. The implemented export
therefore preserves the neural estimate. [Scores and paired observations](results/v120-linear-headroom-v1/publication.json)

## Native comparisons against the pre-clipping target

Both boards use the RGGB observation, shot/read 0.00008/2.56e-8, scene
exposure ×4, display exposure ×0.25 and native ROI [48,48,160,160].
The triplets show noisy Malvar, the V120 scale-4 TIFF, and exact GT from
the original clean photograph. The larger boards also show the scale-1
TIFF and the reference-white target under the identical display transform.
The manifest records camera calibration, clean source and index, checkpoint,
photographer, source license and PNG coordinates. [Provenance](images/v120-linear-headroom-v1/manifest.json)

**Dahlia ‘Moonfire’.** The scale-1 TIFF turns much of the petal a uniform
orange. Scale 4 retains the yellow gradient into the red center. Fine veins
and some variation toward the petal tips remain softer than the original.
The native context scores 17.92 → 29.52 dB. Dominicus Johannes Bergsma,
CC BY-SA 4.0. [All five panels](images/v120-linear-headroom-v1/dahlia-comparison.png)

![Noisy dahlia, V120 at scale 4, original clean GT](images/v120-linear-headroom-v1/dahlia-triplet.png)

**Saint François Xavier.** This photo has the median four-pattern gain.
At scale 1 the white robe has a pink cast. At scale 4 the warm highlights
return, though some folds and stitching remain indistinct. Its RGGB
context scores 24.86 → 28.25 dB. Joseph-Marie Vien, CC0 source.
[All five panels](images/v120-linear-headroom-v1/median-comparison.png)

![Noisy robe, V120 at scale 4, original clean GT](images/v120-linear-headroom-v1/median-triplet.png)

## Choosing a model for highlight editing

With auto headroom and matching FP32 inputs, **Corpus 100k is the better
choice on average for editing overexposed photos**. Its EMA SHA256 is
`87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`.
It scores 25.77576 dB against the original scene at −2 EV, a gain of
0.64973 dB over V120. It improves 415/427 four-pattern photo means with a
median gain of 0.509 dB and a worst loss of 2.299 dB. Its standard
reference-white highlight mean gains 0.30629 dB and its ordinary ISO12800
mean gains 0.08513 dB. [Paired results and crop provenance](images/v120-linear-headroom-v1/corpus-comparison.json) ·
[Corpus scores and checkpoint path](results/v120-linear-headroom-v1/corpus-fp32.json)

On the dahlia, Corpus 100k shifts more of the lower petal toward saturated
yellow and loses some shading toward the flower center. V120 scores 29.52 dB
versus 27.70 dB for Corpus 100k. On the robe the model differences are
subtle, and both soften the fine embroidery. Corpus 100k scores 28.47 dB
versus 28.25 dB for V120. Both comparisons use the coordinates, render and
conditioning above. [Dahlia comparison](images/v120-linear-headroom-v1/models-dahlia-comparison.png) ·
[Robe comparison](images/v120-linear-headroom-v1/models-median-comparison.png) ·
[Corpus dahlia triplet](images/v120-linear-headroom-v1/models-dahlia-triplet.png) ·
[Corpus robe triplet](images/v120-linear-headroom-v1/models-median-triplet.png)

A subsequent inference policy omits DINO on some broadly clipped tiles.
With the same Corpus 100k weights this raises the fixed two-stop recovery
mean to 25.93 dB. [Camera-dependent results and large native contexts](clipped-context.md)

The DNG exporter now supports the same headroom scale and preserves nominal
brightness in its darktable sidecar. [Edited DNG tests](dng-headroom.md)

## Full-frame and standing GFX checks

On cached DSCF3879 ISO6400, auto selects **2.717597** for V120 CUDA FP16,
with 512-pixel tiles, overlap 64, batch four and shot/read 0.00128/6.5536e-6.
There are 237,606 camera-channel values more than half an auto code above 1.
After decoding the scale, the blue sign retains brighter cyan strokes
at ×0.25. The independent ISO100 sign contains different LED detail. All
305,987,556 codes in the ordinary sRGB preview match the earlier V120 FP16
preview. [Blue sign](images/v120-linear-headroom-v1/blue-sign.png) ·
[Colored neon and independent ISO100](images/v120-linear-headroom-v1/colored-neon-sign.png) ·
[Platform boundary](images/v120-linear-headroom-v1/illuminated-platform-boundary.png) ·
[Frame audit](results/v120-linear-headroom-v1/frame.json)

The four established ×4 standing crops come from the actual 102 MP TIFFs.
Their sky is smooth, building wires and coarse fence stay connected, and
fine foliage remains soft. The DSCF3880 ISO100 AHD view is an independent
reference. [Sky](images/v120-linear-headroom-v1/main-overcast-sky.png) ·
[Building](images/v120-linear-headroom-v1/main-building-detail.png) ·
[Foliage](images/v120-linear-headroom-v1/main-foliage.png) ·
[Fence](images/v120-linear-headroom-v1/main-chain-link-fence.png)

For the 768-pixel DSCF3842 cab context, each writer uses the same FP16
restoration per noise profile. The two 160-pixel ROIs at ×16 retain the
same missing crossings and mottle. The transferred Haar profile shows more
diagonal structure than nominal ISO6400. The boards include both camera
JPEGs and the separate DSCF3835 ISO100 AHD reference. Aperture, exposure
time and motion differ between the captures. [Nominal left](images/v120-linear-headroom-v1/mesh-nominal-fine-green-mesh-left.png) ·
[Nominal right](images/v120-linear-headroom-v1/mesh-nominal-fine-green-mesh-right.png) ·
[Transferred left](images/v120-linear-headroom-v1/mesh-profile3879-fine-green-mesh-left.png) ·
[Transferred right](images/v120-linear-headroom-v1/mesh-profile3879-fine-green-mesh-right.png)
