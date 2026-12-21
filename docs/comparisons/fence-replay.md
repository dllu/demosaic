# Two fences at Ochanomizu

This replay covers Fast, Quality and earlier checkpoints. [Both Unified models, Direct CA and Spectral CA](unified-stage2/README.md#ochanomizu) now share the same registered crops, with [updated exact-target comparisons](unified-stage2/README.md#exact-targets).

Fast and Quality both resolve the diamond pattern on the platform fence where RawNIND produces rows of beads. The much fainter green mesh beside the cab gives a different result. At the default noise estimate Fast smooths away nearly all of it. Quality and RawNIND retain fragments, especially on the right side of the cab. The two photographs came from the same GFX100S at ISO 6400, six minutes apart.

![Platform chain-link fence and right cab mesh with darktable, RawNIND, Fast, Quality and independent ISO 100 references](ochanomizu-fences.png)

Each cell contains 160×160 native pixels. All methods within a row use the same sensor coordinates, as-shot white balance, color matrix, exposure lift and sRGB transfer curve. After black subtraction, median green sensor levels were 1.58% of saturation on the platform and 0.52% / 0.61% on the left / right cab. The +4 EV lift makes the weak cab signal easier to inspect. It also makes residual noise more conspicuous. [Machine-readable measurements, coordinates and SHA256 hashes](fence-replay.json)

| Capture by Daniel Lawrence Lu | Visible sensor origin (x, y) | Display | Independent reference |
| --- | --- | --- | --- |
| Platform, DSCF3879, f/1.7, 1/240 s | (2240, 6000) | +2 EV | DSCF3880, ISO 100, f/5.6, 3 s, (2241, 6000) |
| Cab left, DSCF3842, f/1.7, 1/300 s | (806, 6489) | +4 EV | DSCF3835, ISO 100, f/5.6, 2.5 s, (805, 6489) |
| Cab right, same exposure | (1026, 6449) | +4 EV | Same reference, (1025, 6449) |

The references differ in aperture, exposure time and subject motion. They show the fence geometry but cannot give a pixelwise quality score. The corresponding camera JPEGs and both cab regions are available in the [cab comparison](README.md) and [capture record](../gfx-green-mesh.md#capture-and-protocol).

## What the earlier checkpoints recover

![RawNIND, V37, V112, Fast, Quality and ISO 100 on the platform, left cab and right cab](fence-checkpoints.png)

On the platform, V37 and V112 trace thinner, more continuous wires than Fast. Fast preserves the diamonds, with uneven strands and a mottled background. Quality traces both directions clearly. On the right cab mesh, V37 mostly retains the diagonal rail. V112 and Quality retain more surrounding texture. Even the strongest-looking RawNIND patches lack many intersections visible in the longer exposure. The two green Bayer planes of DSCF3842 have independently measurable peaks at the diagonal wire frequencies, so the noisy RAW itself contains some of the missing structure. [Green-plane measurements](../green-phase-spectrum.md)

The original V37 board used RawNIND's half-resolution network. This comparison uses the stronger pre-upsampled weights on **both** fences, with the original input-only CFA-channel gains. The original bark and fur comparison already used those stronger weights. For the platform, RawNIND, V37 and V112 are full-frame outputs. On the cab, RawNIND and V112 use their archived 768×768 contexts. The cab V112 float output reproduced its original +2 EV crop exactly before rendering at +4 EV. The replay of V37 on the platform matched every displayed channel in its original crop. [Original half-resolution RawNIND crop](../images/packed-gfx-full-rawnind-channel-chain-link-fence.png) · [Original V37 crop](../images/packed-gfx-full-v37-chain-link-fence.png) · [Stronger full-frame RawNIND](../rawnind-fullframe.md)

V112 took **31.82 s** to export the full 101.996 MP cab frame with Quality’s mixed-precision settings on the GB10. The timed restoration step took 28.17 s. Fast took 9.27 s end to end and Quality took 34.20 s. Each ran once in a fresh process with cached weights, automatic noise conditioning and one linear 16-bit TIFF output. Fast used cached TensorRT engines. Its TIFF and Quality’s matched their prior exports byte for byte. The older V112 platform measurement of 167.51 s timed FP32 restoration alone. [Matched timing and output hashes](v112-timing.json) · [Earlier FP32 timing](../results/v112-fullframe-review-v1.json)

## What changes the cab mesh

**Noise conditioning makes a visible difference.** The cab RAF lacks enough brightness range for a reliable two-parameter fit. Automatic inference therefore uses the generic ISO 6400 coefficients. Keeping the pixels and weights fixed and substituting the platform estimate brings back diagonal traces, especially on the right. Some also look mottled. Both modes still lose many crossings. The platform estimate fits the cab's observed flat-patch variances more closely, although dedicated calibration would be needed to establish the camera's true noise law. RawNIND has no explicit shot/read input. [Input-only fit evidence](../gfx-green-mesh.md#fixed-nearby-capture-profile)

![Left and right cab mesh with only the noise coefficients varied for each release mode](cab-noise-profiles.png)

| Profile | Shot coefficient | Read variance |
| --- | ---: | ---: |
| Cab automatic, nominal ISO 6400 | 0.00128 | 6.5536e−6 |
| Measured on nearby platform frame | 0.0014635775921166604 | 1.0715704128646712e−6 |

**Most of Fast's loss is already visible before its final filters.** Disabling grain suppression changes the right cab crop by 0.75 of one 8-bit display level on average and still leaves the mesh mostly smooth. Switching off the flat-field correction alone with grain suppression disabled changes zero displayed pixels in all three crops. Running Fast's weights with Quality's 512-pixel tiles, PyTorch engine and both filters off still misses most cab crossings. Quality's weights preserve more diagonal texture with those same settings. This comparison isolates a difference between the trained models. Block count, retained weights and retraining all differ. [Model configurations and training records](../current-model.md)

![Fast weights with Quality's tile policy, Fast filter controls, released Fast and Quality, and the ISO 100 references](fence-filters.png)

### Reproducing the camera comparison

The public GPU wheel and release checkpoints produced the new model outputs on an NVIDIA GB10. Region inference uses the full sensor tile grid. Each public CLI platform TIFF matched all 76,800 quantized RGB values from its replay. The cab panels in the overview come from the released full-frame 16-bit TIFFs. Re-rendering fresh floating-point regions agreed to within one 8-bit display level in every channel. Fast uses 1472/16 tiles/overlap and Quality uses 512/64. [Release files](https://github.com/dllu/demosaic/releases/tag/models-1) · [Export hashes](provenance.json)

With the two noisy RAFs cached as specified in the scene configurations, these commands reproduce the central model comparisons. The explicit platform profile matches the original V37 evaluation. The second export uses the cab's automatic fallback. The third changes only the noise coefficients. Apply the row's display lift in linear camera space before conversion to sRGB.

```sh
platform=$(jq -r .noisy configs/gfx-qualitative-20231231.json)
cab=$(jq -r .sources.noisy.path configs/gfx-green-mesh-20231231.json)
for mode in fast quality; do
  .venv/bin/demosaic infer "$platform" "platform-$mode.tif" --mode "$mode" \
    --roi 2240 6000 160 160 --shot 0.0014635775921166604 --read 1.0715704128646712e-6
  .venv/bin/demosaic infer "$cab" "cab-$mode.tif" --mode "$mode" --roi 1026 6449 160 160
  .venv/bin/demosaic infer "$cab" "cab-nearby-$mode.tif" --mode "$mode" \
    --roi 1026 6449 160 160 --shot 0.0014635775921166604 --read 1.0715704128646712e-6
done
```

Darktable processed each full RAF with the same AMaZE and camera-profiled wavelet settings. All 25,600 demosaic-input Bayer samples in the platform crop matched the normalized LibRaw samples after white balance at the active-area offset (−8, −5). The board uses the post-denoising camera RGB with the common display transform. [XMP and darktable export procedure](README.md#rebuilding-the-board) · [Platform registration](../../configs/gfx-qualitative-20231231.json) · [Cab registration](../../configs/gfx-green-mesh-20231231.json)

## Bark and fur with exact targets

![Fast and Quality release policies compared with RawNIND on the original bark and fur inputs](bark-fur.png)

Both public modes preserve bark fissures and strands of fur that the stronger RawNIND network blurs. On these two crops the historical V112 result sits just above Fast and just below Quality. Bark shows the largest separation. RawNIND smooths the bark enough that its crop scores below the noisy Malvar interpolation. All three project models still smooth some hairs.

| Displayed 160×160 crop, sRGB PSNR (dB) | Noisy Malvar | RawNIND pre-upsampled | V112 | Fast | Quality |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coffee-tree bark | 23.58 | 21.08 | 30.01 | 29.90 | 30.06 |
| Raccoon fur | 26.03 | 30.03 | 33.89 | 33.65 | 33.94 |

These are scores for the displayed 8-bit RGB pixels against their exact targets. Every method uses the archived noisy RGGB observation, camera matrix and white balance. Simulated ISO 12800 uses shot 0.00256 and read variance 2.62144e−5. Each center crop starts at (48, 48) in the 256×256 test image, at display gain ×1. The public modes extend the final Bayer cell to their minimum tile size. A second replay gave both project checkpoints the original 256×256 FP32 context with no deployment filters. All four of their scores were within 0.03 dB of the public policies. [Matched 256-pixel board including V112](bark-fur-checkpoints.png) · [Original V112 versus RawNIND image](../images/current-detail-reference/high-noise-bark-fur.png) · [Unrounded scores and hashes](fence-replay.json)

The source photos were averaged in linear light, cropped, mosaiced, noised and display-rendered. Both belong to the validation split. The bark derivative retains CC BY-SA 2.5 and the fur derivative retains CC BY 3.0. [Original crop, noise and checkpoint records](../images/current-detail-reference/native-manifest.json)

- *Kentucky Coffee-tree Gymnocladus dioicus 3264px* © 2007 Derek Ramsey (Ram-Man). [Photograph](https://commons.wikimedia.org/wiki/File:Kentucky_Coffee-tree_Gymnocladus_dioicus_3264px.jpg) · [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/)
- *Racoon clinging to a tree* by Korall. [Photograph](https://commons.wikimedia.org/wiki/File:Racoon_clinging_to_a_tree.JPG) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
