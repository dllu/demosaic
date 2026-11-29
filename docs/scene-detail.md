# Recovering faint cab mesh and smoothing flat fields with Corpus 100k

Use `demosaic infer --scene-detail` on a dark, noisy Bayer frame when the ordinary Corpus 100k restore loses repeating wires or leaves broad patches on a smooth surface. Both diagonal families emerge on the right of the red cab. The sky above the platform stays smooth, and an independent test with exact targets shows less shading error on walls. The left cab remains mottled above the rail, a small cyan point persists and several crossings remain indistinct. Keep the ordinary model for general restoration. [Right cab at native resolution](images/scene-detail-v2/mesh-nominal-fine-green-mesh-right.png) · [Platform sky](images/scene-detail-v2/main-overcast-sky.png)

For faster TIFFs, the optional mixed-precision spatially adaptive profile takes 8.23–8.53 s median on three 102 MP RAWs. It softens photographic texture and can obscure the rail. [Fast export timing and direct native comparisons](fast-scene-102.md)

## What the surrounding RAW contributes

Both outputs start with the same Corpus 100k EMA, SHA256 `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. Its DINO preview and neural restoration retain their native 512-pixel tile context. The new inference step reads the full Bayer array in sensor coordinates. It explicitly distinguishes two kinds of structure.

- **Smooth shading.** Fit an affine intensity field to each of the four physical Bayer phases over overlapping 256, 512 and 1024-pixel windows. Reject a window when its residuals exceed the shot/read noise model at any of three spatial scales. Replace the neural low frequencies in accepted windows and retain its fine band. Overlap tapers keep each estimate local to its supporting samples.
- **Crossing wires.** In each complete 160-pixel cell, test both diagonal directions. The local fit uses four neighboring windows and separate green sites. A second estimator measures the frequency, phase and contrast of two weak periodic signals across a 512-pixel field, excluding the query cell and a 20-pixel collar from its phase votes. It requires phase agreement around the cell and signed contrast on both local green lattices. It adds only contrast the parent lacks. A taper fades corrections near cell edges. Perspective changes, occlusions and nonperiodic detail limit this approach.

An earlier experiment chose the input exposure from distant measurements with a relative-error objective. Its dark-photo mean lost 0.0042 dB. The spatial measurements gave a much larger benefit on surfaces and wires. We evaluated log luminance in stops to test the perceived shadow cost. No neural fine-tuning or stop-loss training was performed in this study. [Exposure experiment, stop errors and corpus subject audit](corpus-scene-exposure.md)

## Locked confirmation with exact targets

After selecting the minimum flat-field size, we fixed the method and sampled 32 additional held-out Commons sources. Each source supplies a 768×768 canvas and a noise/camera recipe for one photo, one sloped wall, one gently varying cloud and one two-direction mesh. The mesh has a disk where only the weak direction ends and a rail masking both directions. Photos receive −3 EV and display ×8. The three fixtures receive −2 EV and display ×4. Every comparison uses the identical synthetic Bayer observation and camera transform, nominal ISO6400 shot/read 0.00128/0.0000065536, and the same 160×160 ROI. Scores exclude the outer 16 pixels.

| 32 cases per row | Corpus sRGB PSNR | Scene detail | Paired difference, 95% interval | Absolute luma error in stops, Corpus → scene detail |
| --- | ---: | ---: | ---: | ---: |
| Underexposed photographs | 31.4101 dB | 31.4088 dB | −0.0012 [−0.0037, +0.0001] | 0.15601 → 0.15615 |
| Sloped walls | 59.5548 dB | 66.7285 dB | +7.1738 [+6.5370, +7.8306] | 0.00517 → 0.00209 |
| Gently varying clouds | 52.5801 dB | 53.4324 dB | +0.8523 [+0.5565, +1.1947] | 0.01793 → 0.01742 |
| Mesh with gaps and an occluding rail | 44.4440 dB | 46.2011 dB | +1.7570 [+1.6584, +1.8505] | 0.04555 → 0.03219 |

Intervals resample paired cases 10,000 times, seed 42. Stop error uses white-balanced, matrix-transformed scene luminance with a 1/4096 floor. RMS of the 16×16 mean wall error fell from 0.00525 to 0.00155 stops. All 32 wall and mesh cases gained PSNR. Cloud improved on 28/32, with one loss of 1.16 dB. Of the 32 natural-photo scores, 26 tied at the recorded precision and the largest loss was 0.037 dB. [Per-case recipes, sources, scores and timing](results/scene-detail-v2/scores.json)

The fit recovered **27.04% of the weak wire’s true contrast**, up from **0.56%**. On intact wires the mean absolute weak-amplitude error fell from 28.37 to 20.81 linear 16-bit codes. Inside true gaps it rose from **0.19 to 2.17 codes**. The restored mesh still has softer crossings and a less distinct rail than the exact target. This false continuation is the principal reason to leave the option off by default.

For a future stop-based training loss, the choice of spatial scale matters. On the same mesh predictions, mean absolute pixel error fell from 0.04555 to 0.03219 stops while RMS error in the 16×16 block means rose from 0.01719 to 0.01739 stops. A matched fine-tune could add a loss on block-mean log luminance alongside the linear RGB loss and compare intact-wire and gap errors separately. The wall results support measuring that loss. The mesh results show why it alone cannot select a detail model.

### Native exact-target triplets

The wall and mesh below both use fixture 96, GRBG, ROI [286,295,160,160] within the 768-pixel canvas, at display ×4. The order is noisy Malvar, Corpus 100k with scene detail, exact clean camera target. Each panel preserves the original pixels. [Matched wall with plain Corpus](images/scene-detail-v2/wall-0.png) · [Matched gapped mesh with plain Corpus](images/scene-detail-v2/mesh-0.png)

![Sloped wall, noisy, restored and exact target](images/scene-detail-v2/wall-0-triplet.png)

![Interrupted mesh, noisy, restored and exact target](images/scene-detail-v2/mesh-0-triplet.png)

Two corresponding underexposed photographs show the loss of fine roof ornament and lettering shared by both restores. Their native ROIs begin at [286,295] and [299,314] within canvases starting at [246,88] and [250,78] in the cached images. Both display at ×8. Images adapted from Nikolai Bulykin and Friedrich Haag under CC BY-SA 4.0. [Almaty native comparison](images/scene-detail-v2/photo-0.png) · [Almaty original](https://commons.wikimedia.org/wiki/File:Алматы,_парк_28_панфиловцев_сверху_(2).jpg) · [Handorf native comparison](images/scene-detail-v2/photo-1.png) · [Handorf original](https://commons.wikimedia.org/wiki/File:Handorf_B%C3%A4ckerstra%C3%9Fe_10_003_2021_06_20.jpg)

## Standing GFX100S review

**Platform.** DSCF3879 ISO6400, nominal shot/read 0.00128/6.5536e−6, display ×4 throughout. The overcast patch has a more even gray field. After blurring green with a four-pixel Gaussian and subtracting its best-fitting plane, its RMS fell from 3.96 to 0.80 linear 16-bit codes. This measures residual shading on this sky. The building crop is identical to Corpus, including the dark horizontal wires. Foliage retains recognizable leaf shapes with soft interiors. The coarse fence retains its diamonds and a bright speck near the bottom. DSCF3880 ISO100 f/5.6 is an independent AHD reference. [Sky](images/scene-detail-v2/main-overcast-sky.png) · [Building](images/scene-detail-v2/main-building-detail.png) · [Foliage](images/scene-detail-v2/main-foliage.png) · [Coarse fence](images/scene-detail-v2/main-chain-link-fence.png)

**Fine green cab mesh.** DSCF3842 ISO6400, 1/300 s, f/1.7. Native 160×160 left and right ROIs start at [806,6489] and [1026,6449]. All RAW panels share the standing ×16 rendering. The nominal prior and the transferred DSCF3879 prior (shot/read 0.00146358/1.07157e−6) give the same visual ordering. More opposing strands appear on the right, especially below the rail. Some intervals look too regular and the contrast fades in and out. On the left the vertical post is preserved and more of the lower fence appears, while structure above the horizontal bar remains weak. The gain in these four cab views comes from the four-neighbor local fit. The longer-range phase estimator activated in zero of their cells and in at least two cells on each of the 32 synthetic mesh crops. Both camera JPEGs retain their own rendering. DSCF3835 ISO100 f/5.6 used a 2.5 s exposure 46 seconds earlier. Aperture, motion and exposure limit both real reference pairs to visual comparison. [Nominal left](images/scene-detail-v2/mesh-nominal-fine-green-mesh-left.png) · [Nominal right](images/scene-detail-v2/mesh-nominal-fine-green-mesh-right.png) · [Transferred left](images/scene-detail-v2/mesh-profile3879-fine-green-mesh-left.png) · [Transferred right](images/scene-detail-v2/mesh-profile3879-fine-green-mesh-right.png)

![Native right cab under the nominal prior, including both camera JPEGs](images/scene-detail-v2/mesh-nominal-fine-green-mesh-right.png)

**Three other cameras.** Re-rendering the six established private evaluation ROIs gave identical camera RGB in both Sony a7R II window crops and both GFX50R concrete crops. The narrow joint and surface grain survive. The Leica Q2’s soft, dark rock contours change little (0.68 and 0.36 codes RGB RMS). These independent captures have no clean reference. [Native camera boards and source bindings](results/scene-detail-v2/publication.json) · [Earlier cross-camera gallery](cross-camera-qualitative.md)

| Camera | Upper left native crop | Lower right native crop |
| --- | --- | --- |
| Leica Q2 | [Rock surface](images/scene-detail-v2/q2-upper-left.png) | [Rock contours](images/scene-detail-v2/q2-lower-right.png) |
| Sony a7R II | [Light fuselage](images/scene-detail-v2/a7rii-upper-left.png) | [Windows and wing](images/scene-detail-v2/a7rii-lower-right.png) |
| GFX50R | [Concrete joint](images/scene-detail-v2/gfx50r-upper-left.png) | [Concrete surface](images/scene-detail-v2/gfx50r-lower-right.png) |

## Run and verify

Install the evaluation extra for SciPy. The command below reproduces the nominal full-frame configuration with cached TensorRT engines on the GB10. Omit the cache argument to use eager inference. The TIFF contains linear camera RGB at unit headroom. The ×16 exposure belongs to the review rendering.

```bash
source scripts/env.sh
uv sync --extra eval
raw=$(jq -r '.sources.noisy.path' configs/gfx-green-mesh-20231231.json)
uv run --extra eval demosaic infer /mnt/external/demosaic/models/corpus-100k.pt "$raw" \
  /mnt/external/demosaic/output/cab-scene-detail.tif \
  --scene-detail --tile 512 --overlap 64 --batch-size 4 --precision float16 \
  --fused-vst --tensorrt-cache .cache/v120-trt-v1/plans --shot .00128 --read .0000065536
```

Add `--roi 1026 6449 160 160` to export the right mesh with the original sensor grid. Its 76,800 linear RGB16 samples matched the same rectangle in the full export exactly. Both nominal review crops were also checked against the full TIFF. The 101.996 MP export with the shipped kernels and cached plans took **43.87 s end to end**, including 15.88 s tiled neural restoration and 25.72 s scene detail. A replay concurrent with tests took 55.48 s. Both reproduced the original 44.97 s working-tree export byte for byte, across all 305,987,556 RGB16 samples. The added stage uses CPU Bayer fits and requires no additional checkpoint. [Shipped-kernel timing and full-file equality](results/scene-detail-v2/committed-runtime.json) · [Original full-frame sidecar](results/scene-detail-v2/full-cli.json) · [CLI crop equality](results/scene-detail-v2/cli-roi.json) · [GFX source hashes and full TIFF identity](results/scene-detail-v2/gfx.json)

Training budget for these experiments was zero. The fixed full427 and known/unseen-camera PSNR points belong to plain Corpus 100k. The optional stage has the scoped exact-target and real-capture evaluations above. The chart now marks plain Corpus 100k as the working reference. [PSNR history](performance-history.md) · [Model training and broad panels](full-corpus-long100k.md) · [Development experiments and their native comparisons](scene-detail-development.md)

On the original cached inputs and TensorRT runtime, run `scripts/review_scene_detail_grid.py` with the Python interpreter and `photos`, `cameras` or `gfx`. For the latter, pass `--full-tiff /mnt/external/demosaic/scene-detail-check-20261129/cab-final.tif` to repeat the two full-frame equality checks. The replay writes to `.cache/scene-detail-review-v2/`. [Evaluation driver](../scripts/review_scene_detail_grid.py)
