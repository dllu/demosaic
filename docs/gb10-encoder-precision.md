# FP16 residual sums in the first DRUNet encoder stage

V120 Small and Corpus 100k can keep the first four hidden DRUNet residual sums in FP16 on the GB10. The sensor projection, original FP32 head and its skip to the output convolution still preserve native Bayer detail. All 28 residual blocks and the full DINO context run on every tile in this comparison. The option trades a small change in the reconstruction for throughput. The general recommendation remains V120 Small with the standard encoder precision.

Add `--trt-fp16-encoder` to an FP16 command using `--tensorrt-cache`. The option works with `infer`, `benchmark` and the editable DNG exporter. The DINO plan and standard trunk plan can be reused from an existing cache. The first optional run builds a separate trunk plan for the checkpoint, GPU, tile and batch profile. The sidecar records the precision and hashes of the evaluated plans. [TensorRT setup](v120-tensorrt.md#run-it)

This implements the existing eager hidden-autocast policy in the compiled trunk. Compatible checkpoints with `model.rgb_hidden_autocast` enabled select it automatically. V120 Small and Corpus 100k select it only with the flag. [Original eager implementation](rgb-hidden-autocast.md)

```bash
uv run demosaic infer /mnt/external/demosaic/models/v120-final20000.pt photo.raf \
  /mnt/external/demosaic/output/photo.tif --tile 1152 --overlap 64 --batch-size 1 \
  --shot 0.00128 --read 0.0000065536 --linear-headroom auto \
  --precision float16 --fused-vst --tensorrt-cache .cache/tensorrt --trt-fp16-encoder
```

## Full-frame speed

The later [compact Bayer input comparison](gb10-bayer-inputs.md#full-frame-speed) measures faster restoration with these same engine plans and reproduces their tested RGB16 output.

The cached ISO6400 DSCF3879 input is 11,662 × 8,746 pixels. Each pair processes every batch twice, alternating the order on consecutive batches. The wall-clock tile loop includes packing, neural inference, readback and FP32 accumulation. CUDA events separately measure trunk and complete forward time. Every paired accumulator reproduced its corresponding independently written auto-headroom RGB16 TIFF. Intervals resample five-batch blocks from this frame.

| Checkpoint | Tile / batch | Trunk, standard → optional | Paired tile loop | Loop reduction (95% interval) | Standalone restoration | End to end with linear TIFF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V120 Small | 512 / 4 | 9.97 → 10.28 s | 15.99 → 16.31 s | -2.0% (-2.5%–-1.4%) | 16.98 → 17.71 s | 19.51 → 20.22 s |
| V120 Small | 1152 / 1 | 8.22 → 7.75 s | 12.60 → 12.11 s | 3.9% (3.6%–4.1%) | 13.83 → 13.40 s | 16.34 → 15.74 s |
| Corpus 100k | 512 / 4 | 9.96 → 9.66 s | 15.80 → 15.48 s | 2.0% (1.5%–2.6%) | 17.14 → 16.68 s | 19.66 → 19.29 s |
| Corpus 100k | 1152 / 1 | 8.64 → 8.02 s | 13.10 → 12.49 s | 4.7% (4.4%–5.0%) | 14.26 → 13.66 s | 16.83 → 16.20 s |

Standalone columns are single fresh processes with prebuilt plans and four PyTorch CPU threads. The end-to-end column includes RAW decoding, checkpoint loading and writing a 16-bit TIFF. The ten-second target remains open. [Per-batch measurements, engine identities and full-frame checks](results/encoder-precision-v1/evidence.tar.xz)

At 1152 pixels both production trunks reduced full-frame tile-loop time. At 512 pixels V120 took 2.0% longer and Corpus took 2.0% less time. Keep the standard encoder for the V120 512-pixel detail profile.

With 512-pixel tiles, the median of 24 V120 trunk calls was 77.36 ms for the standard encoder, 74.19 ms with only the last two residual sums in FP16, and 81.04 ms with all four in FP16. An independently built four-sum FP16 plan took 71.09 ms.

With 1152-pixel tiles, the median of 24 V120 trunk calls was 95.56 ms for the standard encoder, 92.60 ms with only the last two residual sums in FP16, and 90.04 ms with all four in FP16. An independently built four-sum FP16 plan took 88.88 ms.

The quality measurements use the production plans. [Layer profile, individual timings and repeat build](results/encoder-precision-v1/trunk-profile.json)

## Photo and camera quality

Both policies use the same EMA, FP16 convolutions and DINO plan. The fixed evaluation uses the canonical 3,162 source-bound batches. Photo scores average each of the 427 photos across its CFA orders and noise conditions before taking the overall mean. Known/unseen are the 72/90 reference-masked camera measurements. Highlight recovery compares the rendered two-stop pullback with the original pre-clipping scene.

| Fixed panel | V120 Small, standard → optional (dB) | Change | Corpus 100k, standard → optional (dB) | Change |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 37.04002 → 37.04000 | -0.00002 | 37.24729 → 37.24728 | -0.00001 |
| ADC only | 37.91793 → 37.91787 | -0.00006 | 38.38042 → 38.38035 | -0.00007 |
| ISO12800 | 33.84213 → 33.84213 | +0.00000 | 33.92728 → 33.92727 | -0.00001 |
| Highlights, nominal display | 34.82142 → 34.82130 | -0.00013 | 35.12765 → 35.12754 | -0.00012 |
| Highlights, −2 EV | 25.12629 → 25.12616 | -0.00013 | 25.77506 → 25.77370 | -0.00136 |
| Known measured CFA | 54.31309 → 54.31291 | -0.00018 | 54.33715 → 54.33722 | +0.00008 |
| Unseen measured CFA | 54.00810 → 54.00808 | -0.00002 | 53.97837 → 53.97835 | -0.00002 |

A second test uses 64 held-out Commons photos on native 1600 × 1152 canvases, or their portrait orientation, with a distinct CFA, camera response and white balance per source. A separate 12-photo set uses 1152 × 1152 canvases from the 4×-binned cache. Each comparison uses the same noise draw, automatic 16-bit headroom, and eight-pixel scoring inset. In the 16-photo V120 development set the two-stop mean moved −0.00352 dB with all four sums in FP16 and −0.00326 dB with only the last two. The table gives changes in dB with four FP16 sums. [Corpus and measurement definitions](gb10-tile-geometry.md#photo-quality)

| Panel | Model | ADC only | ISO100 | ISO6400 | Two-stop recovery |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 photos | V120 Small | -0.00044 | +0.00012 | -0.00010 | -0.00165 |
| 64 photos | Corpus 100k | -0.00052 | +0.00066 | +0.00031 | -0.00364 |
| 12 photos | V120 Small | +0.00261 | -0.01005 | -0.00016 | -0.00276 |
| 12 photos | Corpus 100k | +0.00034 | -0.04394 | +0.00012 | +0.00118 |

Compared with the 512-pixel standard-precision quickstart on the same 64 photos, the 1152-pixel FP16 encoder changed two-stop recovery by +0.178 dB for V120 Small. Its ISO100 and ISO6400 changes were -0.018 and -0.0051 dB.

Compared with the 512-pixel standard-precision quickstart on the same 64 photos, the 1152-pixel FP16 encoder changed two-stop recovery by +0.176 dB for Corpus 100k. Its ISO100 and ISO6400 changes were -0.031 and -0.0002 dB.

V120 Small’s per-photo two-stop changes on the 64 larger canvases ranged from -0.0438 to +0.0384 dB. With the optional neutral-highlight edit active in both policies the mean change was -0.00051 dB. With ADC detail active on the zero-noise inputs it was -0.00020 dB. Using each measured camera’s full-frame 1152-pixel grid, known and unseen means changed by +0.00014 and -0.00013 dB.

Corpus 100k’s per-photo two-stop changes on the 64 larger canvases ranged from -0.0321 to +0.0208 dB. With the optional neutral-highlight edit active in both policies the mean change was -0.00056 dB. With ADC detail active on the zero-noise inputs it was -0.00031 dB. Using each measured camera’s full-frame 1152-pixel grid, known and unseen means changed by -0.00028 and -0.00007 dB.

Full-grid camera scores cover the same ROIs, masks and noise coefficients as the fixed measurements, with the surrounding RAW context included. The [score receipt](results/encoder-precision-v1/scores.json) includes individual conditions, absolute means, bootstrap intervals on photographs and per-scene camera means. This is a precision option on two existing checkpoints. The [training endpoint history](performance-history.md) retains its established inference policy.

## Native exact-reference comparisons

Both checkpoints use their original EMA weights. V120 Small SHA256 is `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb` and Corpus 100k is `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The triplets show noisy Malvar, the optional encoder’s decoded 16-bit restoration, and exact clean GT. Each panel uses the same unscaled 160 × 160 ROI and camera-to-display transform. [All ROIs, conditioning, exposure, source attribution and image hashes](results/encoder-precision-v1/native.json)

This near-median ISO6400 example reuses the shoreline from the tile study. Ελαφονήσι 1294.jpg by C messier, CC BY-SA 4.0. Native ROI [720, 496, 160, 160] inside binned source canvas [142, 52, 1600, 1152], BGGR, shot/read 0.00128/6.5536e-06, display ×1. [Source](https://commons.wikimedia.org/wiki/File:%CE%95%CE%BB%CE%B1%CF%86%CE%BF%CE%BD%CE%AE%CF%83%CE%B9_1294.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0) · [Both policies](images/encoder-precision-v1/v120-typical-dark.png)

![Noisy input, V120 Small with FP16 encoder, exact GT](images/encoder-precision-v1/v120-typical-dark-triplet.png)

The largest highlight loss in this checkpoint’s 64-photo set was 20.3301 → 20.2981 dB. The window was selected by the largest increase in mean squared error on an eight-pixel grid. Nowy Lipsk - Houses.jpg by Yarl, CC BY-SA 3.0. Native ROI [16, 88, 160, 160] inside binned source canvas [64, 0, 1600, 1152], GBRG, shot/read 8e-05/2.56e-08, display ×0.25. [Source](https://commons.wikimedia.org/wiki/File:Nowy_Lipsk_-_Houses.jpg) · [License](https://creativecommons.org/licenses/by-sa/3.0) · [Both policies](images/encoder-precision-v1/corpus-highlight-loss.png)

![Noisy input, Corpus 100k with FP16 encoder, exact GT](images/encoder-precision-v1/corpus-highlight-loss-triplet.png)

The largest ordinary-condition loss in this checkpoint’s 64-photo set was 43.4383 → 43.3996 dB. The window was selected by the largest increase in mean squared error on an eight-pixel grid. Chou-rave 08.jpg by Coyau, CC BY-SA 3.0. Native ROI [1432, 648, 160, 160] inside binned source canvas [352, 288, 1600, 1152], BGGR, shot/read 2e-05/1.6e-09, display ×1. [Source](https://commons.wikimedia.org/wiki/File:Chou-rave_08.jpg) · [License](https://creativecommons.org/licenses/by-sa/3.0) · [Both policies](images/encoder-precision-v1/v120-ordinary-loss.png)

![Noisy input, V120 Small with FP16 encoder, exact GT](images/encoder-precision-v1/v120-ordinary-loss-triplet.png)

The V120 shoreline stays soft under both encoders. In the Corpus highlight-loss crop, both turn a blue sky and white cloud into a nearly uniform mauve patch. The FP16 and standard crops look much closer to each other than either does to the exact reference. In the worst ordinary V120 crop the pale background keeps a slight tint under both policies.

The [partial-clipping follow-up](partial-clipping.md) uses the measured green sites in this photo to correct the white backdrop and tests the edit on 128 additional ISO100 photos.

### Low-noise color on a white background

The same ISO100 photo accounts for nearly all of the mean ISO100 loss on the separate 12-photo set. V120 fell from 36.704 to 36.578 dB and Corpus from 38.617 to 38.091 dB. Both standard encoders gave the white backdrop a faint green cast. The FP16 encoder strengthens it slightly. In the Corpus crop the standard and optional mean display RGB values are (250.7, 255.0, 248.9) and (250.2, 255.0, 248.2), against exact (255, 255, 255).

FEM2-018-500-3V-1 disc flexural resonators details 02.jpg by Mister rf, CC BY-SA 4.0. The 1152-pixel source canvas starts at (224, 74). Both native 160 × 160 windows use GBRG, shot/read 0.00002/1.6e−9 and display ×1. Corpus ROI starts at (224, 696) and V120 at (248, 688). [Source](https://commons.wikimedia.org/wiki/File:FEM2-018-500-3V-1_disc_flexural_resonators_details_02.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0) · [Both Corpus policies](images/encoder-precision-v1/corpus-resonator.png) · [Both V120 policies](images/encoder-precision-v1/v120-resonator.png)

![ISO100 white backdrop, noisy, Corpus FP16 encoder and exact GT](images/encoder-precision-v1/corpus-resonator-triplet.png)

## Standing GFX comparisons

On DSCF3879, both sizes use the same complete ISO6400 RAW and 64-pixel overlap. Each output is decoded with its own scale. Reference-white DN16 RMS below compares the camera-linear images before display. The near-saturation mask includes pixels where any standard-output channel is at least 0.98. The ×4 visual review covers sky, building, foliage and chain-link fence. DSCF3880 ISO100 is an independent f/5.6 qualitative reference.

| Model | Tile | Whole-frame RMS | Near-saturation RMS | Maximum absolute change |
| --- | ---: | ---: | ---: | ---: |
| V120 Small | 512 | 1.83 | 43.79 | 614.6 |
| V120 Small | 1152 | 2.24 | 54.39 | 1065.1 |
| Corpus 100k | 512 | 2.73 | 65.66 | 759.9 |
| Corpus 100k | 1152 | 2.37 | 57.82 | 642.6 |

At native size the sky stays smooth and the building edges and coarse fence lines remain visible under both precisions. Neither recovers the small leaves visible in the independent reference. The nominal cab view retains dark mottling, a blue speck on the left and broken strands on the right. The transferred profile makes diagonal texture clearer in both models, but many crossings remain missing. The bright V120 lamp and the light-colored sign in the Corpus pullback retain their color fringes.

The largest 160 × 160 RMS regions were selected on a fixed non-overlapping grid. Inspect the [V120 two-stop pull](images/encoder-precision-v1/v120-bright-pull.png) and [Corpus two-stop pull](images/encoder-precision-v1/corpus-bright-pull.png).

For the fine green cab mesh we used DSCF3842 ISO6400, left (806,6489) and right (1026,6449), 160 × 160 at display ×16. Rows show both ROIs first at nominal shot/read 0.00128/6.5536e−6, then at the transferred DSCF3879 profile 0.00146358/1.07157e−6. The 1152-pixel comparisons use complete decoded auto-headroom TIFFs. The 512-pixel comparisons run the full-frame grid batches contributing to each region and render the floating-point result. Both camera JPEGs and DSCF3835 ISO100 AHD remain independent qualitative references, with differences in aperture, exposure and moving subjects.

| Model and tile | Platform | Cab, both profiles |
| --- | --- | --- |
| V120 Small, 512 | [Four native crops](images/encoder-precision-v1/v120-512-main.png) | [Four native crops and JPEGs](images/encoder-precision-v1/v120-512-mesh.png) |
| V120 Small, 1152 | [Four native crops](images/encoder-precision-v1/v120-main.png) | [Four native crops and JPEGs](images/encoder-precision-v1/v120-mesh.png) |
| Corpus 100k, 512 | [Four native crops](images/encoder-precision-v1/corpus-512-main.png) | [Four native crops and JPEGs](images/encoder-precision-v1/corpus-512-mesh.png) |
| Corpus 100k, 1152 | [Four native crops](images/encoder-precision-v1/corpus-main.png) | [Four native crops and JPEGs](images/encoder-precision-v1/corpus-mesh.png) |

Both 1152-pixel editable DNGs were decoded with LibRaw and compared with their corresponding linear TIFF. All 305,987,556 channel values matched per checkpoint. Darktable completed the full-resolution JPEG exports. The [Q2/Sony/GFX50R gallery](cross-camera-qualitative.md) now includes a separate V120 and Corpus full-frame review. [Complete publication manifest](results/encoder-precision-v1/publication.json).
