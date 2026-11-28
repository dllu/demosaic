# Faster Bayer input assembly on the GB10

V120 Small restored the 102 MP GFX100S platform frame in **12.89 s** with the 1152-pixel throughput profile. Corpus 100k took **13.09 s**. The quicker assembly is automatic with existing cached engines. Both checkpoints reproduced every tested tile prediction and every 16-bit sample in the full-frame export comparisons. The 512-pixel quickstart also benefits.

The subsequent [fused Malvar interpolation study](gb10-malvar.md#full-frame-speed) measures a further speedup on the same profiles.

## Full-frame speed

The comparison uses the same DSCF3879 ISO6400 RAW (11,662 × 8,746), EMA weights, engine plans, tile coordinates, 64-pixel overlap, fused VST inverse and shot/read 0.00128/6.5536e−6 in both arms. The 1152-pixel profile uses the optional FP16 encoder. The 512-pixel profile uses standard encoder precision. Both run full DINO context and the complete restoration trunk for every tile.

| Checkpoint | Tile / batch | Paired batch wall, s | Reduction (95% interval) | Standalone restore, s | RAW through linear TIFF, s | Peak CUDA allocation, GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V120 Small | 1152 / 1 | 11.95 → 11.53 | 3.6% (3.3%–3.8%) | 13.42 → 12.89 | 15.83 → 15.40 | 1.513 → 1.391 |
| V120 Small | 512 / 4 | 15.23 → 14.73 | 3.3% (3.0%–3.5%) | 17.22 → 16.66 | 19.65 → 19.02 | 1.271 → 1.175 |
| Corpus 100k | 1152 / 1 | 12.16 → 11.67 | 4.0% (3.8%–4.1%) | 13.58 → 13.09 | 16.09 → 15.61 | 1.513 → 1.391 |
| Corpus 100k | 512 / 4 | 14.95 → 14.48 | 3.1% (2.8%–3.5%) | 16.79 → 16.55 | 19.27 → 19.19 | 1.271 → 1.175 |

All columns run from the frozen implementation at `3eae5ecd` to compact assembly. Paired batches alternate execution order after two warm-ups. The wall measurement covers packing, transfer, inference and host readback. The interval resamples blocks of five consecutive batches within this frame. Standalone columns use separate CLI processes, four PyTorch CPU threads and prebuilt plans. Restore includes blending and normalization. End-to-end also includes RAW decode, checkpoint setup and writing the linear RGB16 TIFF with automatic headroom. The peak is the PyTorch CUDA allocator counter. Two candidate CLI runs, individual batch measurements and CUDA-event times are available in the [timing receipt](results/compact-proxy-v1/results.json). The ten-second restore target remains open.

## What changed

After variance stabilization the noise proxy is exactly one for stochastic input and zero for ADC-only input. A box mean and normalized Bayer interpolation preserve either constant, including at image borders. Inference now carries one scalar per image, so a mixed-noise batch keeps its separate priors.

The full-resolution anchored TensorRT path passes the four normalized Bayer phases, their color IDs and 15 camera and photometry values per image directly to the FP32 input projection. This avoids writing and rereading 21 full-resolution channels before the first convolution. The kernel retains the original accumulation order and head rounding. Aligned inference tiles also skip a redundant padding copy. The checkpoint weights and engine plans are reusable.

Training keeps dense reductions and constructs the dense measurements before the photometry anchors. Moving that construction in an intermediate implementation changed one deterministic BF16 input gradient by 2.27e−12. The final CPU/CUDA comparisons reproduced outputs, raw-input gradients and all parameter gradients in six training cases. Additional inference checks cover four Bayer layouts, mixed shot/read and ADC-only batches, odd tile dimensions, eager and TensorRT execution, FP32 guards, skipped context and eight-way self-ensemble. [Frozen code, controls and logs](results/compact-proxy-v1/evidence.tar.xz)

## Fixed photo and camera quality

These are standard-encoder FP16 TensorRT scores in dB. Every individual score and every measured two-stop highlight score equaled the earlier value for the same input and plan. The known and unseen camera panels use the established masked sensor measurements. The [training endpoint history](performance-history.md) continues to use its declared policies. Both checkpoints here are existing EMA endpoints.

| Checkpoint | 427 photos | Two-stop highlight pull | Known cameras (72) | Unseen cameras (90) |
| --- | ---: | ---: | ---: | ---: |
| V120 Small | 37.04002 | 25.12629 | 54.31309 | 54.00810 |
| Corpus 100k | 37.24729 | 25.77506 | 54.33715 | 53.97837 |

The optional ADC-only detail, neutral-highlight and partial-clipping edits also reproduced the original outputs on the tested cases. The Corpus 100k editable DNG with partial clipping on DSCF3879 matched the earlier edited TIFF in all 305,987,556 LibRaw-decoded channel samples. Darktable exported its full-resolution JPEG. [Partial-clipping gains and failure cases](partial-clipping.md) · [Fixed TensorRT baseline](v120-tensorrt.md)

## Native exact-reference triplets

Each 160 × 160 panel uses the same coordinates and display transform across the noisy Malvar input, the decoded restoration and the exact synthetic target. Both examples use the 1152-pixel FP16-encoder profile. V120 Small EMA SHA256 is `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb` and Corpus 100k EMA SHA256 is `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. All six triplets have per-panel coordinates, source attribution and hashes in the [native image receipt](results/compact-proxy-v1/native.json).

The shoreline contours survive, but the denoised ground loses fine texture. V120 Small, Ελαφονήσι 1294.jpg by C messier. The BGGR ROI is `[720, 496, 160, 160]` within binned source canvas `[142, 52, 1600, 1152]`. Shot/read `0.00128/6.5536e-06`, scene exposure ×1, display ×1. [Original photograph](https://commons.wikimedia.org/wiki/File:%CE%95%CE%BB%CE%B1%CF%86%CE%BF%CE%BD%CE%AE%CF%83%CE%B9_1294.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)

![Noisy Malvar, V120 Small restoration and exact clean target at native scale](images/compact-proxy-v1/v120-typical-dark.png)

The pale architectural detail retains a warmer cast than the clean target after a two-stop pull. Corpus 100k, Münsing Am Kirchberg 2 034 2023 04 26.jpg by Friedrich Haag. The BGGR ROI is `[1376, 8, 160, 160]` within binned source canvas `[456, 314, 1600, 1152]`. Shot/read `8e-05/2.56e-08`, scene exposure ×4, display ×0.25. [Original photograph](https://commons.wikimedia.org/wiki/File:M%C3%BCnsing_Am_Kirchberg_2_034_2023_04_26.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)

![Noisy Malvar, Corpus 100k restoration and exact clean target at native scale](images/compact-proxy-v1/corpus-gain.png)

## Standing GFX comparisons

On DSCF3879 the sky stays smooth and the building edges and coarse fence diamonds are visible. Foliage loses texture relative to the separate ISO100 exposure. On DSCF3842 the left cab still has a small blue speck and mottling. Several right-hand mesh crossings are incomplete, and diagonal texture remains visible with the transferred noise profile. The original and compact implementations match in the displayed crops at each fixed geometry.

| Checkpoint and tile size | Platform DSCF3879/3880 | Cab mesh DSCF3842/3835 |
| --- | --- | --- |
| V120 Small, 512 | [Sky, building, foliage, fence](images/compact-proxy-v1/v120-512-main.png) | [Left and right, both priors and both JPEGs](images/compact-proxy-v1/v120-512-mesh.png) |
| V120 Small, 1152 | [Sky, building, foliage, fence](images/compact-proxy-v1/v120-1152-main.png) | [Left and right, both priors and both JPEGs](images/compact-proxy-v1/v120-1152-mesh.png) |
| Corpus 100k, 512 | [Sky, building, foliage, fence](images/compact-proxy-v1/corpus-512-main.png) | [Left and right, both priors and both JPEGs](images/compact-proxy-v1/corpus-512-mesh.png) |
| Corpus 100k, 1152 | [Sky, building, foliage, fence](images/compact-proxy-v1/corpus-1152-main.png) | [Left and right, both priors and both JPEGs](images/compact-proxy-v1/corpus-1152-mesh.png) |

The platform boards use the nominal ISO6400 prior above and display ×4. The cab boards show the left and right 160 × 160 ROIs at ×16 under both the nominal prior and the transferred DSCF3879 prior (shot/read 0.00146358/1.07157e−6). Independent ISO100 f/5.6 RAFs and camera JPEGs provide qualitative comparisons. Aperture, exposure time and moving subjects differ. Eight full-frame TIFF comparisons across the models, scenes, profiles and tile sizes matched in all 305,987,556 RGB16 samples per export. The 512-pixel cab boards use the overlapping tiles from the actual full-frame grid. [Platform ROI and references](../configs/gfx-qualitative-20231231.json) · [Cab ROIs and camera JPEGs](../configs/gfx-green-mesh-20231231.json) · [Publication hashes](results/compact-proxy-v1/publication.json)
