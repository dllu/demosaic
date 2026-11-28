# Adaptive DINO preview resolution on the GB10

V120 Small restored the 102 MP GFX100S platform frame in **11.36 s** and Corpus 100k in **11.27 s** with 1152-pixel tiles. The optional `--trt-adaptive-preview` reduces DINO's input resolution on lightly clipped batches. DRUNet receives every Bayer sample. Keep the native preview for general detail-sensitive work. The advantage here is throughput, with small average quality changes and occasional larger errors on individual photos.

A subsequent change overlaps tile copies and CPU blending with the next forward. The [tile-readback comparison](gb10-tile-readback.md) measures warm and fresh CLI restores at both profiles and verifies exact output agreement.

## Run it

Add `--trt-adaptive-preview` to a CUDA FP16 `infer`, `benchmark` or DNG export command using `--tensorrt-cache`. For the fastest measured 102 MP profile, also use `--tile 1152 --overlap 64 --batch-size 1 --trt-fp16-encoder --fused-vst`. Omit the preview flag for native DINO at every size. The native and reduced DINO plans and the DRUNet plan are cached separately. The additional serialized 576-pixel DINO plan was 103 MiB. [TensorRT setup](v120-tensorrt.md#run-it) · [DNG export](dng-export.md)

If **every tile in a batch** has fewer than 1% of normalized Bayer samples at or above 0.98, DINO takes a 2×2 average of its rendered RGB preview. Its learned feature pyramid runs at the smaller resolution, crops away its padding, then bilinearly expands the three offsets to the native DRUNet grids. Otherwise the entire batch uses the original DINO path. ROI exports retain their companion tiles for the decision. Existing context bypass and FP32 highlight guarding take precedence. FP32 and BF16 retain native context. ROI parity also held with dihedral8, ADC detail and the optional highlight edits. The sidecar counts native and reduced DINO evaluations under `dino` and `dino-half`. [Routing](../src/demosaic/inference.py) · [Feature alignment](../src/demosaic/dino_pyramid.py)

## Full-frame speed

Both arms use the same EMA checkpoint, DRUNet plan, 11,662 × 8,746 DSCF3879 input, 64-pixel overlap, fused FP32 Malvar interpolation, fused VST inverse and shot/read 0.00128/6.5536e−6. The 1152 profile uses the FP16 encoder and the 512 profile uses standard encoder precision. Arrows run from native DINO to adaptive DINO.

| Checkpoint | Tile / batch | Reduced tiles | GPU forward, s | Forward saving (95% interval) | Restore, s | RAW through linear TIFF, s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V120 Small | 1152 / 1 | 86/88 | 11.24 → 9.77 | 13.1% (12.7%–13.5%) | 12.66 → 11.36 | 15.08 → 13.83 |
| V120 Small | 512 / 4 | 452/520 | 14.26 → 12.41 | 13.0% (11.9%–14.0%) | 16.29 → 14.68 | 18.72 → 17.28 |
| Corpus 100k | 1152 / 1 | 86/88 | 11.38 → 9.91 | 12.9% (12.4%–13.3%) | 12.74 → 11.27 | 15.08 → 13.71 |
| Corpus 100k | 512 / 4 | 452/520 | 14.05 → 12.33 | 12.2% (11.2%–13.1%) | 16.03 → 14.64 | 18.60 → 17.33 |

Both adaptive 1152-pixel GPU forwards are below ten seconds. The complete 102 MP restores still exceed the ten-second target. Forward times sum CUDA events over the entire frame after three warmup batches, alternating order within each batch. Intervals resample five-batch blocks on this frame. Restore and through-TIFF times come from independent, cached CLI runs with four CPU threads, twice per arm at 1152 and once at 512. Native CLI outputs matched the previous full TIFFs byte for byte. At 1152 each adaptive repeat matched its first TIFF. Peak PyTorch allocation for V120 at 1152 was 1.395 GB native and 1.395 GB adaptive. TensorRT has additional allocations. Adaptive versus native camera-linear RGB16 RMS differences, accounting for each TIFF's recorded headroom, were 41.82 DN16 for V120 and 47.23 for Corpus. Four 160 × 160 CLI region exports straddled native/reduced routing boundaries and matched their full TIFF codes at the same headroom. The Corpus linear DNG matched all 305,987,556 values in its adaptive linear TIFF on LibRaw decode, and Darktable exported a full-resolution JPEG. [Run, tile and export receipts](results/adaptive-preview-v1/scores-and-timing.json)

## Photo quality

Halving every preview cost V120 0.354 dB on two-stop recovery across 16 development photos. The 1% rule retains native context on broadly clipped tiles. On 64 separate photos, always halving cost V120 0.215 dB and Corpus 0.181 dB. Adaptive routing changed those means by -0.00037 and -0.00044 dB. Only three of 128 highlight tiles used the reduced preview for each model.

Values below are adaptive PSNR in dB, with paired changes from the native preview. Both arms use 1152-pixel tiles and evaluate decoded auto-headroom RGB16. The 64 photographs use 1600 × 1152 canvases in either orientation, binned 2× in linear light. The separate 12-photo group uses 1152 × 1152 canvases drawn from the existing 4×-binned cache. All are held out from training. Two-stop scores compare against the pre-clipping scene.

| Checkpoint | Photos | ADC only | ISO100 | ISO6400 | Two-stop pull |
| --- | ---: | ---: | ---: | ---: | ---: |
| V120 Small | 64 | 41.065 (+0.00610) | 42.745 (+0.00783) | 37.876 (+0.00797) | 24.729 (-0.00037) |
| V120 Small | 12 | 39.951 (-0.01948) | 41.786 (-0.00691) | 38.080 (-0.00050) | 25.191 (+0.00000) |
| Corpus 100k | 64 | 41.688 (+0.00351) | 42.998 (+0.00633) | 37.994 (+0.00455) | 25.270 (-0.00044) |
| Corpus 100k | 12 | 40.818 (-0.00280) | 42.205 (-0.00473) | 38.236 (-0.00129) | 25.363 (+0.00000) |

Small ordinary-exposure gains on the 64-photo group did not carry over to the smaller 4×-binned set. All 12 of its highlight inputs routed to native DINO. Across the 64-photo ISO100 group, the V120 mean delta was +0.0078 dB (photo-bootstrap 95% interval -0.0016 to +0.0183). [Per-condition uncertainty, chroma and gradient errors](results/adaptive-preview-v1/scores-and-timing.json)

## Fixed photo and camera panels

The regular 427-photo panel uses 256-pixel inputs. The 72 known and 90 unseen measured-CFA observations use 512-pixel inputs. Both use the standard-encoder FP16 TensorRT plans and retain the original batches of up to four inputs. Parentheses give changes against the matched native preview. The [checkpoint history](performance-history.md) continues to report the training endpoints under their established evaluation policy.

| Checkpoint | 427 photos, dB | Two-stop pull, dB | Known, dB | Unseen, dB |
| --- | ---: | ---: | ---: | ---: |
| V120 Small | 37.02896 (-0.01107) | 25.12629 (+0.00000) | 54.29122 (-0.02187) | 53.99083 (-0.01727) |
| Corpus 100k | 37.23676 (-0.01053) | 25.77506 (+0.00000) | 54.31936 (-0.01778) | 53.96094 (-0.01744) |

Using the 1152-pixel throughput profile and the original full-frame grid around the same camera regions gives the following results. The camera panels cover four known and five unseen scenes, each with two noisy captures. Neighboring regions share scene content. V120 lost 0.157 dB on the known plate stacks. Corpus lost 0.139 dB on the Coulicoco scene and gained 0.169 dB on the stick figurine.

| Checkpoint | Known full-grid, dB | Unseen full-grid, dB |
| --- | ---: | ---: |
| V120 Small | 54.3223 (-0.0259) | 53.9158 (+0.0045) |
| Corpus 100k | 54.3620 (-0.0061) | 53.9287 (-0.0065) |

## Native exact-reference comparisons

Each triplet shows noisy Malvar, adaptive restoration and exact clean GT at native 160 × 160 pixels. For each checkpoint, the gain and loss photographs are the largest whole-photo changes across the 64 photos and four conditions. The window maximizes the corresponding local change in squared RGB error on an eight-pixel grid after an eight-pixel inset. All methods use the same coordinates and display transform. EMA SHA256 values are V120 `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb` and Corpus `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`.

The bright facets of the monochrome chandelier separate a little more clearly, although the smallest reflections remain soft. V120 Small, ISO100, whole-photo PSNR 43.864 → 44.068 dB. A crystal chandelier in B&W.jpg by Subhrajyoti07. GRBG ROI `[600, 168, 160, 160]` within source canvas `[52, 272, 1600, 1152]`, shot/read `2e-05/1.6e-09`, scene ×1, display ×1. [Photograph](https://commons.wikimedia.org/wiki/File:A_crystal_chandelier_in_B%26W.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)

![Noisy Malvar, V120 Small adaptive restoration and exact synthetic target](images/adaptive-preview-v1/v120-gain-triplet.png)

The brick courses and window frame remain legible, but the adaptive output smooths some of the fine brick texture visible in the clean source. Corpus 100k, ADC only, whole-photo PSNR 40.225 → 40.145 dB. Puerta de Terrer, Calatayud, España, 2012-09-01, DD 01.JPG by Diego Delso. BGGR ROI `[880, 232, 160, 160]` within source canvas `[348, 124, 1600, 1152]`, shot/read `0.0/0.0`, scene ×1, display ×1. [Photograph](https://commons.wikimedia.org/wiki/File:Puerta_de_Terrer,_Calatayud,_Espa%C3%B1a,_2012-09-01,_DD_01.JPG) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0)

![Noisy Malvar, Corpus 100k adaptive restoration and exact synthetic target](images/adaptive-preview-v1/corpus-loss-triplet.png)

V120 also loses 0.294 dB on the dark blue rim of the LED fan. A small purple cast remains in the nominally dark area in both restores at display exposure ×1. Both checkpoints gain on the chandelier. All four boards include the native-preview control. [V120 Small gain comparison](images/adaptive-preview-v1/v120-gain.png) · [V120 Small loss comparison](images/adaptive-preview-v1/v120-loss.png) · [Corpus 100k gain comparison](images/adaptive-preview-v1/corpus-gain.png) · [Corpus 100k loss comparison](images/adaptive-preview-v1/corpus-loss.png)

## Standing GFX comparisons

On DSCF3879 the sky stays smooth and the coarse diamonds remain visible, while the foliage and building detail are softer than the independent ISO100 rendering. The adaptive preview leaves the small cyan speck and dark mottling on the left cab. Thin crossings on the right remain incomplete. More diagonal texture appears under the transferred noise prior. The side-by-side controls do not show a consistent gain in recovered wire detail.

| Checkpoint and tile size | Platform DSCF3879/3880 | Cab mesh DSCF3842/3835 |
| --- | --- | --- |
| V120 Small, 1152 | [Sky, building, leaves and chain-link fence](images/adaptive-preview-v1/v120-1152-main.png) | [Left and right cab, both noise priors and JPEGs](images/adaptive-preview-v1/v120-1152-mesh.png) |
| V120 Small, 512 | [Sky, building, leaves and chain-link fence](images/adaptive-preview-v1/v120-512-main.png) | [Left and right cab, both noise priors and JPEGs](images/adaptive-preview-v1/v120-512-mesh.png) |
| Corpus 100k, 1152 | [Sky, building, leaves and chain-link fence](images/adaptive-preview-v1/corpus-1152-main.png) | [Left and right cab, both noise priors and JPEGs](images/adaptive-preview-v1/corpus-1152-mesh.png) |
| Corpus 100k, 512 | [Sky, building, leaves and chain-link fence](images/adaptive-preview-v1/corpus-512-main.png) | [Left and right cab, both noise priors and JPEGs](images/adaptive-preview-v1/corpus-512-mesh.png) |

Platform crops are shown at ×4 and cab crops at ×16. Both restoration columns use the same native coordinates and full-frame tile groups, rendered directly from camera-linear floats. Each cab board includes both established noise priors and both camera JPEGs. The ISO100 RAFs and JPEGs are independent qualitative references with different apertures, exposure times and moving subjects. [ROI, conditioning, calibration and board hashes](results/adaptive-preview-v1/native.json)

## Three other camera captures

The Leica's rock contours and the Sony's window edges still look soft. The GFX50R retains the narrow concrete joint and surface texture. These captures have no clean target. The two 160 × 160 windows per camera use the established sensor coordinates, display and linear TIFF scale. Each board includes noisy Malvar and both checkpoints with native and adaptive previews.

| Camera | 512-pixel tile | 1152-pixel tile |
| --- | --- | --- |
| Leica Q2 | [512](images/adaptive-preview-v1/q2-512-camera.png) | [1152](images/adaptive-preview-v1/q2-1152-camera.png) |
| Sony a7R II | [512](images/adaptive-preview-v1/a7rii-512-camera.png) | [1152](images/adaptive-preview-v1/a7rii-1152-camera.png) |
| Fujifilm GFX50R | [512](images/adaptive-preview-v1/gfx50r-512-camera.png) | [1152](images/adaptive-preview-v1/gfx50r-1152-camera.png) |

The [cross-camera gallery](cross-camera-qualitative.md) includes the fixed-context RawNIND comparisons. [Publication hashes and frozen sources](results/adaptive-preview-v1/publication.json)
