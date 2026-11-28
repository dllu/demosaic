# Larger tiles for 102 MP inference on the GB10

V120 Small and Corpus 100k can process the GFX100S frame in 88 tiles at 1152 pixels, down from 520 tiles at 512 pixels. The network sees more of the scene in each prediction and processes 19.53 million fewer pixels overall. Choose the larger tiles for throughput or two-stop highlight recovery. Keep 512 pixels for general work where low-noise texture and weak fence crossings matter.

After installing TensorRT and preparing the checkpoint, use this profile. The example noise prior applies to the ISO6400 platform frame. The first invocation builds plans specific to the checkpoint, tile size and batch size. [Setup and first invocation](v120-tensorrt.md#run-it)

```bash
uv run demosaic infer /mnt/external/demosaic/models/v120-final20000.pt photo.raf \
  /mnt/external/demosaic/output/photo-linear.tiff \
  --precision float16 --fused-vst --tensorrt-cache .cache/tensorrt \
  --tile 1152 --overlap 64 --batch-size 1 --linear-headroom auto \
  --shot 0.00128 --read 0.0000065536
```

An optional FP16 first encoder stage further reduces tile-loop time at 1152 pixels for both models. At 512 pixels the same change slows V120 and speeds up Corpus. [Matched speed, fixed quality panels and both fence comparisons](gb10-encoder-precision.md)

## Speed and memory

The timing table measures the implementation at the time of the tile study. Subsequent changes shortened RAW loading and RGB16 export for both tile profiles. Complete 1152-pixel TIFF and preview runs are in the [export benchmark](gb10-export.md#complete-raw-exports).

The 11,662 × 8,746 mosaic needs 136.31 MP of neural inference at 512/64 and 116.79 MP at 1152/64, including overlaps. A four-way V120 screen compared 512/batch 4, 800/batch 2, 960/batch 1 and 1152/batch 1 on 32 rotated repeats. Projected forward times were 14.90, 13.45, 12.68 and 12.21 seconds. We locked the fastest before opening the quality results. All reported restores use the full DRUNet and DINO context on every tile. [Engine screen](results/gb10-tile-geometry-v1/v120-screen.json) · [Selection record](results/gb10-tile-geometry-v1/lock.json)

| Checkpoint | Paired loop, 512 → 1152 | Reduction (paired 95% interval) | Standalone restore, 512 → 1152 | End to end, 512 → 1152 | PyTorch peak CUDA, 512 → 1152 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V120 Small | 16.54 → 13.03 s | 21.2% (19.4%–22.6%) | 17.14 → 13.96 s | 20.36 → 17.28 s | 1.27 → 1.51 GB |
| Corpus 100k | 16.21 → 13.23 s | 18.4% (16.5%–19.9%) | 17.03 → 14.33 s | 20.28 → 17.68 s | 1.27 → 1.51 GB |

PyTorch peak CUDA counts its own allocations. TensorRT has additional allocations. During the four profiled V120 forwards the trunk took 74.09 ms per four 512-pixel tiles, or 91.81 ms for one 1152-pixel tile. At 130 versus 88 batches, these layer sums project to 9.63 versus 8.08 seconds of trunk work alone. Profiling incurs overhead. The table above uses separate, unprofiled measurements.

Measurements used an NVIDIA GB10, CUDA 13.0 and TensorRT 11.4.0.106 with four PyTorch CPU threads. In the paired runs, each checkpoint restored the same RAF twice. Each of 22 consecutive portions covered the same fraction of its geometry's batch list, with the order reversed on alternate portions. The timed loop includes packing, forward inference, readback and RGB accumulation. Final normalization is included in the standalone restore. End-to-end time also includes checkpoint setup, RAW input and writing the auto-headroom RGB16 TIFF. Each standalone number is one invocation with cached plans. [V120 paired batches](results/gb10-tile-geometry-v1/v120-paired.json) · [Corpus paired batches](results/gb10-tile-geometry-v1/corpus-paired.json)

The shared inference path now computes the sum of overlap weights in a tile-height strip. It reuses that strip whenever consecutive row intervals have identical contributors and preserves the original FP32 addition order at the edges. On this frame the denominator falls from 389.08 MiB to 22.78 MiB at tile 512 or 51.25 MiB at tile 1152. The RGB accumulator still spans the frame. At each fixed geometry, all 305,987,556 stored channel values and the automatic headroom scale matched the earlier implementation for both checkpoints.

Fresh V120 processes with four CPU threads measured peak resident memory through restore after warming the selected engines. At tile 512 the peak went from 7,913 to 7,526 MiB. At tile 1152 the peak went from 8,458 to 8,112 MiB. At the new memory settings the larger-tile process still peaked about 586 MiB above the 512-pixel process. These peaks also include the input, model and runtime. [Host memory measurements](results/gb10-tile-geometry-v1/host-memory.json)

## Photo quality

The two EMA checkpoints are V120 Small `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb` and Corpus 100k `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. Both use FP16 TensorRT, FP32 blending and decoded 16-bit auto headroom. The four shot/read pairs are 0/0 for ADC, 0.00002/1.6e−9 at ISO100, 0.00128/6.5536e−6 at ISO6400 and 0.00008/2.56e−8 for the ×4 exposure. Black fraction is 0.03 throughout. Each comparison shares the Bayer pattern, white balance, camera matrix and noise draw. Scores are mean per-photo rendered PSNR after excluding an eight-pixel border. For exposure edits, each output is pulled down two stops and compared with the original pre-clipping scene.

The main test uses 64 held-out Commons photos binned 2× in linear light, with 1600 × 1152 native canvases in landscape or portrait. A separate test uses 12 photos directly from the 4×-binned cache with 1152 × 1152 canvases. Source identities and cached hashes were excluded against the training manifest. A further 16 photos were used only for development. The fixed 427-photo benchmark uses 256-pixel contexts and cannot measure the additional scene context here. Existing checkpoint scores remain in the [performance history](performance-history.md).

Values are absolute PSNR in dB at 1152, with the paired change from 512 in parentheses.

| Panel | Checkpoint | ADC only | ISO100 | ISO6400 | Two-stop recovery |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 photos | V120 Small | 41.059 (-0.084) | 42.737 (-0.018) | 37.868 (-0.005) | 24.731 (+0.179) |
| 64 photos | Corpus 100k | 41.685 (-0.077) | 42.991 (-0.032) | 37.989 (-0.0005) | 25.275 (+0.180) |
| 12 photos | V120 Small | 39.968 (-0.078) | 41.803 (-0.076) | 38.081 (-0.022) | 25.194 (+0.177) |
| 12 photos | Corpus 100k | 40.821 (+0.005) | 42.253 (-0.041) | 38.237 (-0.012) | 25.361 (+0.113) |

On the 64-photo highlight test, V120 improved on 55/64 photos and Corpus on 53/64. The mean changes inside the original 512-grid overlap bands were +0.183 and +0.171 dB respectively. With the optional neutral-highlight edit active in both arms, the geometry changes were +0.169 and +0.178 dB. With ADC detail active in both ADC-only arms, they were -0.098 and -0.080 dB. The 95% paired photo-bootstrap intervals for the unedited highlight comparison were V120 Small +0.101 to +0.258 dB, Corpus 100k +0.111 to +0.252 dB. [All conditions, photo-level intervals and auxiliary metrics](results/gb10-tile-geometry-v1/scores.json)

### Measured camera references

The 72 known and 90 unseen observations cover four and five scenes respectively, each with two noisy captures and nine regions. We restored the batches from each original full-frame grid that contribute to each region, then used the established measured-CFA mask and 32-pixel inset. Packed input, camera matrix, CFA and white balance matched the canonical saved observations. The numbers below use full-frame context in both arms. The existing version history uses isolated 512-pixel inputs.

| Camera panel | Checkpoint | 512 px | 1152 px | Change |
| --- | --- | ---: | ---: | ---: |
| Known | V120 Small | 54.299 | 54.348 | +0.049 dB |
| Known | Corpus 100k | 54.347 | 54.368 | +0.021 dB |
| Unseen | V120 Small | 54.004 | 53.911 | -0.092 dB |
| Unseen | Corpus 100k | 53.977 | 53.935 | -0.041 dB |

The top-of-Expedit scene changed by -0.351 dB for V120 and -0.122 dB for Corpus. Neighboring ROIs share a scene, so the observation count overstates the number of independent camera examples. Scene means are available in the [score receipt](results/gb10-tile-geometry-v1/scores.json).

## Exact-reference crops

Every panel uses one native 160 × 160 window with the same display transform for noisy Malvar, both restorations and exact clean GT. The gain and loss examples use the extreme whole-photo changes in their respective conditions, then the window with the largest change in squared error on an eight-pixel grid. The ISO6400 examples use the central window of the near-median photo. The receipt records each source canvas, ROI, noise seed, camera response, output scale and display exposure. [Crop provenance and image hashes](results/gb10-tile-geometry-v1/native.json)

V120 reduces the lavender cast in the white background of the kohlrabi photo. The 1152-pixel result is still darker and bluer than the clean target. Chou-rave 08.jpg by Coyau, CC BY-SA 3.0. ROI [1432, 184, 160, 160] in source canvas [352, 288, 1600, 1152], BGGR, shot/read 8e-05/2.56e-08, display ×0.25. Whole-photo PSNR 16.27 → 17.59 dB. [Original](https://commons.wikimedia.org/wiki/File:Chou-rave_08.jpg) · [License](https://creativecommons.org/licenses/by-sa/3.0) · [Both tile sizes](images/gb10-tile-geometry-v1/v120-gain.png)

![Noisy kohlrabi background, V120 1152 and exact GT at minus two stops](images/gb10-tile-geometry-v1/v120-gain-triplet.png)

On a different capture simulation of the same source, the 1152-pixel Corpus result leaves a faint cyan tint in the pale ISO100 background. The clean patch is warmer and shows fine texture. Chou-rave 08.jpg by Coyau, CC BY-SA 3.0. ROI [1360, 192, 160, 160] in source canvas [352, 288, 1600, 1152], BGGR, shot/read 2e-05/1.6e-09, display ×1. Whole-photo PSNR 42.70 → 42.14 dB. [Original](https://commons.wikimedia.org/wiki/File:Chou-rave_08.jpg) · [License](https://creativecommons.org/licenses/by-sa/3.0) · [Both tile sizes](images/gb10-tile-geometry-v1/corpus-loss.png)

![Noisy ISO100 crop, Corpus 1152 and exact GT](images/gb10-tile-geometry-v1/corpus-loss-triplet.png)

In the near-median ISO6400 V120 crop both sizes recover the shoreline, but smooth over the grain visible in the reference. Ελαφονήσι 1294.jpg by C messier, CC BY-SA 4.0. ROI [720, 496, 160, 160] in source canvas [142, 52, 1600, 1152], BGGR, shot/read 0.00128/6.5536e-06, display ×1. Whole-photo PSNR 36.26 → 36.26 dB. [Original](https://commons.wikimedia.org/wiki/File:%CE%95%CE%BB%CE%B1%CF%86%CE%BF%CE%BD%CE%AE%CF%83%CE%B9_1294.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0) · [Both tile sizes](images/gb10-tile-geometry-v1/v120-typical-dark.png)

![Noisy shoreline, V120 1152 and exact GT](images/gb10-tile-geometry-v1/v120-typical-dark-triplet.png)

The alternate comparisons cover the [V120 ISO100 loss](images/gb10-tile-geometry-v1/v120-loss.png) and [Corpus near-median ISO6400 photo](images/gb10-tile-geometry-v1/corpus-typical-dark.png).

Corpus 100k also reduces the pink cast on a curved architectural edge after pulling exposure down two stops. Both versions soften the narrow molding. Münsing Am Kirchberg 2 034 2023 04 26.jpg by Friedrich Haag, CC BY-SA 4.0. ROI [1376, 8, 160, 160] in source canvas [456, 314, 1600, 1152], BGGR, shot/read 8e-05/2.56e-08, display ×0.25. Whole-photo PSNR 29.30 → 30.77 dB. [Original](https://commons.wikimedia.org/wiki/File:M%C3%BCnsing_Am_Kirchberg_2_034_2023_04_26.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0) · [Both tile sizes](images/gb10-tile-geometry-v1/corpus-gain.png)

![Noisy architectural edge, Corpus 1152 and exact GT after a two-stop pull](images/gb10-tile-geometry-v1/corpus-gain-triplet.png)

The comparison crops are binned, synthetically recaptured derivatives under their source licenses. The two additional comparison images use the following sources.

- V120 Small ISO100 stork crop by Bernard Gagnon. [Source](https://commons.wikimedia.org/wiki/File:Marabou_stork_in_Chobe_National_Park_01.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)
- Corpus 100k ISO6400 figure crop by Rama, Wikimedia Commons. [Source](https://commons.wikimedia.org/wiki/File:Isis-Hathor_and_Horus-MBA_Lyon_H1536-IMG_0165.jpg) · [CC BY-SA 2.0 fr](https://creativecommons.org/licenses/by-sa/2.0/fr/deed.en)

## Standing GFX comparisons

On DSCF3879 (ISO6400), the sky stays smooth in both geometries. In foliage, neighboring leaves merge and some outlines change. The coarse fence remains visible, though some thin crossings become less distinct at 1152. The building retains its main edges. The four native ROIs are sky (5800,1400), building (5790,2690), foliage (8890,5570) and fence (2240,6000), all 160 × 160 at display ×4. The TIFF-derived pixels were checked against the full-frame grid for both sizes. DSCF3880 ISO100 is a separate f/5.6 exposure with moving subjects. [V120 main comparisons](images/gb10-tile-geometry-v1/v120-main.png) · [Corpus main comparisons](images/gb10-tile-geometry-v1/corpus-main.png)

The largest camera-linear differences are on signage. On DSCF3879 the whole-frame change is 44.81 DN16 RMS for V120 and 46.34 for Corpus, decoding each TIFF's own scale. In 16-pixel bands at the centers of the 512-grid overlaps the changes are 53.99 and 56.30 DN16, versus 44.03 and 45.41 away from both grids. These values measure disagreement. Neither geometry recovers all lettering in the highest-difference signs. [V120 sign at −2 EV](images/gb10-tile-geometry-v1/v120-difference-pull.png) · [Corpus sign at −2 EV](images/gb10-tile-geometry-v1/corpus-difference-pull.png)

On DSCF3842, the left (806,6489) and right (1026,6449) cab crops use the same 160 × 160 raw locations and ×16 display for both models. Both sizes use the full photo's grid. With nominal shot/read 0.00128/6.5536e−6, dark mottling and missing intersections persist. With the transferred DSCF3879 profile (0.00146358/1.07157e−6), diagonal structure is visible on the right, but several wires soften in the larger tiles. The boards include both camera JPEGs and the independent DSCF3835 ISO100 AHD exposure. Differences in framing, aperture, shutter time and moving subjects limit these references to visual comparison. [V120 cab comparisons](images/gb10-tile-geometry-v1/v120-mesh.png) · [Corpus cab comparisons](images/gb10-tile-geometry-v1/corpus-mesh.png)

This study changes inference geometry and host memory use. No weights were trained. The [Q2/Sony/GFX50R gallery](cross-camera-qualitative.md) now includes a separate V120 and Corpus full-frame review. [Publication manifest](results/gb10-tile-geometry-v1/publication.json) · [Frozen code, sources and individual measurements](results/gb10-tile-geometry-v1/evidence.tar.xz)
