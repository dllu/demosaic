# Overlapping CUDA tile readback with CPU blending

Bounded pinned tile staging reproduced the serial camera-linear output for each of V120 Small and Corpus 100k. On the 102 MP GFX100S frame, V120 used **1.94 CPU seconds** per warm restore with the 1152-pixel profile, down from 11.40. The full frame becomes available on the host before the restore timer stops. Linear RGB16 export, including RAW decode, checkpoint setup and file writing, takes longer.

The later opt-in spatially adaptive Corpus profile exports 102 MP TIFFs in 8.23–8.53 s median at a measurable cost to fine texture. The timings below use native-resolution neural restoration. [Fast-profile measurements and crops](fast-scene-102.md)

## Full-frame timing

Each cell shows serial → staged in seconds. Warm restores use the same loaded checkpoint and cached engines, after restoring the entire frame once. CPU time sums time spent on all process threads. Fresh restore and through-TIFF times come from the same sidecar for each independent CLI invocation with cached plans. The CLI sidecar starts its end-to-end timer inside the command. Shell and Python startup precede that timer.

| EMA checkpoint | Tile / batch and DINO preview | Warm restore | Warm process CPU | Fresh restore | RAW through linear TIFF |
| --- | --- | ---: | ---: | ---: | ---: |
| V120 Small | 512 / 4 native | 15.69 → 14.67 | 16.85 → 2.84 | 16.36 → 15.47 | 18.86 → 17.95 |
| V120 Small | 1152 / 1 adaptive | 10.55 → 10.02 | 11.40 → 1.94 | 11.31 → 10.88 | 13.95 → 13.39 |
| Corpus 100k | 512 / 4 native | 15.44 → 14.45 | 16.48 → 2.73 | 16.29 → 15.34 | 18.82 → 17.88 |
| Corpus 100k | 1152 / 1 adaptive | 10.43 → 10.06 | 11.04 → 1.60 | 11.29 → 10.96 | 13.83 → 13.46 |

Each number is the median of two full restores for that arm. Arm order reverses within each checkpoint and between checkpoints. Timings are specific to this frame and GB10. The V120 512-pixel warm trials varied from 15.674–15.707 s serial and 14.666–14.669 s staged. The 512-pixel timing pass released each output after checking its FP32 digest. An earlier V120 pass kept the full FP32 reference resident and encountered system memory pressure. It took 19.27–25.08 s serial and 15.12–16.33 s staged. Both sets of raw timings are in the frozen evidence.

Every measured warm output matched the serial output at all **305,987,556 FP32 channel values**. Every fresh CLI TIFF matched the previously published TIFF byte for byte for the same checkpoint, geometry and DINO policy, including its headroom metadata. [Per-run timings, engine hashes and TIFF digests](results/gb10-tile-readback-v1/timing.json)

The input was the cached 11,662 × 8,746 DSCF3879 ISO6400 mosaic with shot/read 0.00128/6.5536e−6, four PyTorch CPU threads, 64-pixel overlap, fused VST inverse and automatic linear TIFF headroom. At 512 pixels, 520 tiles used the standard encoder and native DINO. At 1152 pixels, the FP16 encoder processed 88 tiles and the adaptive rule used a reduced preview for 86. These two profiles make different image-quality tradeoffs. Every restore in the primary warm 1152-pixel confirmation exceeded ten seconds, although two separate V120 control runs fell just below it. Fresh CLI restores on this frame also exceed the target. The serial/staged comparisons within each row use identical neural predictions. [Profile quality and fixed-panel results](gb10-adaptive-preview.md)

## Tile staging and memory

A pair of reusable host input and output buffers lets CUDA work on the next batch while the CPU blends the preceding one. CUDA completion events let the waiting host thread sleep. CPU accumulation follows the original tile order, including irregular final overlaps and short batches. The sidecar records pinned payload in `pinned_tile_staging_bytes`. On this frame it is 32 MiB at 512/batch four and 40.5 MiB at 1152/batch one. Peak PyTorch CUDA allocation on V120 at 1152 was 1.395 → 1.411 GB. TensorRT and the pinned host buffers have additional allocations.

Full-frame CUDA FP16 TensorRT inference selects staging when the grid needs multiple batches and matches the engine profile. Ordinary blocking copies handle ROI exports, other precision/backend combinations and unavailable pinned buffers. Frame white balance and the camera matrix transfer once. Bayer phase, batch companions, adaptive routing, output precision and highlight edits follow the same rules as the serial path. [Tiled inference implementation](../src/demosaic/inference.py)

The initial two-slot prototype used a polling completion event. At 1152 pixels, three uninstrumented V120 pairs averaged within 0.01 s of serial, even though batch-level CUDA timing showed roughly 0.4 s less idle time between forwards. Repeating the V120 check with sleeping host waits took 1.80–1.90 CPU seconds compared with 11.18–11.34 CPU seconds with polling. A separate full-frame control took 9.96 and 9.97 s with readback on the producer stream and no per-batch probes. A cold profile recorded 0.28 s in Triton’s first cache-key calculation and 0.14 s in the first group of convolutions. These startup costs explain part of the gap between warm and fresh runs.

A three-slot buffer and a tile-height GPU accumulator also ran. The GPU accumulator increased peak allocation and took 10.55 s on its second pass. Direct writes to a full pinned output used about 1.22 GB of locked host memory. [Frozen timing controls, drivers and logs](results/gb10-tile-readback-v1/evidence.tar.xz)

## Native crop checks

Two new native 160 × 160 triplets below show noisy Malvar, staged restoration and exact clean synthetic GT at the same display exposure and coordinates. The windows were selected in the preceding adaptive-preview study. Both full synthetic outputs matched serial exactly for each checkpoint and export profile. Scores in the [PSNR history](performance-history.md) cover the previously evaluated training endpoints. This change concerns transport and includes no training run. [Source canvases, recipes, hashes and all four selections per profile pair](results/gb10-tile-readback-v1/native.json)

The V120 crop removes colored noise around the chandelier. The brightest facets still blend together more than in the clean target. V120 Small, EMA `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`, 512-pixel native DINO. *A crystal chandelier in B&W.jpg* by Subhrajyoti07, CC BY-SA 4.0. GRBG ROI [600, 168, 160, 160] in source canvas [52, 272, 1600, 1152], shot/read 2e−5/1.6e−9, display ×1. [Photograph](https://commons.wikimedia.org/wiki/File:A_crystal_chandelier_in_B%26W.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0)

![Noisy chandelier, V120 Small and exact GT](images/gb10-tile-readback-v1/v120-512-native-gain-triplet.png)

Corpus keeps the window frame and narrow courses of brick. Some of the fine surface texture is smoother than in the target. Corpus 100k, EMA `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`, 1152-pixel adaptive DINO. *Puerta de Terrer, Calatayud, España, 2012-09-01, DD 01.JPG* by Diego Delso, CC BY-SA 3.0. BGGR ROI [880, 232, 160, 160] in source canvas [348, 124, 1600, 1152], shot/read 0/0, display ×1. [Photograph](https://commons.wikimedia.org/wiki/File:Puerta_de_Terrer,_Calatayud,_Espa%C3%B1a,_2012-09-01,_DD_01.JPG) · [License](https://creativecommons.org/licenses/by-sa/3.0)

![Noisy brickwork, Corpus 100k and exact GT](images/gb10-tile-readback-v1/corpus-1152-adaptive-loss-triplet.png)

## Standing GFX comparisons

Fresh full-frame outputs from both checkpoints and both listed profiles reproduced all 32 displayed 160 × 160 restorations from their earlier boards. Main DSCF3879/3880 crops cover sky, building, foliage and chain-link. DSCF3842/3835 rows cover both sides of the cab, both established noise priors and both camera JPEG references. The ISO100 captures have a different aperture and exposure, and moving subjects. They serve as qualitative references.

The main sky looks smooth. The building struts and coarse fence diamonds remain legible, while individual foliage edges merge. In the darker left cab view, there is blotchy low-frequency texture and a cyan speck. The right cab retains diagonal ridges without consistently reconstructing their crossings. Those limitations appear in the earlier matching output as well. [512-pixel V120 platform](images/adaptive-preview-v1/v120-512-main.png) · [512-pixel Corpus cab](images/adaptive-preview-v1/corpus-512-mesh.png) · [1152-pixel V120 cab](images/adaptive-preview-v1/v120-1152-mesh.png) · [1152-pixel Corpus platform](images/adaptive-preview-v1/corpus-1152-main.png)

A staged Corpus 512-pixel native-DINO DNG decoded in LibRaw to all 305,987,556 TIFF codes and Darktable produced a full-size JPEG. Eight precision, ensemble and physical-edit configurations also matched serial on full frames and corresponding ROIs. The Q2/Sony/GFX50R and fixed camera panels retain their previously published coverage. [Export and native receipts](results/gb10-tile-readback-v1/native.json) · [Cross-camera gallery](cross-camera-qualitative.md) · [Source manifest](results/gb10-tile-readback-v1/publication.json)
