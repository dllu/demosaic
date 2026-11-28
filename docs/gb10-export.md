# Faster 102 MP RAW loading and 16-bit export

The inference CLI now decodes the RAW while loading the model. The TIFF and DNG writers quantize large images on four CPU workers. On the GB10, exporting a linear TIFF and its sRGB preview saved 1.08 seconds outside restoration with V120 Small and 1.17 seconds with Corpus 100k, comparing medians. The trained weights, tile size and reconstruction were held fixed. No new command-line options are needed. [Quickstart](../README.md#setup-and-inference)

An optional FP16 first encoder stage further reduces tile-loop time at 1152 pixels for both models. At 512 pixels the same change slows V120 and speeds up Corpus. [Matched speed, fixed quality panels and both fence comparisons](gb10-encoder-precision.md)

## Complete RAW exports

Each fresh process read the cached DSCF3879 RAF (11,662 × 8,746), loaded its EMA checkpoint, restored the image with cached TensorRT FP16 engines, and wrote a native linear-camera RGB16 TIFF. The preview cases also wrote an ICC-tagged sRGB16 TIFF. All used 1152-pixel tiles, overlap 64, batch one, full DRUNet and DINO, fused VST, auto headroom and nominal ISO6400 shot/read 0.00128/6.5536e−6. The comparison uses the frozen implementation at `a90c69d2`. Each timing begins inside the CLI and ends after the image files are written. OS page-cache writes use atomic replacement without an explicit fsync.

| Checkpoint | Output | Complete export, previous → current | Restoration alone | Time outside restoration |
| --- | --- | ---: | ---: | ---: |
| V120 Small | Linear TIFF | 17.27 → 16.55 s | 13.98 → 13.97 s | 3.29 → 2.58 s |
| V120 Small | Linear + sRGB16 | 19.29 → 18.18 s | 13.95 → 13.92 s | 5.34 → 4.26 s |
| Corpus 100k | Linear TIFF | 17.60 → 16.80 s | 14.34 → 14.48 s | 3.26 → 2.32 s |
| Corpus 100k | Linear + sRGB16 | 19.75 → 18.54 s | 14.23 → 14.17 s | 5.52 → 4.35 s |

The preview rows give medians of three runs per implementation and checkpoint, alternating which implementation went first. The linear-only rows use one run per implementation. One previous V120 preview run spent 21.13 s in restoration. All runs are included. Time outside restoration is computed separately for each run before taking the median. Processing time varies on this shared machine. The ten-second restoration target remains open. [Per-run timing and output hashes](results/gb10-export-v1/timings.json)

## Where the time went

The prior V120 checkpoint setup spent 0.23 s hashing the opened checkpoint and 1.25 s constructing the model. Corpus took 0.28 and 1.24 s respectively. The loader now performs those two operations concurrently after deserialization, using the same open file for the digest even if a trainer atomically replaces the pathname. The CLI also starts reading the input while the model is being prepared. Read and setup times can overlap. The sidecar records input read, linear write and optional preview write time.

On large photos the writer divides each output strip into up to four row ranges. Images below four megapixels and narrow strips with fewer than 65,536 pixels stay serial. Workers clip, divide by headroom, scale, round to even and interleave the RGB16 samples in source order. A worker handles about 1 MiB of floating-point data at a time, or one row if it is wider. Each strip finishes before the next color transform starts. This also handles transforms that reuse their buffers. The TIFF and DNG layout, color metadata and atomic-write behavior are retained.

The table measures each writer directly using identical, restored planar FP32 input. Each entry is the median of three complete writes in one fresh process. Process peak RSS is taken before verification and includes the common input. The DNG timings cover file encoding. Darktable JPEG processing is outside this measurement.

| Restored input | Output | Write, previous → current | Peak process RSS, previous → current |
| --- | --- | ---: | ---: |
| V120 Small | Linear TIFF | 0.78 → 0.57 s | 1,706 → 1,702 MiB |
| V120 Small | sRGB16 TIFF | 1.60 → 1.43 s | 1,848 → 1,862 MiB |
| V120 Small | Linear DNG | 0.75 → 0.50 s | 1,685 → 1,686 MiB |
| Corpus 100k | Linear TIFF | 0.72 → 0.55 s | 1,706 → 1,703 MiB |
| Corpus 100k | sRGB16 TIFF | 1.72 → 1.46 s | 1,848 → 1,863 MiB |
| Corpus 100k | Linear DNG | 0.68 → 0.57 s | 1,685 → 1,686 MiB |

A second implementation prepared four complete strips concurrently. On the V120 preview it peaked at 2,030 MiB. Splitting one strip among workers held that peak to 1,862 MiB. In the RAW-normalization screen, parallel Bayer subtraction and division also ran faster, but RAW decoding already overlaps model setup. The deployed reader retains the existing arithmetic. [Frozen screen and validation programs](results/gb10-export-v1/evidence.tar.xz)

## Output verification and native crops

For both checkpoints every one of the 305,987,556 channel values matched in the linear TIFF, sRGB16 TIFF and linear DNG on DSCF3879. LibRaw independently decoded the DNG samples. TIFF and DNG tags matched, including the camera metadata, orientation and headroom. The sRGB ICC payload matched after excluding its creation timestamp. A separate check exercised every 16-bit half-code threshold and its adjacent representable floating-point values at three headrooms, with all four supported orientations. The focused tests also exercise a nonfinite last strip, interrupted writes, and a checkpoint pathname replaced during construction. [Receipts](results/gb10-export-v1/publication.json)

The six exact-reference triplets were replayed from their original synthetic mosaics. The 1152-pixel TIFF was written by both implementations, decoded, and rendered in the original native 160 × 160 ROI. Every displayed channel matched the earlier six triplets. The following examples show noisy Malvar, restored RGB16 and exact synthetic GT. Crop coordinates are relative to the source canvas. [All source identities, strengths and weaknesses](gb10-tile-geometry.md#exact-reference-crops) · [Replay measurements](results/gb10-export-v1/native.json)

V120 Small EMA `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`, Ελαφονήσι 1294 by C messier (CC BY-SA 4.0). BGGR, ROI [720,496,160,160], shot/read 0.00128/6.5536e−6, display ×1. Both writers preserve the shoreline contour and the smoothing of fine grain. [Source](https://commons.wikimedia.org/wiki/File:%CE%95%CE%BB%CE%B1%CF%86%CE%BF%CE%BD%CE%AE%CF%83%CE%B9_1294.jpg)

![Noisy shoreline, V120 Small and exact GT](images/gb10-tile-geometry-v1/v120-typical-dark-triplet.png)

Corpus 100k EMA `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`, Münsing Am Kirchberg 2 by Friedrich Haag (CC BY-SA 4.0). BGGR, ROI [1376,8,160,160], shot/read 0.00008/2.56e−8, scene exposure ×4 and display ×0.25. The rendered molding retains a warm cast. [Source](https://commons.wikimedia.org/wiki/File:M%C3%BCnsing_Am_Kirchberg_2_034_2023_04_26.jpg)

![Noisy architectural edge, Corpus 100k and exact GT at minus two stops](images/gb10-tile-geometry-v1/corpus-gain-triplet.png)

## Standing GFX comparisons

Both complete 102 MP DSCF3879 files reproduced the earlier 1152-pixel platform panels at display ×4. Sky stays smooth, foliage is soft, and the building edges and coarse fence crossings match. DSCF3880 ISO100 is an independent f/5.6 exposure with moving subjects. [V120 platform board](images/gb10-tile-geometry-v1/v120-main.png) · [Corpus platform board](images/gb10-tile-geometry-v1/corpus-main.png)

For DSCF3842 we also restored the complete 102 MP frame for each model under both the nominal ISO6400 and transferred DSCF3879 noise profiles. Each original and revised writer received the same FP32 frame. Every decoded RGB16 channel matched for all four comparisons. The rows use native left and right 160 × 160 windows at (806,6489) and (1026,6449), displayed at ×16, first nominal and then transferred. Nominal shot/read is 0.00128/6.5536e−6, transferred is 0.00146358/1.07157e−6. The boards retain the 512-pixel float comparison, both camera JPEGs and the independently exposed DSCF3835 ISO100 AHD reference. Differences in aperture, shutter time and moving subjects make these qualitative references.

Under the nominal prior, the left cab is mottled with a small blue speck and the right cab shows weak diagonals with many missing crossings. The transferred prior reveals more diagonal texture on the right in both models, while the independent ISO100 exposure shows a denser mesh. Against the previously published floating-point views the decoded TIFFs differ by at most one displayed sRGB8 code at ×16. The previous and current TIFF writers agree exactly. [V120 cab board](images/gb10-export-v1/v120-cab.png) · [Corpus cab board](images/gb10-export-v1/corpus-cab.png)

This study covers inference throughput and serialization with the two existing EMA checkpoints. The [fixed 427-photo and measured-camera history](performance-history.md) and the [Q2/Sony/GFX50R gallery](cross-camera-qualitative.md) retain their existing coverage.
