# Faster FP32 Malvar interpolation on the GB10

V120 Small restored the 102 MP GFX100S platform frame in **12.52 s** and Corpus 100k in **12.68 s** with the 1152-pixel throughput profile. Reading and interpolating the packed Bayer samples in one CUDA kernel reproduced the fixed photo and camera scores, the full-frame tile predictions and the RGB16 exports. The new path is automatic for eligible stabilized TensorRT inference when Triton is installed.

The optional [adaptive DINO preview](gb10-adaptive-preview.md) trades a small change in output for further speed on the same two profiles.

## Full-frame speed

The input is the cached 11,662 × 8,746 DSCF3879 ISO6400 capture. Both arms use the same EMA weights, DINO and DRUNet plans, full context on every tile, 64-pixel overlap, fused VST inverse and shot/read 0.00128/6.5536e−6. The 1152-pixel profile uses the FP16 encoder and the 512-pixel profile uses standard encoder precision.

| Checkpoint | Tile / batch | Paired GPU forward, s | Reduction (95% interval) | Standalone restore, s | RAW through linear TIFF, s |
| --- | --- | ---: | ---: | ---: | ---: |
| V120 Small | 1152 / 1 | 11.35 → 11.10 | 2.2% (1.9%–2.6%) | 12.83 → 12.52 | 15.23 → 14.99 |
| V120 Small | 512 / 4 | 14.56 → 14.24 | 2.2% (2.0%–2.4%) | 16.48 → 16.33 | 18.89 → 18.84 |
| Corpus 100k | 1152 / 1 | 11.55 → 11.27 | 2.4% (2.1%–2.6%) | 13.09 → 12.68 | 15.67 → 15.24 |
| Corpus 100k | 512 / 4 | 14.35 → 14.03 | 2.3% (2.1%–2.5%) | 16.38 → 16.30 | 18.87 → 18.88 |

Each arrow goes from dense to fused interpolation. The paired comparison times every batch with CUDA events, alternating the arm order after two warm-ups. Intervals resample blocks of five consecutive batches on this frame. The last two columns average two separate CLI invocations per arm with cached plans and four PyTorch CPU threads. Restore includes setup inside the tile loop, readback, blending and normalization. End-to-end includes RAW decode, checkpoint setup and TIFF writing. At 1152 pixels the PyTorch allocator peak was 1.391 GB for dense and 1.395 GB for fused interpolation. At 512 pixels the paired forwards were faster for both models. The mean standalone restore changed by -0.16 s for V120 and -0.08 s for Corpus. Including TIFF export, Corpus at 512 pixels took 0.01 s longer on average. Two CLI trials per arm limit the precision of these wall-clock differences. The 100 MP ten-second target remains open. [Individual runs, tile intervals and engine identities](results/fused-malvar-v1/scores-and-timing.json)

The first V120 1152-pixel dense CLI control redirected the interpolation callable and its sidecar retained the availability bit. The independent dense repeat explicitly cleared the dispatch and that bit. Both control TIFFs were compared with the archived dense export sample by sample.

## Where the time went

Malvar-He-Cutler interpolation uses four 5 × 5 filters supported on thirteen Bayer sites. The stabilized model interpolates a white-balanced camera preview for DINO and a separate stabilized mosaic for DRUNet. The kernel reads the four packed phases with their actual strides, reflects coordinates at the visible tile edges, and selects the red, green or blue response by sensor phase. It accumulates the nonzero coefficients in the original FP32 order and uses round-to-nearest FP32 division for white balance. This removes the padded full-resolution mosaic, dense phase masks and intermediate filter images from these calls. Training, FP32 highlight-guard tiles and eager execution use the original interpolation. [Implementation](../src/demosaic/malvar_cuda.py)

In a separate 20-repetition microbenchmark, a white-balanced 1152-pixel interpolation took 1.55 ms with the original implementation and 0.12 ms with the fused kernel. On twelve separated V120 batches at that size, the two fused interpolations together averaged 0.21 ms of a 126.96 ms forward. The DRUNet engine averaged 89.06 ms and DINO with its fusion pyramid averaged 26.16 ms. These are warm GPU measurements on one camera and device. [Frozen profiling and comparison drivers](results/fused-malvar-v1/evidence.tar.xz)

## Fixed scores and native comparisons

The standard-encoder FP16 TensorRT panel matched all 12,566 individual scores and 1,772 highlight recovery observations per checkpoint, including the synthetic controls. The primary photo mean uses the 427 photographs. The known and unseen panels contain 72 and 90 masked sensor measurements respectively. Both models use existing EMA weights and the [training endpoint history](performance-history.md) retains its original scoring policy.

| Checkpoint | 427 photos, dB | Two-stop highlight pull, dB | Known cameras, dB | Unseen cameras, dB |
| --- | ---: | ---: | ---: | ---: |
| V120 Small | 37.04002 | 25.12629 | 54.31309 | 54.00810 |
| Corpus 100k | 37.24729 | 25.77506 | 54.33715 | 53.97837 |

Six freshly rendered noisy/restored/GT triplets matched the earlier panels in every displayed channel after the same linear RGB16 quantization and decode. All panels use native 160 × 160 pixels, identical ROI and display treatment within each comparison. The real camera region checks reproduced all 9,437,184 RGB16 values in twelve Q2, Sony a7R II and GFX50R exports. Eight inference configurations covered FP32 and BF16 fallback, read-noise-only inference, the highlight guard, clipped-context routing, dihedral8, ADC detail and optional highlight edits. A separate mixed-noise batch checked per-image routing. [Crop provenance, conditioning and export checks](results/fused-malvar-v1/native.json) · [Three-camera gallery](cross-camera-qualitative.md)

The shoreline is distinct, while its fine sand texture is smoothed. V120 Small EMA `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`. Ελαφονήσι 1294.jpg by C messier. The BGGR ROI is `[720, 496, 160, 160]` within binned source canvas `[142, 52, 1600, 1152]`. Shot/read `0.00128/6.5536e-06`, scene exposure ×1, display ×1. [Original photograph](https://commons.wikimedia.org/wiki/File:%CE%95%CE%BB%CE%B1%CF%86%CE%BF%CE%BD%CE%AE%CF%83%CE%B9_1294.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)

![Noisy Malvar, V120 Small with fused interpolation, exact synthetic target](images/fused-malvar-v1/v120-iso6400.png)

The two-stop pull restores the architectural curve, with a warmer surface than the target. Corpus 100k EMA `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. Münsing Am Kirchberg 2 034 2023 04 26.jpg by Friedrich Haag. The BGGR ROI is `[1376, 8, 160, 160]` within binned source canvas `[456, 314, 1600, 1152]`. Shot/read `8e-05/2.56e-08`, scene exposure ×4, display ×0.25. [Original photograph](https://commons.wikimedia.org/wiki/File:M%C3%BCnsing_Am_Kirchberg_2_034_2023_04_26.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)

![Noisy Malvar, Corpus 100k with fused interpolation, exact synthetic target](images/fused-malvar-v1/corpus-highlight.png)

## Standing GFX checks

The fused run reproduced every displayed channel on 32 native crops across the two checkpoints and tile sizes. Twenty-four crops also matched the corresponding full-frame RGB16 samples. The eight remaining 512-pixel cab crops use the established full-grid display reference. On DSCF3879, the sky stays smooth and the coarse diamond fence and building edges survive, while leaves lose texture. On DSCF3842, dark mottling and a small blue speck remain on the left. The right cab has incomplete crossings and shows diagonal background texture under the transferred noise prior. The [platform and cab boards](gb10-bayer-inputs.md#standing-gfx-comparisons) show these pixels with the independent ISO100 RAFs and both cab camera JPEGs. The platform is displayed at ×4, the cab at ×16 under both the nominal and transferred priors. Different aperture, exposure and movement limit the references to qualitative comparison.

The partly clipped Corpus 100k DNG also reproduced all 305,987,556 LibRaw-decoded RGB16 values in the previous edited TIFF, and Darktable exported a full-resolution JPEG. [Partial-clipping quality](partial-clipping.md) · [Publication hashes](results/fused-malvar-v1/publication.json)
