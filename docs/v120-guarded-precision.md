# Faster V120 inference on the GB10

V120 Small restored the 101.996 MP GFX100S platform frame in **28.27 s with
FP16**, **56.33 s with highlight guarding** and **129.13 s with the previous
quickstart's autotuned FP32**. The fast path uses the same EMA checkpoint.
For closer agreement with FP32 around bright signs and lights, add
`--guard-highlights` to `--precision float16`. For a scene with many clipped
tiles, more of the runtime will be spent in FP32.

## Full-frame timing and RGB16 fidelity

Each row is one fresh CLI process reading the cached DSCF3879 ISO6400 RAF on
the same GB10. Camera-linear RGB16 is rounded once after FP32 blending.
All runs use shot/read 0.00128/6.5536e-6, tile 512, overlap 64, batch size
four, and identical origins for all 520 tiles. The guard scans the normalized
mosaic and runs each tile containing a value ≥0.98 in IEEE FP32. Consecutive
tiles of like precision can share a batch, preserving blend order.
131 tiles qualified on this input.

| Precision | Restore and blend | RAW through linear TIFF | Peak CUDA allocation | Whole-frame RMS vs untuned FP32 | RMS near saturation | Max near saturation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IEEE FP32 | 163.79 s | 167.17 s | 3.16 GB | 0 | 0 | 0 |
| IEEE FP32, cuDNN autotune | 129.13 s | 132.53 s | 3.26 GB | 0.014 | 0.058 | 1 |
| FP16 | 28.27 s | 34.05 s | 2.12 GB | 0.314 | 2.551 | 51 |
| FP16 with highlight guard | 56.33 s | 59.44 s | 3.16 GB | 0.222 | 0.053 | 2 |

Errors are in 16-bit camera-RGB codes. The near-saturation mask spans five
pixels in each direction around sensor samples at or above 0.98, covering
1,105,584 channel values. FP16 is within one code for 99.78% of all
305,987,556 values. Guarding raises that to 99.94% and brings every channel
at a near-saturated sample within one code. The largest FP16 change occurs
at the blue neon sign. The largest guarded change is 19 codes on the lit
rail. Their native shape and color look alike across policies.
[Sign, display ×1](images/v120-guarded-v1/float16-maximum.png) ·
[Rail, display ×1](images/v120-guarded-v1/guarded-maximum.png)

These single-frame timings include cold model setup in the RAW-through-TIFF
column. They exclude Python startup and the optional sRGB preview. The GPU
and host are shared, so absolute times can vary. V120 EMA checkpoint SHA256
is `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`.

A second FP16 process produced a byte-identical linear TIFF, including its
tags, and wrote a full 102 MP sRGB16 preview with an ICC profile. That run
took 31.85 s for restoration and 38.01 s through both exports. Streaming
the preview transform reduces peak host memory. [Replay receipt](results/v120-guarded-v1/replay.json) ·
[Preview memory and exact-output test](rgb16-strip-export.md#rendering-the-optional-102-mp-srgb-preview)

## Fixed photo and measured-camera panels

Standard FP16 was replayed on all 3,162 canonical batches with matching
input and V120 checkpoint hashes. The photo score averages seven conditions
and four Bayer patterns within each of 427 photographs. Measured-CFA scores
average valid crops within capture, the two captures within scene, then the
scenes. The matched archived CPU FP32 scores reproduce the published panel
means. A stratified subset also has direct CUDA FP32 controls.

| Panel | FP32 | FP16 | Difference |
| --- | ---: | ---: | ---: |
| 427 photos, sRGB PSNR | 37.04008 | 37.04012 | +0.00003 dB |
| Known cameras, four scenes | 54.31272 | 54.31284 | +0.00012 dB |
| Unseen cameras, five scenes | 54.00872 | 54.00815 | −0.00057 dB |

Across 11,956 photographic observations, 95% of absolute changes are below
0.00082 dB. The range is −0.02417 dB on the overexposed Tippelt portrait to
+0.04334 dB on the ISO100 sickle. This panel compares plain FP16. The
highlight guard has a full-frame export audit and the native checks below.
[Per-panel aggregation](results/v120-guarded-v1/means.json) ·
[Condition-level measurements](results/v120-guarded-v1/canonical.json)

## Native exact-target checks

The held-out railway crop uses shot/read 0.00256/2.62144e-5, display ×1.
The clipped dahlia uses 0.00008/2.56e-8, scene exposure ×4 and display ×0.25.
Each uses RGGB, a single 256-pixel tile, and native ROI [48,48,160,160].
The three views use identical white balance, color matrix and display
transform. The guard selects FP16 for the railway and FP32 for the dahlia.
The rail curves survive denoising while small leaves lose texture. All
three policies turn the clipped yellow-green petals orange-yellow.
Computing in FP32 for this tile reproduces V120's FP32 output, including
its mismatch to the bounded target. A later check against the original clean
scene finds yellow petals before reference-white clipping. V120 estimates
much of that color, and preserving these values improves exposure recovery
in the edited TIFF. [Pre-clipping target and export comparison](v120-linear-headroom.md#native-comparisons-against-the-pre-clipping-target).
[Crop provenance and source licenses](images/v120-guarded-v1/manifest.json)

![Railway, noisy Malvar, guarded V120 and exact GT](images/v120-guarded-v1/2047006d0bc8-iso12800-prior-triplet.png)

![Clipped dahlia, noisy Malvar, guarded V120 and exact GT](images/v120-guarded-v1/08c294851fc8-highlights-triplet.png)

## Standing GFX comparisons

The four DSCF3879 crops come from the actual full-frame TIFFs at display
×4. Thin building supports, connected chain-link crossings and a smooth
gray sky look alike across the three policies. Foliage stays soft. The
DSCF3880 ISO100 AHD rendering is an independent qualitative reference.
[Sky](images/v120-guarded-v1/main-overcast-sky.png) ·
[Building](images/v120-guarded-v1/main-building-detail.png) ·
[Foliage](images/v120-guarded-v1/main-foliage.png) ·
[Coarse fence](images/v120-guarded-v1/main-chain-link-fence.png) ·
[Capture coordinates](../configs/gfx-qualitative-20231231.json)

On the separate DSCF3842 cab, all four 512-pixel tiles of the 768-pixel
context take the FP16 route. Both 160×160 ROIs are shown at ×16. The
nominal profile (0.00128/6.5536e-6) suppresses most crossings. The transferred
DSCF3879 profile (0.00146358/1.07157e-6) shows more diagonal texture, with
mottle and many missing crossings. Both camera JPEGs and the separate
DSCF3835 ISO100 AHD rendering retain their own exposure and optics. The
real references are qualitative.
[Nominal left](images/v120-guarded-v1/mesh-nominal-fine-green-mesh-left.png) ·
[Nominal right](images/v120-guarded-v1/mesh-nominal-fine-green-mesh-right.png) ·
[Transferred left](images/v120-guarded-v1/mesh-profile3879-fine-green-mesh-left.png) ·
[Transferred right](images/v120-guarded-v1/mesh-profile3879-fine-green-mesh-right.png) ·
[Capture and JPEG coordinates](../configs/gfx-green-mesh-20231231.json)

[Publication and implementation hashes](results/v120-guarded-v1/publication.json) ·
[Frozen drivers and per-case scores](results/v120-guarded-v1/evidence.tar.xz)
