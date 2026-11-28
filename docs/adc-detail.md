# Recovering detail from ADC-only Bayer samples

Use `--adc-detail --shot 0 --read 0` on simulated or otherwise known ADC-only mosaics. On the fixed 427-photo ADC condition, this gains **0.233 dB with V120 Small** and **0.194 dB with Corpus 100k**. The stronger result for these inputs is Corpus 100k at **38.574 dB**. V120 remains the general noisy-camera recommendation. Both TIFF inference and editable DNG export support the option. [Model choices](current-model.md) · [Machine scores](results/adc-detail-v1/summary.json)

For this option, keep 512-pixel tiles when detail is the priority. Enlarging the tile to 1152 reduces mean ADC-detail PSNR by 0.098 dB for V120 and 0.080 dB for Corpus on 64 held-out photos. [Larger-canvas measurements](gb10-tile-geometry.md#photo-quality)

## Photo quality

Each row compares the same EMA, full-resolution DRUNet and frozen DINOv3 with cached TensorRT FP16. Scores average rendered sRGB PSNR over photos, with the outer eight pixels excluded. The fixed panel averages all four Bayer orders within each photo. Each varied-camera test uses one deterministic camera, white balance and Bayer order per photo. Intervals resample whole photos 5,000 times.

| EMA | ADC-only photos | Ordinary dB | ADC detail dB | Paired gain, 95% interval | Sources improved |
| --- | --- | ---: | ---: | ---: | ---: |
| V120 | Fixed 427 | 37.918 | 38.151 | +0.233 [0.215, 0.251] | 405/427 |
| V120 | Separate 96 | 36.973 | 37.204 | +0.231 [0.186, 0.278] | 87/96 |
| V120 | Fresh 96 after flat-field fix | 37.668 | 37.938 | +0.270 [0.204, 0.348] | 92/96 |
| Corpus 100k | Fixed 427 | 38.380 | 38.574 | +0.194 [0.179, 0.208] | 407/427 |
| Corpus 100k | Separate 96 | 37.716 | 37.904 | +0.188 [0.154, 0.225] | 88/96 |
| Corpus 100k | Fresh 96 after flat-field fix | 38.198 | 38.410 | +0.211 [0.159, 0.271] | 91/96 |

On the fixed panel, V120 improves rendered gradient MAE from 0.009118 to 0.009055 and camera-linear RMS from 470.14 to 468.17 DN16. Corpus improves from 0.008691 to 0.008642 and from 450.27 to 448.35 DN16. **Chroma is the main tradeoff.** Mean chroma MAE rises from 0.006141 to 0.006153 with V120 and from 0.005852 to 0.005860 with Corpus. Replacing only the measured channel improves all 427 fixed source means, by 0.216 and 0.167 dB respectively. It gains less on the varied-camera panel. The largest losses from the shipped policy on the separate 96 are 0.511 and 0.261 dB, both on the tower stairs pictured below.

We selected white-balanced color ratios, their regularization and spatial support on 24 validation photos. Six of those appear in the fixed 427. Both groups of 96 are disjoint from the fixed panel, development group and each other. The selection excludes the expanded training manifest by source ID and cached pixel hash. The fresh 96 were reserved after diagnosing the flat-color artifact. Each fixed-panel ordinary PSNR was checked against the previous TensorRT receipt. These are inference measurements on the ADC-only slice. The model-version chart reports the full seven-condition benchmark. [Evidence and checkpoint bindings](results/adc-detail-v1/publication.json) · [Frozen drivers and per-photo results](results/adc-detail-v1/evidence.tar.xz)

## Measured detail, flat color and ambiguity

After overlap blending, the correction adds the measured Bayer residual to the two missing colors. For predicted camera color `p`, white balance `w` and measured channel `c`, form `L = max(p*w, 0)`. The slope for channel `j` is `clip((L[j]+0.025)/(L[c]+0.025), 1/8, 8) * w[c]/w[j]`. Set the measured channel exactly to the observed value. Samples at or beyond the one-DN16 margins retain all three predicted channels. The model uses its ordinary trained weights throughout.

The initial ratio rule amplified channel error on smooth, highly saturated colors. The final rule looks for nine neighboring 2×2 cells with identical codes in each phase, matching green phases, and four uncensored values. It fills the central cell from that local measured RGB triplet. This requires a complete 6×6 sensor neighborhood. The outside cell ring and any incomplete edge cells retain the ratio estimate. A genuinely periodic two-pixel pattern can give the same Bayer observations as a uniform color, so its missing colors remain ambiguous.

| 588 constant-color/CFA cases, central 160×160 | Mean maximum channel bias, DN16 | Worst bias, DN16 | Mean centered spatial RMS, DN16 |
| --- | ---: | ---: | ---: |
| Ordinary V120 | 6.53 | 59.29 | 2.85 |
| V120 with ratio alone | 12.24 | 212.24 | 11.52 |
| Ordinary Corpus 100k | 4.90 | 42.42 | 2.24 |
| Corpus with ratio alone | 8.11 | 100.71 | 8.35 |
| Either EMA with ADC detail | **0.395** | **0.516** | **0.000** |

On the separate faint rendering of all 427 photos, the simulation retains 2.5% of the original color variation. The weakest nonquiet band covers 15,008 native 16×16 blocks across 326 sources. V120's signed response rises from **0.812 to 0.963** and its error falls from **2.426 to 2.382 DN16 RMS**. Corpus rises from **0.777 to 0.956**, with error falling from **2.431 to 2.322**. All five contrast bands improve in RMS for both models. For a calibrated faint simulation, earlier V120 ADC-bin projection achieved a lower weakest-band error of 1.900 DN16 under its own precision policy. [Faint-panel method and ADC-bin comparison](full427-faint-adc.md)

Half-resolution guidance followed by native Bayer correction lost 5.05 dB on the ordinary fixed ADC panel for V120 and 5.32 dB for Corpus. Omitting DINO and using the ratio also underperformed the full guide for both models. On the separate 96 it pushed Corpus 0.026 dB below the ordinary uncorrected baseline.

## Native comparisons

These 100% crops use the same central ROI `[48,48,160,160]` in a 256×256 bin-four source crop, simulated exposure ×1, 16-bit ADC, black fraction 0.03, shot/read 0/0 and display ×1. Each triplet shows the observed Malvar preview, the corrected linear RGB16 TIFF decoded with its own headroom, and exact simulated GT. The rendering uses the same camera matrix, white balance and sRGB transfer for all columns. The two representative subjects were the first two photos in the separate group. We also show its largest PSNR loss.

**Dourbie valley, BGGR.** The wooded slope and sunlit foreground keep their distinct textures. The correction is subtle at native scale. Very fine foliage still merges relative to GT. Source by Père Igor, CC BY-SA 4.0. [Original and attribution](https://commons.wikimedia.org/wiki/File:Dourbie_vall%C3%A9e_Millau_belv%C3%A9d%C3%A8re_D809.jpg) · [V120 before/after](images/adc-detail-v1/v120-first-comparison.png)

![Valley, ADC Malvar, corrected V120, exact GT](images/adc-detail-v1/v120-first-triplet.png)

**Oberhof luge portrait, BGGR.** The eye and eyelashes retain fine structure, and cheek texture remains smoother than the reference. Source by Steffen Prößdorf, CC BY-SA 4.0. [Original and attribution](https://commons.wikimedia.org/wiki/File:2024-12-15_Ebersp%C3%A4cher_Luge_World_Cup_Oberhof_STP_3248.jpg) · [Corpus before/after](images/adc-detail-v1/corpus-second-comparison.png)

![Portrait, ADC Malvar, corrected Corpus 100k, exact GT](images/adc-detail-v1/corpus-second-triplet.png)

**Nallikari tower, GRBG.** The bright stair edges, dark shadow and pale wall remain easy to locate. The repeating thin treads have residual edge and color errors. Each model's score falls on this scene. Source by Estormiz, CC0. [Original and attribution](https://commons.wikimedia.org/wiki/File:Nallikari_tower_Oulu_20140427.JPG) · [Corpus comparison](images/adc-detail-v1/corpus-loss-comparison.png)

![Tower stairs, ADC Malvar, ordinary V120, corrected V120 and exact GT](images/adc-detail-v1/v120-loss-comparison.png)

The V120 EMA SHA256 is `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb` and the Corpus 100k EMA is `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. Both receipts include source coordinates, simulation seeds, WB, matrix, scales, license and hashes of TIFFs and displayed panels. [V120 crop provenance](results/adc-detail-v1/v120-native.json) · [Corpus crop provenance](results/adc-detail-v1/corpus-native.json) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Throughput and export

On the GB10 host, the bounded four-worker CPU correction took **0.329 s** on a synthetic 11662×8746 frame, versus **1.018 s** for the serial implementation. The medians cover three passes per implementation, excluding fixture creation, copying and hashing. All six float32 outputs had the same SHA256. Threads operate on disjoint output rows and read the neighboring sensor cells across row boundaries. Small images run in one thread.

With cached TensorRT FP16, a warmed V120 restored the 102 MP RGGB fixture in 17.72 and 17.96 s with the option off, and 18.12 and 18.17 s with it on. Four passes ran in off/on/on/off order at 512-pixel tiles, 64 overlap, batch four. Correction itself took 0.28–0.29 s. These restore timings exclude input decode and TIFF write.

A full V120 CLI restoration of that fixture preserved **all 101,989,706 eligible measured sites** at their expected RGB16 code with automatic headroom. The fixture repeats the first valley source in a linear identity camera for a reproducible throughput check. TIFF and DNG receipts record whether the user requested the policy, whether it ran and its elapsed time. Estimated profiles bypass it, including an estimated zero pair. [Export verification](results/adc-detail-v1/publication.json)

## Standing GFX comparisons

We ran both checkpoints with the option enabled on cached DSCF3879 at the nominal ISO6400 coefficients. **All 305,987,556 RGB16 channel codes matched** the earlier same-checkpoint TIFF for each model, with identical headroom. The sky is smooth, building edges and coarse fence diamonds remain visible, and foliage still loses leaf separation. [V120 standing crops](v120-tensorrt.md#standing-gfx-scenes) · [Corpus standing crops](v120-tensorrt.md#corpus-100k)

On the separate DSCF3842 cab mesh, both left/right ROIs under the nominal and transferred DSCF3879 noise profiles reproduced every previously rendered RGB8 code at ×16. With both camera JPEGs and the independent DSCF3835 ISO100 AHD reference in view, the nominal crop retains dark mottling and incomplete crossings. The transferred profile shows more diagonal structure, especially on the right. The ISO100 exposures differ in aperture and shutter speed and serve as qualitative references. This inference study used only the cached protected inputs for review. Q2, Sony and GFX50R coverage remains as recorded in the [cross-camera gallery](cross-camera-qualitative.md).
