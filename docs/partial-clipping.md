# Correcting flat, partly clipped Bayer channels

Use `--partial-clipping` when a low-noise, nearly uniform highlight has a color cast and some samples of a sensor channel still lie below its clipping point. On 128 additional ISO100 photos the edit gained **0.164 dB for V120 Small and 0.134 dB for Corpus 100k**. The median change was zero. A white radio backdrop improved under both models, while a white camera backdrop turned pink. Keep the edit opt-in.

The option works in tiled inference, benchmarking and the editable DNG exporter. Supply the camera’s calibrated shot and read coefficients. For exposure edits use `--linear-headroom auto`. The older neutral-highlight edit targets white subjects when all four Bayer phases approach saturation. [Usage](usage.md) · [Neutral highlights](neutral-highlights.md)

## What the RAW can recover

In a flat patch at sensor white, normalized noise variance is approximately shot + read. If the fraction of clipped samples is p and the local noise is approximately Gaussian, the estimated pre-clipping channel mean is 1 + √(shot + read) × Φ⁻¹(p). The deficit below white among the observed samples supplies a second check. A mixture of much darker and clipped samples can have the same p and a much larger deficit.

The edit uses 16 × 16 native windows eight pixels apart, tracking each Bayer phase separately. It tapers the correction outside clipping fractions 0.25–0.75, reaching zero at 0.08 and 0.92. Windows with a mean deficit inconsistent with the estimate, or samples above 1.0001, lose support. The two green phases share their corrections. Bilinear interpolation applies the local change to the blended RGB image before output quantization. Fully clipped interiors have no direct estimate. The option bypasses ADC-only inputs and noise standard deviations below 0.0005. Its estimate depends on a calibrated sensor white level and noise prior. [Implementation](../src/demosaic/partial_clipping.py)

On the resonator photograph that motivated the study, 50.4% of the green sensor sites in the Corpus ROI reached white. Red and blue stayed measurable. Corpus predicted mean green 1.1246 against exact 1.0000. The edit brought it to 1.0003. At ISO100 on the full 1152-pixel crop V120 rose from 36.58 to 43.31 dB and Corpus from 38.09 to 43.56 dB. This photo belongs to the 12-photo panel. The 128-photo test excludes it. [Original precision comparison](gb10-encoder-precision.md#low-noise-color-on-a-white-background)

## Fixed and independent photos

Both arms use the same EMA weights, Bayer samples, noise, camera calibration, exposure and inference plan. The canonical 427-photo panel uses the existing fixed photo and camera batches and the FP16 first encoder. The 64-photo (1600 × 1152 or portrait) and 12-photo (1152 × 1152) sets use overlapping 1152-pixel tiles where needed. They also have matched ISO100 measurements with the standard 512-pixel encoder. Large-canvas and additional-photo scores decode auto-scaled RGB16 before evaluation. The fixed panel uses its existing floating-point scoring convention. [Panel provenance](gb10-encoder-precision.md#photo-and-camera-quality)

| Panel and condition | V120 before → after (dB) | Δ | Corpus before → after (dB) | Δ |
| --- | ---: | ---: | ---: | ---: |
| 427 photos, all conditions | 37.0400 → 37.0410 | +0.00100 | 37.2473 → 37.2484 | +0.00109 |
| Fixed ISO100 | 39.1207 → 39.1292 | +0.00848 | 39.3840 → 39.3851 | +0.00111 |
| Fixed ISO12800 | 33.8421 → 33.8406 | -0.00156 | 33.9273 → 33.9260 | -0.00124 |
| Fixed two-stop pull | 25.1262 → 25.1260 | -0.00018 | 25.7737 → 25.7738 | +0.00008 |
| 72 known measured CFA | 54.3129 → 54.3129 | +0.00000 | 54.3372 → 54.3372 | +0.00000 |
| 90 unseen measured CFA | 54.0081 → 54.0081 | +0.00000 | 53.9784 → 53.9784 | +0.00000 |
| 64 photos, ISO100 | 42.7374 → 42.7674 | +0.02999 | 42.9920 → 43.0086 | +0.01658 |
| Same 64, standard 512, ISO100 | 42.7554 → 42.7843 | +0.02890 | 43.0234 → 43.0402 | +0.01686 |
| 12 photos, ISO100 | 41.7931 → 42.3569 | +0.56380 | 42.2096 → 42.6683 | +0.45878 |
| Same 12, standard 512, ISO100 | 41.8789 → 42.3710 | +0.49208 | 42.2940 → 42.6691 | +0.37505 |
| 64 photos, ISO6400 | 37.8683 → 37.8731 | +0.00481 | 37.9891 → 37.9952 | +0.00604 |
| 64 photos, two-stop pull | 24.7296 → 24.7292 | -0.00045 | 25.2709 → 25.2708 | -0.00015 |
| 128 additional photos, ISO100 | 40.0210 → 40.1854 | +0.16431 | 40.3153 → 40.4497 | +0.13440 |
| Same 128, ISO100 one-stop pull | 34.6604 → 34.6649 | +0.00452 | 35.0178 → 35.0209 | +0.00316 |
| Same 128, ISO6400 | 36.3593 → 36.3636 | +0.00431 | 36.4544 → 36.4584 | +0.00393 |
| Same 128, two-stop pull | 24.3634 → 24.3630 | -0.00036 | 24.8318 → 24.8309 | -0.00098 |

The 128 new 512 × 512 crops use the standard 512-pixel TensorRT encoder, batch four, a deterministic crop and a sampled camera response per photo. The source-hash selection excludes the training manifest, fixed photo IDs and prior 16/64/12-photo evaluation groups. Exposure and noise are applied to each linear source before Bayer sampling. Every mean gives each source equal weight. The known and unseen reference-masked camera observations had zero supported windows. A camera-panel gain remains unproven.

On the additional ISO100 panel V120 Small edited 21/128 photos. Its mean change was +0.164 dB (95% photo-bootstrap interval -0.009 to +0.426). Removing the largest gain leaves +0.070 dB. Individual changes ranged from -0.59 to +12.08 dB.

On the additional ISO100 panel Corpus 100k edited 21/128 photos. Its mean change was +0.134 dB (95% photo-bootstrap interval -0.025 to +0.371). Removing the largest gain leaves +0.042 dB. Individual changes ranged from -1.45 to +11.84 dB.

At higher ISO a patch can pass the clipping-fraction and deficit checks despite variation across the subject. The [V120 ISO6400 car bumper](images/partial-clipping-v1/v120-confirmation-iso6400-loss.png) and [Corpus bumper](images/partial-clipping-v1/corpus-confirmation-iso6400-loss.png) develop a cyan patch absent from the exact target. On the two-stop pull of the rose a small magenta blotch grows. [Corpus rose comparison](images/partial-clipping-v1/corpus-confirmation-highlight-loss.png) · [Scores, ranges, intervals and counts](results/partial-clipping-v1/scores.json)

## Native exact-reference comparisons

Each triplet shows noisy Malvar, restoration with the edit, and exact clean GT at native 100%. The four-panel links add the matched baseline. Each displayed correction uses the original EMA. V120 Small SHA256 is `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`, Corpus 100k is `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. Source coordinates are in the binned linear image and crop coordinates are relative to that canvas. All panels below use display ×1 and ISO100 shot/read 0.00002/1.6e−9. The 160 × 160 window maximizes signed error change on an eight-pixel grid inside the scoring inset. [Native provenance and image hashes](results/partial-clipping-v1/native.json)

**V120 Small, Baofeng UV-5R transceiver 1.jpg**. The radio backdrop loses most of the cyan cast, with a faint trace near the top. The full crop moved from 30.23 to 42.31 dB. CFA GBRG, source canvas [36, 444, 512, 512], native ROI [344, 8, 160, 160]. Варвара Каминская, CC BY-SA 4.0. [Source](https://commons.wikimedia.org/wiki/File:Baofeng_UV-5R_transceiver_1.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0) · [Both policies](images/partial-clipping-v1/v120-fresh-gain.png)

![Noisy, edited V120 Small restoration and exact clean GT](images/partial-clipping-v1/v120-fresh-gain-triplet.png)

**Corpus 100k, Nikon Z 5 Rear View.jpg**. The camera backdrop is slightly warm at baseline and turns pink with the edit. Exact GT is white. The full crop moved from 37.84 to 36.39 dB. CFA RGGB, source canvas [38, 0, 512, 512], native ROI [8, 8, 160, 160]. Florstein (Telegram:WikiPhoto.Space), CC BY-SA 4.0. [Source](https://commons.wikimedia.org/wiki/File:Nikon_Z_5_Rear_View.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0) · [Both policies](images/partial-clipping-v1/corpus-fresh-loss.png)

![Noisy, edited Corpus 100k restoration and exact clean GT](images/partial-clipping-v1/corpus-fresh-loss-triplet.png)

**V120 Small, 2013-08-24 Chiemsee Reggae Summer - I-Jahman Levi 6285-cropped.JPG**. The concert light has a green rim. The edit restores a whiter center and retains the colored rim. The full crop moved from 41.90 to 42.85 dB. CFA GBRG, source canvas [68, 116, 1152, 1600], native ROI [704, 192, 160, 160]. Please attribute as: "Wikipedia / Tobias Klenze" (user page link optional). Remember that you must also mention the license (and link to it). So for example, if this picture is licensed under CC-BY-SA 4.0, the following is correct: Image: Wikipedia / Tobias Klenze / CC-BY-SA 4.0. The license must be a link!, CC BY 3.0. [Source](https://commons.wikimedia.org/wiki/File:2013-08-24_Chiemsee_Reggae_Summer_-_I-Jahman_Levi_6285-cropped.JPG) · [License](https://creativecommons.org/licenses/by/3.0) · [Both policies](images/partial-clipping-v1/v120-confirmation-iso100-gain.png)

![Noisy, edited V120 Small restoration and exact clean GT](images/partial-clipping-v1/v120-confirmation-iso100-gain-triplet.png)

The resonator backdrop under both policies is visible in the [V120 comparison](images/partial-clipping-v1/v120-large_native-iso100-gain.png) and [Corpus comparison](images/partial-clipping-v1/corpus-large_native-iso100-gain.png).

## Standing GFX comparisons

The complete cached DSCF3879 and DSCF3842 frames used 1152-pixel tiles, 64-pixel overlap, batch one, the FP16 encoder and automatic headroom. Each comparison decodes its own TIFF scale. The main platform uses ×4 display and the established ISO6400 shot/read 0.00128/6.5536e−6. The separate left/right cab mesh uses ×16 under both that nominal profile and the transferred profile 0.00146358/1.07157e−6. Both camera JPEGs are shown on the cab boards. The nearby ISO100 f/5.6 exposures differ in aperture, shutter speed and moving subjects and serve as independent qualitative references.

| Checkpoint | Platform | Cab mesh | Largest-change platform window at −2 EV |
| --- | --- | --- | --- |
| V120 Small | [Sky, building, foliage and fence](images/partial-clipping-v1/v120-main.png) | [Left, right and camera JPEGs](images/partial-clipping-v1/v120-mesh.png) | [Lamp](images/partial-clipping-v1/v120-bright-pull.png) |
| Corpus 100k | [Sky, building, foliage and fence](images/partial-clipping-v1/corpus-main.png) | [Left, right and camera JPEGs](images/partial-clipping-v1/corpus-mesh.png) | [Lamp](images/partial-clipping-v1/corpus-bright-pull.png) |

Every established display crop matched its baseline pixel for pixel. Both models retain smooth sky, soft leaves and the coarse diamond fence. Dark cab mottling, the small blue speck and missing crossings on the right persist. Under the transferred profile more directional texture appears. The largest-change 160 × 160 platform window on a fixed grid contains a lamp that stays pale violet in the pullback. The real captures have no exact target to establish a color improvement there.

## Full-frame cost

The implementation searches for clipped sensor sites before sending a bounded patch to the correction device. On the 102 MP GFX frames, the following medians compare three timed applications after warmup in alternating order. The input is the same decoded V120 TIFF with the same original RAW for each comparison. The full corrected FP32 arrays from both implementations matched byte for byte.

| Frame and prior | Active grid locations | Full candidate blocks | Restricted to clipped sites |
| --- | ---: | ---: | ---: |
| Platform | 19 | 102.9 ms | 81.7 ms |
| Cab, nominal | 43 | 104.7 ms | 96.4 ms |
| Cab, transferred | 46 | 108.1 ms | 99.5 ms |

| Fresh CLI process, platform | Restoration, off → on | Of which correction | End to end with linear RGB16 TIFF |
| --- | ---: | ---: | ---: |
| V120 Small | 13.71 → 13.86 s | 0.138 s | 16.14 → 16.39 s |
| Corpus 100k | 13.48 → 13.87 s | 0.146 s | 16.07 → 16.39 s |

Each standalone time is one fresh process with cached engines. The separate DNG export on Corpus 100k completed its full-resolution Darktable JPEG. LibRaw decoded all 305,987,556 DNG channel values exactly to the corrected TIFF. The [training history](performance-history.md) keeps its original checkpoint evaluation policy. The [cross-camera gallery](cross-camera-qualitative.md) now includes a separate V120 and Corpus full-frame review. [Frozen drivers and observations](results/partial-clipping-v1/evidence.tar.xz) · [Publication manifest](results/partial-clipping-v1/publication.json)
