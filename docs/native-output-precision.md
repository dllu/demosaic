# Native output precision and clipped 102 MP photos

The [completed 100k native export](native-corpus-budget.md) includes fresh 100–102 MP timings, matched photo scores and native crop reviews for the trained endpoint. The measurements below retain their original checkpoint labels.

The nine-block 5k EMA scores **30.284 dB** on the 32-photo 102 MP sheet with an FP16 output convolution, tapered overlaps and flat shading. Fast Corpus scored 28.411 dB and full Corpus with scene detail scored 31.913 dB. Six of eight measured launches of the mixed output prototype finished below ten seconds. The two deliberately saturated frames with every DINO preview at native resolution took 10.50 and 10.56 s. [Matched native training results](native-corpus-100k.md#update-5000) · [Launch times](results/native-corpus-100k/step005000-precision/mixed-output-timing.json)

## What changes in the export

`--trt-mixed-output` adds the native skip in FP32, rounds the features and weights to FP16 for the final 3×3 convolution, and accumulates into FP32. The default output layer still uses ordered FP32 arithmetic. Both paths keep the sensor transforms, blending and 16-bit quantization in FP32 or higher precision. This option reuses the cached TensorRT plans.

On four full-size TIFFs, changing the output convolution alone changed the average linear channel value by **0.10–0.97 DN16**. The largest individual change was 22 DN16. Across the 14 standing GFX, Q2, Sony and GFX50R crops, 6,925 displayed channel values changed by one 8-bit code. The main fence diamonds, grainy foliage, weak building-bracket holes and missing individual cab crossings look alike in both precision modes. Four odd-origin ROIs in the released implementation reproduced every one of the 75,831 tested codes per RAW from the corresponding mixed-output full TIFF. [Full-frame differences and exact material scores](results/native-corpus-100k/step005000-precision/summary.json) · [ROI checks](results/native-corpus-100k/step005000-precision/production-roi.json) · [Platform fence](results/native-corpus-100k/step005000-precision/images/main-chain-link-fence.png) · [Cab with AHD and both JPEGs](results/native-corpus-100k/step005000-precision/images/mesh-nominal-fine-green-mesh-right.png)

| Cached RAW, 5k mixed output with both corrections | Fresh full TIFF launches |
| --- | ---: |
| GFX100S ISO6400 platform | 9.31, 9.33 s |
| Hasselblad H6D-100c | 9.44, 9.85 s |
| Public GFX100S with synthetic 4× digital gain | 9.79, 9.83 s |
| Same exposure with synthetic 32× digital gain | 10.50, 10.56 s |

These times include startup, decoding and closing a full-resolution linear TIFF on the GB10. They use warmed plan and kernel caches. The prototype and the released option perform the same dot product. Fusing the entire output layer into TensorRT raised the largest code difference to 445 DN16 and lowered the wall panel by 0.48 dB. Enlarging the tiles to 1472/16 or 1504/48 lowered the full-frame photo sheet by approximately 0.025 dB. The larger-grid timings overlapped graphics work, and another graphics application started during the fused-output timing series. [Inputs, implementations, timings and native comparisons](results/native-corpus-100k/step005000-precision/procedures-and-outputs.tar.xz)

## A bounded semantic preview for bright frames

Add `--trt-preview-limit 16` to `--native-speed` to use half-resolution DINO features throughout images where more than 16 tiles would request a full-resolution preview. The restoration trunk still receives every Bayer sample. The limit counts batch companions across the full grid, including for a cropped export. The platform, H6D and all 14 standing native crops retained identical pixels when changing the preview policy alone. On the two digitally amplified files it reduced full-resolution preview calls from 35 and 88 to zero.

On an independent 102 MP test, each of 18 held-out photographs supplied a full 1152-pixel square of exact synthetic reference. The same photos were tested at +1 and +2 EV. Sources were excluded from the training cohort and from the earlier 32-photo highlight study. The table uses the central 992×992 scored region of each source at its native sampling. Both policies used the ordered output convolution.

| Sensor exposure and TIFF headroom | Adaptive preview | Limited preview | Worst / best photo change |
| --- | ---: | ---: | ---: |
| +1 EV, auto | 31.560 dB | 31.642 dB | −0.039 / +0.506 dB |
| +2 EV, auto | 26.732 dB | 26.957 dB | −0.180 / +0.696 dB |
| +1 EV, unity | 31.633 dB | 31.635 dB | −0.016 / +0.016 dB |
| +2 EV, unity | 27.279 dB | 27.281 dB | −0.057 / +0.042 dB |

With auto headroom, 14/18 photos improved at +1 EV and 16/18 improved at +2 EV. Individual bright regions can change substantially. On the 32× stress TIFF, switching previews altered individual sensor-linear values by up to 11,023 DN16. The earlier single-tile study also had individual 160-pixel crops that lost up to 1.41 dB. On the shared GPU, the combined mixed-output and limited-preview export took 14.39–14.98 s while full training continued. The single-process timing of that combination on an idle GPU is pending. [Independent photo results and output differences](results/native-corpus-100k/step005000-precision/summary.json) · [Shared-device launches](results/native-corpus-100k/step005000-precision/integrated-shared-timing.json) · [Earlier highlight study](native-corpus-deployment.md#fresh-launch-decoding-and-clipped-exposures)

Both triplets show noisy Malvar, limited preview and exact synthetic target at 100%. The EMA is `27a469ec1d86915dd870c7e4ee0f25e394e920885e1e8cda89ea179dfca989bd`. Both use GRBG and shot/read 0.00128/6.5536e−6. The restored columns simulate auto-headroom linear RGB16 storage before rendering. In the cyclist crop, both policies keep the frame lettering legible and lose fine variation on the green background. The arm color differs from the target. The sabre ring survives while some engraved lines blend together.

![Noisy cyclist, bounded preview and exact target at +1 EV](results/native-corpus-100k/step005000-precision/images/photo-0-2x-triplet.png)

Granada, CC BY-SA 4.0. Binned source canvas [456, 112, 1152, 1152], ROI [496, 496, 160, 160] within it, capture ×2 and display ×0.5. [Original cyclist photograph](https://commons.wikimedia.org/wiki/File:20180925_UCI_Road_World_Championships_Innsbruck_Women_Elite_ITT_Elisa_Longo_Borghini_850_8800.jpg)

![Noisy sabre, bounded preview and exact target at +2 EV](results/native-corpus-100k/step005000-precision/images/photo-1-4x-triplet.png)

Ludo29 and Rama, CC BY-SA 3.0. Binned source canvas [49, 49, 1152, 1152], ROI [496, 496, 160, 160] within it, capture ×4 and display ×0.25. [Original sabre photograph](https://commons.wikimedia.org/wiki/File:Sabre_off-EM-IMG_4739-red.jpg)

The flat-shading pass now transfers its fitted 8×8 grid to the host and updates supported strips of the CPU RGB image. This removes a round trip of about 1.22 GB of RGB data in each direction on a 102 MP file. Sixteen full TIFFs on the H6D, X2D, platform and cab matched across the two implementations. A separate 16-launch reader comparison on the platform, H6D and two stressed DNGs also preserved every TIFF pixel. The stage timings varied under concurrent work. [Paired timings, source identities and TIFF hashes](results/native-corpus-100k/step005000-precision/summary.json)

Padding the input mosaic now copies the visible RAW once and extends only its two borders, preserving the Bayer phase of each new pixel. This removes a 390 MiB intermediate on the GFX100S. Median padding time across six paired trials fell from 112 to 17 ms on the GFX100S, from 124 to 15 ms on the H6D and from 109 to 16 ms on the GFX100RF. Every padded FP32 mosaic matched. The complete mixed-policy 5k TIFFs on the GFX100S and H6D also matched byte for byte. [Measurements, TIFF hashes and reproduction scripts](results/native-corpus-100k/bayer-padding/summary.json)
