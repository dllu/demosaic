# Residual grain in native 102 MP Corpus exports

The [completed 100k native export](native-corpus-budget.md) includes fresh 100–102 MP timings, matched photo scores and native crop reviews for the trained endpoint. The measurements below retain their original checkpoint labels.

At 18,000 updates the nine-block model retains real fence directions and timber edges, but leaves more grain than full Corpus. Adding `--residual-grain` to the mixed FP16 export raises the 32-photo 102 MP sheet from **30.482 to 30.580 dB**. The binned fast preset scored 28.411 and full Corpus with scene detail scored 31.913. Against the same native model, 19/32 photos improve, with a paired 95% photo-bootstrap interval of +0.037 to +0.169 dB. The smallest change is −0.045 dB and the largest +0.698 dB. [Checkpoint and training](native-corpus-100k.md#update-18000) · [Matched photo results](results/native-corpus-100k/step018000-grain/sheet.json) · [Paired intervals and candidate comparisons](results/native-corpus-100k/step018000-grain/study.json)

## Faint texture and false crossings

The filter estimates the mean and variance of white-balanced color and intensity over neighboring 8×8 cells. Measured local variation limits shrinkage at edges. The noise floor uses 0.008 times the input shot-plus-read variance, accounting for white balance. The correction preserves half of the proposed luminance change, using the camera-to-sRGB matrix to compute luminance. It runs on native FP32 predictions before overlap blending. Zero shot and read variance bypass it. TensorRT continues to restore every Bayer site. [CPU reference](../src/demosaic/residual_grain.py) · [CUDA implementation](../src/demosaic/residual_grain_cuda.py)

| Faint ISO6400 texture, four independent noise draws | Signed true contrast | Error RMS, DN16 | Noise variance, DN16² |
| --- | ---: | ---: | ---: |
| Full Corpus | 11.69% | 11.75 | 77.91 |
| Native 18k | 13.19% | 21.23 | 427.19 |
| Native 18k with residual grain suppression | 11.67% | 15.97 | 224.83 |
| Development variant with the full luminance correction | 10.14% | 11.80 | 107.32 |

The released policy reduces variance by 47.4% and signed true contrast by 1.53 percentage points. Across the 48 contributing photos, the 95% paired interval for the contrast change is −2.43 to −0.74 points. A color-only correction preserved luminance contrast but gave up most of the benefit on dark photographs. The balance was selected after examining the faint panel and the separate exposure study below. [Production measurement, all four Bayer phases and 1,024 observations](results/native-corpus-100k/step018000-grain/response/faint.json) · [Development variants and source](results/native-corpus-100k/step018000-grain/procedures.tar.xz)

With flat shading, tapered overlaps and mixed output in both arms, 32 exact flat walls improve from 56.56 to 63.06 dB, clouds from 51.98 to 53.46, and isolated photographs from 29.87 to 30.06. The mesh-with-gaps mean rises from 44.02 to 44.17 dB. Weak wire response falls from 1.62% to 0.95%. Error inside planted gaps falls from 0.67 to 0.41 DN16, while intact-wire error rises from 28.07 to 28.26 DN16. [All material targets and native triplets](results/native-corpus-100k/step018000-grain/native.json)

On DSCF3879 the sky remains even and the coarse diamond fence remains continuous. Leaf clusters and the small building bracket still lose internal detail. On both sides of the cab, broad color patches diminish, especially under the nominal prior. The transferred right-hand crop retains a few directional marks and lacks most of the crossings visible in the independent ISO100 exposure. Both camera JPEGs were included. The Q2 crops remain soft. The Sony window outlines and GFX50R concrete seam survive. [Platform fence](results/native-corpus-100k/step018000-grain/images/main-chain-link-fence.png) · [Cab right with both JPEGs](results/native-corpus-100k/step018000-grain/images/mesh-profile3879-fine-green-mesh-right.png) · [All 14 crops, native coordinates and priors](results/native-corpus-100k/step018000-grain/native.json)

## Independent photographs and exposure

Eighteen held-out Commons sources each supply a 1152×1152 square on a 102 MP Bayer sheet. The sources were excluded from the training manifest and the original 32-photo comparison. The central 992×992 pixels per source are scored after auto-headroom RGB16 quantization and matched display exposure. The two restoration policies use the same observation in each condition.

| Condition | Mean change in PSNR | Photos improved | Worst / best |
| --- | ---: | ---: | ---: |
| Ordinary ISO100 | +0.002 dB | 12/18 | −0.002 / +0.013 dB |
| Ordinary ISO6400 | +0.039 dB | 13/18 | −0.010 / +0.155 dB |
| Three stops underexposed, ISO6400 | +0.126 dB | 16/18 | −0.048 / +0.404 dB |
| Two stops above nominal exposure | +0.0002 dB | 18/18 | +0.00002 / +0.0020 dB |

The following native 160×160 triplets show noisy Malvar, filtered restoration and exact synthetic target. Both use EMA `f4099d631862b07bb0342d3422f0dc87239afffb8a0cc2d98cea87feb1b04675`, GRBG, shot/read 0.00128/6.5536e−6, capture ×0.125 and display ×8. The local ROI starts at [496, 496] in each source canvas. [Per-photo measurements, noise seeds and footprints](results/native-corpus-100k/step018000-grain/independent/dark.json)

![Noisy bicycle detail, filtered native 18k and exact reference](results/native-corpus-100k/step018000-grain/independent/dark-0-triplet.png)

The lettering and stem remain legible. Fine finish on the black frame stays soft and the area behind the arm has less variation than the target. Canvas [456, 112, 1152, 1152], Granada, CC BY-SA 4.0. [Original cyclist photograph](https://commons.wikimedia.org/wiki/File:20180925_UCI_Road_World_Championships_Innsbruck_Women_Elite_ITT_Elisa_Longo_Borghini_850_8800.jpg)

![Noisy sabre detail, filtered native 18k and exact reference](results/native-corpus-100k/step018000-grain/independent/dark-1-triplet.png)

The sabre ring separates from the field, but red mottling remains and adjacent engraved lines merge. Canvas [49, 49, 1152, 1152], Ludo29 and Rama, CC BY-SA 3.0. [Original sabre photograph](https://commons.wikimedia.org/wiki/File:Sabre_off-EM-IMG_4739-red.jpg)

## Runtime

On the GB10 the native 1152-pixel CUDA filter took a median **0.24 ms per tile** against 16.96 ms for the development PyTorch implementation on the shared device. Fresh 102 MP exports with concurrent training and evaluation took **17.33 s** on the GFX100S platform and **19.56 s** on the H6D. The odd-origin 161×157 crops reproduced all 75,831 channel codes per RAW from those TIFFs. The isolated end-to-end comparison runs after training. [Full commands and timing](results/native-corpus-100k/step018000-grain/shared-timing.json) · [Full-frame/ROI checks](results/native-corpus-100k/step018000-grain/roi.json)

Two other inexpensive-looking corrections gave smaller gains. Increasing the model’s assumed shot and read variance by 20% gained 0.009 dB on the 32 photos and improved 14/32. A second neural pass on a quarter-resolution CFA, used only to adjust low frequencies, gained 0.008 dB on the 16 development photos and lost 0.015 dB on the remaining 16 with the best development setting. [Paired scores, scripts and candidate boards](results/native-corpus-100k/step018000-grain/procedures.tar.xz)

## Update 50,000

With flat shading, tapered overlaps, mixed FP16 output, a 16-tile native DINO limit and residual grain suppression, the 50k EMA scored **30.881 dB** across the 32 matched 102 MP photographic windows. Binned fast Corpus scored 28.411, the same nine-block architecture with all these options at 18k scored 30.580, and full Corpus with scene detail scored 31.913. The 50k EMA SHA256 is `6886307318648abfd8cec31fc0b225f740fa12c6df6ebde16e53f67552f17014`. [Deployment sheet](results/native-corpus-100k/step050000-grain/sheet.json) · [Training, 427-photo and camera panels](native-corpus-100k.md#update-50000)

On four independent ISO6400 draws per photo and Bayer phase, the filter reduced native 50k sampling variance **53.3%**, from 194.79 to 90.87 DN16². Signed faint contrast fell from 10.82% to 9.77% and RMS error from 15.92 to 12.14 DN16. Full Corpus gives 11.69% and 11.75 DN16. The colored patches around the branch boundary diminish. Both nine-block outputs lose the fine shield engravings. On the separate synthetic mesh with true gaps the corrected deployment recovers 0.93% signed weak contrast with 0.27 DN16 gap error. [Repeated draws](results/native-corpus-100k/step050000-grain/response/faint.json) · [Material results and all 14 camera windows](results/native-corpus-100k/step050000-grain/native.json)

On the independent 18-photo, full-size 1152-pixel source patches, switching on the residual grain filter gained 0.0012 dB at ISO100, 0.0260 at ISO6400, 0.0871 three stops underexposed at ISO6400 (16/18 improved), and 0.0002 two stops above nominal. At ×8 the bicycle frame lettering is legible while the green background loses fine texture. The sabre ring survives and adjacent engraved lines merge. The two 160×160 triplets below use the same sources and canvas coordinates as the 18k independent review above, GRBG, shot/read 0.00128/6.5536e−6, capture ×0.125 and display ×8. [Dark subject sources, recipes, seeds and scores](results/native-corpus-100k/step050000-grain/independent/dark.json) · [Highlight scores](results/native-corpus-100k/step050000-grain/independent/highlight.json)

![Noisy bicycle frame, native 50k with grain suppression and exact synthetic target](results/native-corpus-100k/step050000-grain/independent/dark-0-triplet.png)

![Noisy sabre, native 50k with grain suppression and exact synthetic target](results/native-corpus-100k/step050000-grain/independent/dark-1-triplet.png)

On the standing platform the corrected sky is even and the coarse diamonds remain visible. Small leaf veins and some bracket openings blur. Broad color patches on the cab diminish but the nominal left and right views still lose nearly all crossings. Under the transferred prior, faint right-hand diagonal marks survive. The Q2 blue surfaces stay soft, Sony windows keep their outlines, and the GFX50R concrete seam remains legible. Both ISO100 photographs and the two cab JPEGs are qualitative references. [Platform and independent cameras](results/native-corpus-100k/step050000-grain/native.json) · [Right cab, transferred conditioning](results/native-corpus-100k/step050000-grain/images/mesh-profile3879-fine-green-mesh-right.png)
