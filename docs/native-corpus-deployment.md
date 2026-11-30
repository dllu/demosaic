# Native Corpus deployment on 100 MP cameras

The [completed nine-block 100k model](native-corpus-budget.md) has fresh 100–102 MP timings and photographic comparisons. The development measurements below use their named progress checkpoints.

The 5k checkpoint uses all four Bayer samples throughout each image. Its 1152/64 mixed-precision profile gains 1.85 dB over fast Corpus on the full-frame photographic sheet. At ×16 display exposure, the cab images reveal straight discontinuities at the boundaries between neighboring neural predictions. The learned colors differ between tiles and the previous Hann blend gives the outermost pixel nearly 40% weight at a typical boundary. [Training, checkpoint location and matched controls](native-corpus-100k.md#update-5000)

## Tile seams and flat shading

Add `--feather-overlap` to taper the outer 16 pixels, or half the overlap when it is narrower. This keeps the same neural predictions and changes only their blending weights. On two 160-pixel real cab crops the average green jump along the vertical boundary at x=1088 fell from **24.69 to 6.85 DN16**, and along the horizontal boundary at y=6592 from **14.79 to 3.00 DN16**. The straight color steps fade in the rendered crops. The nominal and transferred profiles still miss most individual fine wires. [Full-export measurements](results/native-corpus-100k/step005000-feather/comparison.json) · [Matched right cab with AHD and both JPEGs](results/native-corpus-100k/step005000-feather/images/mesh-nominal-fine-green-mesh-right.png)

A controlled test placed one saturated light in just one of two overlapping native tiles. The tiles shared the same noisy RAW and exact photographic or smooth-cloud target throughout the scored 128×640 region. We compared edge widths on 16 photographs and 16 procedural clouds, then used the chosen 16-pixel taper on 16 more of each. The held-out mean RMS error of the gradient across the two boundary columns fell from 27.42 to 6.81 DN16 on clouds and 217.80 to 210.13 on photographs. Display PSNR over the whole region gained 0.091 and 0.015 dB respectively. [Development](results/native-corpus-100k/step005000-feather/seam-development.json) · [Reserved observations and results](results/native-corpus-100k/step005000-feather/seam-holdout.json)

Using `--native-speed --feather-overlap --flat-shading`, the full 102 MP photo sheet reaches **30.284 dB**. On the separate 32-case material panels, flat walls gain 7.99 dB and clouds gain 3.61 dB against the plain native 5k checkpoint. Photographic scores on those isolated 768-pixel inputs stayed level. Platform sky detrended green RMS drops from 15.43 to 2.82 DN16. The challenge remains the main fence background, tiny building openings and the separate cab mesh. [Full photo sheet](results/native-corpus-100k/step005000-feather/sheet.json) · [Both standing GFX families and six Q2/Sony/GFX50R windows](results/native-corpus-100k/step005000-feather/native.json)

These native 160×160 triplets show noisy, restored and exact pixels. For Almaty use source canvas [246, 88, 768, 768], ROI [286, 295, 160, 160]. For Handorf use [250, 78, 768, 768], ROI [299, 314, 160, 160]. Both use 5k EMA SHA256 `27a469ec1d86915dd870c7e4ee0f25e394e920885e1e8cda89ea179dfca989bd`, GRBG, shot/read 0.00128/6.5536e−6, capture exposure ×0.125 and display ×8. The brick courses remain uneven beneath the round window. [Sources, credits and matched controls](native-corpus-100k.md#first-1000-updates)

![Almaty with tapered tiles and corrected shading](results/native-corpus-100k/step005000-feather/images/sheet-0.png)

![Handorf with tapered tiles and corrected shading](results/native-corpus-100k/step005000-feather/images/sheet-1.png)

## Fresh launch, decoding and clipped exposures

At 1152/64, the 5k checkpoint with both corrections wrote eight RGB16 TIFFs from four GFX100S RAWs in **9.25–10.35 s**, with six below ten seconds. Without the two corrections, the same four files took **8.98–9.37 s** across eight exports. The flat-field fit accounts for most of the extra work. Timings include process startup, cached engines, RAW decoding and TIFF close on the GB10. [With corrections](results/native-corpus-100k/step005000-feather/timing.json) · [Plain native](results/native-corpus-100k/step005000/timing.json)

The CLI starts the RAW reader before loading Torch. Across eight paired launches, overlapping startup saved a mean 0.110 s and a median 0.079 s. The linear TIFF pixel hashes matched in every pair. This test includes two real captures and two deliberately amplified Bayer DNGs made from the public daylight exposure. At 4× digital gain, 35/88 DINO tiles used native resolution. At 32×, all 88 did. The latter took 10.99–11.05 s with overlapped startup. Both DNGs are stress inputs. [Per-process times, engine calls and pixel hashes](results/native-corpus-100k/step005000-feather/startup-comparison.json) · [Input derivation and hashes](results/native-corpus-100k/step005000-feather/exposure-stress.json)

On 32 exact photographs each at +1 and +2 EV, using the reduced semantic preview everywhere changed mean recovery by −0.020 and +0.126 dB. Individual changes ranged from −1.41 to +2.02 dB. Changing the model's physical normalization without retraining also gave mixed results. Anchoring to sensor black and white lowered the 102 MP sheet from 30.264 to 29.325 dB. Using the 0.1% and 99.9% tile percentiles gave 30.271 dB. The measurements use identical 5k EMA weights. [Exact highlight observations](results/native-corpus-100k/step005000-feather/highlight-quality.json) · [Frozen procedures and normalization scores](results/native-corpus-100k/step005000-feather/sources.tar.xz)

Black subtraction and sensor-white normalization now run in 32-row strips, with four CPU workers for large RAWs. Four alternating pairs per cached file reduced median RAW reading time from 1.711 to 1.502 s on the H6D, from 0.526 to 0.415 s on the GFX100S and from 0.428 to 0.239 s on the GFX100RF. Every normalized FP32 pixel and metadata field matched the prior reader, including negative samples and distinct per-phase black levels. These measurements end when LibRaw closes. The end-to-end timings below predate this change. [Source hashes, 24 complete RAW reads and isolated normalization timings](results/native-corpus-100k/raw-normalization/cameras.json) · [Replay procedures](results/native-corpus-100k/raw-normalization/procedures.tar.xz)

## Additional 16-bit cameras

Five public camera RAWs contributed ten more full-size TIFF exports with both corrections. The two X2D captures are closely related views. The per-RAW shot/read fit was identifiable on the H6D and X2D files. The CFV lacked enough intensity variation and the GFX100RF lacked enough flat patches, so their timing uses the stated nominal ISO-scaled conditioning. The installed LibRaw returned an all-zero color matrix for the GFX100RF. The reader now uses LibRaw's camera-specific calibrated values when that exact model returns zero, including in its exported XYZ metadata. [Public source URLs, licenses, hashes and noise estimates](results/native-corpus-100k/step005000-public/inputs.json) · [LibRaw calibration table](https://github.com/LibRaw/LibRaw/blob/4ebe3c74767b979d35736d8de029a9ccf594acd3/src/tables/colordata.cpp#L425-L426)

| RAW | Linear RGB16 dimensions | Fresh launches |
| --- | --- | ---: |
| Hasselblad H6D-100c, 2425 | 11,608 × 8,708 | 10.16, 10.01 s |
| Hasselblad X2D 100C, 6565 | 11,664 × 8,750 | 9.49, 9.43 s |
| Hasselblad X2D 100C, 6567 | 11,664 × 8,750 | 9.41, 9.42 s |
| Hasselblad CFV 100C, 7782 | 11,664 × 8,750 | 9.18, 9.38 s |
| Fujifilm GFX100RF, 8090 | 11,662 × 8,746 | 9.25, 9.40 s |

At fixed native coordinates, the yellow H6D panel is smooth and a small dark mark remains. The X2D door edges survive, but the finer surface texture is softer than full Corpus. The CFV crop has a broad color transition. The GFX100RF leaf outlines and red stems survive while small vein contrast falls. These ten regions use the same RAW, coordinates and display transforms for noisy Malvar, full Corpus and the actual candidate TIFF. They have no exact clean reference. [Ten native comparisons](results/native-corpus-100k/step005000-public/native.json) · [Export receipts](results/native-corpus-100k/step005000-public/timing.json) · [Download and replay procedures](results/native-corpus-100k/step005000-public/sources.tar.xz)

The subsequent mixed-output evaluation measures the final RGB convolution, limits DINO work on clipped images and checks the sparse flat-shading export. [Precision, native crops and launch results](native-output-precision.md)
