# Native region exports with the full-frame reconstruction

Use `demosaic infer --roi X Y WIDTH HEIGHT` to inspect the pixels a full restore would produce at those visible-sensor coordinates. On three 42–51 MP cameras, a 512 × 512 region took **1.07–1.56 s** to restore on the GB10. All twelve region TIFFs matched every RGB16 channel sample in the corresponding full-frame crop. The [camera gallery](cross-camera-qualitative.md) compares these exports with fixed-context CPU predictions and both released RawNIND variants.

## Run a region export

Append the following to the same `infer` command, keeping its checkpoint, tile size, overlap, batch, noise and precision options. This example selects the fixed Leica Q2 context, in unrotated visible-sensor pixels.

```bash
--roi 250 4054 512 512
```

The output is a cropped RGB16 TIFF. The optional sRGB16 preview uses the same region and camera orientation. To match codes from an existing linear TIFF with automatic headroom, pass its numeric `linear_headroom` from the JSON sidecar. Otherwise `--linear-headroom auto` fits the brightest predicted value **in the exported region**. The default scale is 1. The later display transform uses the recorded scale. [Usage](usage.md)

## Timing on the three cameras

| Capture | Checkpoint | Tile | Full → region tiles | Restore, s | RAW through TIFF, s |
| --- | --- | ---: | ---: | ---: | ---: |
| Leica Q2 | V120 Small | 512 | 247 → 16 | 8.40 → 1.41 | 10.59 → 3.39 |
| Leica Q2 | V120 Small | 1152 | 48 → 3 | 7.43 → 1.37 | 9.67 → 3.31 |
| Leica Q2 | Corpus 100k | 512 | 247 → 16 | 8.22 → 1.43 | 10.35 → 3.43 |
| Leica Q2 | Corpus 100k | 1152 | 48 → 3 | 7.50 → 1.37 | 9.65 → 3.43 |
| Sony a7R II | V120 Small | 512 | 216 → 12 | 7.46 → 1.29 | 9.64 → 3.24 |
| Sony a7R II | V120 Small | 1152 | 40 → 4 | 6.37 → 1.56 | 8.51 → 3.51 |
| Sony a7R II | Corpus 100k | 512 | 216 → 12 | 7.39 → 1.32 | 9.58 → 3.36 |
| Sony a7R II | Corpus 100k | 1152 | 40 → 4 | 6.48 → 1.50 | 8.65 → 3.52 |
| GFX50R | V120 Small | 512 | 266 → 12 | 9.10 → 1.28 | 11.34 → 3.21 |
| GFX50R | V120 Small | 1152 | 48 → 1 | 7.95 → 1.12 | 10.43 → 3.08 |
| GFX50R | Corpus 100k | 512 | 266 → 12 | 9.25 → 1.31 | 11.70 → 3.39 |
| GFX50R | Corpus 100k | 1152 | 48 → 1 | 7.58 → 1.07 | 10.03 → 3.13 |

Each number is a single CLI run with cached TensorRT plans, four PyTorch CPU threads and the original input-only noise estimate. The 512 profile uses overlap 64, batch four and standard encoder precision. The 1152 profile uses overlap 64, batch one and the FP16 encoder. The clocks include model and RAW setup only in the last column. Full and region process the same grid at each profile. Different tile sizes can yield different pixels. These region timings address inspecting a small area. With fused Malvar interpolation the complete 102 MP V120 restore took 12.52 s. [Full-frame benchmark](gb10-malvar.md#full-frame-speed) · [Timing and export identities](results/sensor-roi-v1/regions.json)

## Why the region matches

A standalone patch changes tile placement and the context available to DINO. On the six fixed 160 × 160 crops, the CPU FP32 V120 context and its decoded 512-pixel TensorRT full-frame export differed by up to two sRGB8 codes. This comparison includes precision, quantization and context differences.

Region inference retains the full sensor grid, phase-preserving border extension, precision routing and original batches, including companion tiles and the shorter final batch. It accumulates intersecting predictions and Hann weights in row-major order. The sidecar gives the requested xywh, the area blended for local edits, the number of full-grid tiles and the number actually evaluated. With local edits, activation counts apply to the area processed.

ADC-only correction and neutral highlights include neighbouring Bayer cells. Partial clipping also preserves its 512-pixel interpolation block alignment. An earlier local halo changed some synthetic corner samples by one FP32 rounding step. Including adjacent blocks reproduced them exactly. Phase-harmonic refinement uses its full-frame patch grid and crops after refinement, so it retains the full-frame processing cost. The input decoder still reads the complete RAW.

Tests cover odd sensor dimensions, irregular terminal overlaps, images crossing interpolation-block boundaries, single-pixel ROIs, batch slots and invalid coordinates. Paired runs on the V120 checkpoint also exercised highlight guarding, context bypass, dihedral8, the three optional edits, linear/preview orientation, and a separate phase-harmonic CLI export. [Frozen drivers, sidecars and tests](results/sensor-roi-v1/evidence.tar.xz)

## Native exact-reference checks

All six selected 160 × 160 Bayer regions matched the corresponding full-canvas floating-point prediction before output encoding. The noisy, decoded restoration and exact target panels reproduce their previously published display pixels. The shoreline retains its outline but loses fine texture. The bright architectural curve retains a warm cast after pulling exposure down. Both use the 1152-pixel throughput profile. [All six crops and recipes](results/sensor-roi-v1/controls.json)

V120 Small EMA `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`. Ελαφονήσι 1294.jpg by C messier. Native BGGR ROI `[720, 496, 160, 160]` within source canvas `[142, 52, 1600, 1152]`, shot/read `0.00128/6.5536e-06`, scene exposure ×1, display ×1. [Original](https://commons.wikimedia.org/wiki/File:%CE%95%CE%BB%CE%B1%CF%86%CE%BF%CE%BD%CE%AE%CF%83%CE%B9_1294.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)

![Noisy Bayer rendered with Malvar, V120 Small region and exact synthetic target](images/sensor-roi-v1/v120-iso6400.png)

Corpus 100k EMA `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. Münsing Am Kirchberg 2 034 2023 04 26.jpg by Friedrich Haag. Native BGGR ROI `[1376, 8, 160, 160]` within source canvas `[456, 314, 1600, 1152]`, shot/read `8e-05/2.56e-08`, scene exposure ×4, display ×0.25. [Original](https://commons.wikimedia.org/wiki/File:M%C3%BCnsing_Am_Kirchberg_2_034_2023_04_26.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)

![Noisy Bayer rendered with Malvar, Corpus 100k region and exact synthetic target](images/sensor-roi-v1/corpus-highlight.png)

## Standing GFX checks

The native checks cover 16 views for each checkpoint across the two tile sizes. The platform test includes sky, building edges, foliage and coarse fence. The cab test includes each ROI at the nominal and transferred noise priors. All displayed region pixels matched the earlier boards. Where full TIFFs were available, all 24 region comparisons also matched the RGB16 codes; the other eight checks use the previously rendered full-grid 512-pixel cab crops. Sky stays smooth, foliage is softened and the main fence diamonds remain visible. The dark cab still contains mottling, a small blue speck on the left and incomplete crossings on the right. ISO100 RAFs and the cab camera JPEGs provide independent qualitative references. [Native boards and exact ROI provenance](gb10-bayer-inputs.md#standing-gfx-comparisons)

On the platform’s partly clipped lamp, the 160 × 160 ROI with the optional correction active reproduced all 76,800 channel codes of each edited TIFF. V120 evaluated 6/88 tiles and Corpus evaluated 6/88. [Earlier lamp comparison](partial-clipping.md#standing-gfx-comparisons) · [Verification and source hashes](results/sensor-roi-v1/publication.json)
