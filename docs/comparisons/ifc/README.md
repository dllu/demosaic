# Guangzhou IFC at ISO 2500

The boards here compare Fast and Quality with darktable and RawNIND. The [expanded IFC review](../unified-stage2/README.md#guangzhou-ifc) adds both Unified checkpoints, Direct CA and Spectral CA, including the shifted grid at all three ISO settings.

[Spectral CA on the helipad, open sky and tower](../spectral-ca/README.md#native-review-of-the-released-endpoint) · [Two single-pass optical models at all three IFC priors](../ca-optical-inverse/README.md#texture-transfer-and-real-photographs) · [Standalone Direct CA on the same helipad, sky and tower at three noise levels](../direct-ca/README.md#general-denoising-and-standing-scenes)


Daniel Lawrence Lu photographed the Guangzhou International Finance Center with a Fujifilm GFX100S and a 55 mm lens at f/2.5, 1/42 s. The dim outer rail of the rooftop helipad tests detail at the edge of visibility. Open sky east of the tower shows what each method does with a nearly uniform signal.

![Native helipad and sky comparison with four reconstruction methods](ifc-methods.png)

Each panel contains 256×256 native pixels. The coordinates below are top-left origins in DSCF5964. All four reconstructions use as-shot white balance, the same camera-to-sRGB matrix, a ×16 linear gain (+4 EV) and the sRGB transfer curve. The first column shows the camera JPEG's own rendering for the helipad and a Malvar interpolation of the noisy Bayer data for the sky. The JPEG is a same-exposure visual reference. The scene has no clean ground truth.

| Panel | Upright RAW (x, y) | Visible sensor (x, y) | Reference |
| --- | --- | --- | --- |
| Helipad | (3728, 1712) | (9694, 3728) | Camera JPEG at upright (3724, 1714), aligned on the surrounding windows by integer translation |
| Open sky | (5888, 3584) | (7822, 5888) | Central 256×256 pixels of the fixed 512×512 eastern sky crop |

The 0.2.2 clipped-light replay reproduced both boards byte for byte. [Previous 0.2.1 receipt](ifc-methods-0.2.1.json) · [Fixed-set comparison](../clipped-lights/README.md#fixed-set-replay)

## Processing

| Method | Reconstruction settings |
| --- | --- |
| darktable | Version 5.5.0+1479, AMaZE with capture sharpening off, default GFX100S profiled wavelets at the capture ISO, strength 1. We read the full-frame camera RGB immediately after denoising, before tone mapping. [XMP](darktable.xmp) |
| RawNIND | Released pre-upsampled Bayer UtNet2. IEEE FP32 on the CPU, 512-pixel tiles with a 64-pixel overlap on the full sensor grid. The adapter preserves signed Bayer measurements and fits each output channel's gain to the noisy CFA samples in each tile. The model takes no ISO setting. [Upstream model](https://github.com/trougnouf/rawnind_jddc/tree/e80fb7b14dc440bba38c01f312fd3cc02deb566c) · [Baseline receipt](baselines/manifest.json) |
| Fast and Quality | Both use the noise estimate measured from the shadows in this exposure, equivalent to denoising ISO 700 (shot coefficient 0.00014, read variance 7.84×10⁻⁸). Their native sensor crops use the public inference policies. [Noise measurement](../guangzhou-ifc/README.md#why-700-works-here) · [Checkpoints, policies and crop hashes](ifc-methods.json) |

Darktable's active area begins at (8, 5) in LibRaw visible coordinates. For this RAF the two decoders use white levels of 16,383 and 15,872 respectively. We reversed darktable's input scaling and checked the integer RAW codes at all 327,680 Bayer sites in the two registered regions. Before the common display transform, we removed darktable's applied white balance and converted its linear output to the same sensor units as the other methods. The conversion uses the recorded black and white levels, averaging the two nearly identical scale factors for demosaiced green. [Coordinates, levels, verified sites and intermediate hashes](baselines/manifest.json)

## Looking at the sky

![Fast, Quality, RawNIND and darktable on the same sky pixels, with a common magnified green residual display](ifc-sky-texture.png)

The shared magnification makes small variations easier to see. Darktable retains fine grain. RawNIND leaves broader mottling and a thin horizontal line in this crop. Fast and Quality leave a few isolated points. The diagnostic subtracts a 12-pixel-sigma Gaussian average from linear green over the 512×512 parent crop before displaying its middle 256×256 pixels. A common symmetric asinh curve maps zero to middle gray, with a scale of 2 and endpoints at ±96 on a normalized 16-bit scale.

## Reproduction

The [fixed-set replay](../../fixed-qualitative.md) regenerates both boards from recorded Fast and Quality outputs and the six hash-checked external panels. Once both mode runs are cached, run `scripts/report_fixed_qualitative.py` with their `--fast` and `--quality` labels and a fresh `--output` directory. The personal RAF and full-frame darktable dumps stay local. To rebuild the external panels, first populate the fixed capture cache, then run these commands from a full checkout with the evaluation dependencies and darktable CLI installed.

```sh
.venv/bin/python scripts/fetch_rawnind.py --variant preupsample --output .cache/ifc-rawnind
.venv/bin/python -m docs.comparisons.ifc.build_baselines \
  --rawnind .cache/ifc-rawnind --scratch .cache/ifc-darktable-export \
  --output .cache/ifc-reference-panels
```

Darktable needs about 6 GiB of scratch space. The builder checks the source RAF, RawNIND code and released weights, reruns both external methods and records the baseline pixels and their SHA256 hashes. [Rebuild script](build_baselines.py)
