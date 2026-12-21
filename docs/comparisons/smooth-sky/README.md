# Guangzhou IFC and the fixed detail comparisons

This is the Fast and Quality comparison between 0.2.0 and 0.2.1. For the same scenes with both Unified checkpoints and both CA models see the [six-model gallery](../unified-stage2/README.md).

On the 102 MP Guangzhou IFC exposure, Demosaic 0.2.1 substantially reduces the tile-dependent shadows and swirling texture from 0.2.0. **Quality at denoising ISO 700** gives the clearest view of the faint helipad rim on this photograph. Fast exports the frame in 9.29 seconds and still loses some of the rim and braces. This change uses the two published checkpoints without retraining.

## Night sky at +4 EV

![Open sky at +4 EV and the same pixels with a common narrow green residual display](open-sky.png)

The top row shows a 256×256 native crop at portrait (5888, 3584), with the as-shot white balance, camera matrix, +4 EV and sRGB transfer curve. The second row removes a Gaussian average (σ = 12 native pixels) from linear green and magnifies the remainder on a shared ±4 DN16 scale. Before the fix, the repeating curved shapes grow more pronounced at ISO 1600. The new output retains a few isolated points. This is a reproducible region from the RAF. The exact position of the supplied editor screenshot could not be registered unambiguously in the featureless sky.

| Setting | Sky texture, previous → current | Sensitivity to a shifted tile grid, previous → current | Mean green in the dark halo, previous → current |
| --- | ---: | ---: | ---: |
| Fast, ISO 2500 (automatic) | 0.549 → 0.028 | 10.98 → 1.55 | 303.36 → 335.91 |
| Quality, ISO 1600 | 1.466 → 0.030 | 3.62 → 0.48 | 332.84 → 337.55 |
| Quality, ISO 700 | 0.921 → 0.065 | 0.82 → 0.24 | 338.01 → 337.55 |

All three columns use normalized linear camera levels on a 0–65,535 scale, before TIFF quantization. Sky texture is the mean of four per-region green high-pass RMS values, excluding 24 border pixels from each 512×512 window. For the grid test we remove 128 sensor columns at the distant edge, rerun inference with identical conditioning, and measure the RMS difference on the same 224×448 sky pixels beside the tower. The last column uses physical green Bayer sites in the 96×96 patch at portrait (5024, 5824). Those measured sites average **337.71**. Each test answers a different question. A smooth image alone gives no evidence that its brightness is correct. [Per-region values, both modes at all three settings, software and checkpoint hashes](measurements.json)

![Measured green and matched previous/current reconstructions beside the tower for three noise settings](tower-sky.png)

This 288×240 crop begins at portrait (4956, 5720). Each panel averages the same green CFA sites at σ = 3 pixels and displays levels 240–365. The horizontal break in the previous Fast halo is much less visible. A slight residual darkening and some dependence on tile placement remain close to the façade. Across the 5,118 overlapping sky neighbourhoods from the original audit, mean absolute green error fell from 1.98 to 0.73 DN16 with automatic Fast, from 4.21 to 0.69 with Quality 1600 and from 1.29 to 0.56 with Quality 700. At Quality 700 the 5th-percentile signed error moved from −0.25 to −1.07 DN16 as the median moved closer to zero. [Full-frame band measurements](full-frames.json)

## How the correction works

A tile network can choose a slightly different brightness level for each patch. Feathering the overlap spreads that disagreement across the boundary. It also leaves low-contrast patterns that a single network generates inside a tile. The RAW supplies an independent spatial coordinate system and many noisy measurements of slowly varying light.

After blending, both modes average each of the four Bayer phases separately and fit overlapping planes on the sensor grid at widths from 32 to 512 native pixels. They test the residuals at several scales against shot/read noise, with a local variance estimate from diagonal differences. Small fits can extend a smooth area toward an edge when there is also evidence from a window at least 128 pixels wide. That requirement protects fine repeating mesh. Where both greens support a contour, the correction retains the model detail and uses a low-frequency measured offset. Exceptional samples get a four-pixel radial taper centered at their physical sites. [Implementation](../../../src/demosaic/flat_shading.py)

## Helipad

![Native camera JPEG, noisy RAW and both checkpoints on the helipad](helipad.png)

DSCF5964 is Daniel Lawrence Lu’s Fujifilm GFX100S exposure at ISO 2500, f/2.5 and 1/42 s. The 256×256 native helipad crop starts at portrait (3728, 1712). The same-exposure camera JPEG is registered at (3724, 1714). The JPEG has its own tone curve and lens geometry. There is no clean target for this frame. At Quality 700, the curved rail and inner braces survive the sky correction. Using the earlier independent-green rim contrast measurement, the response changed from **1.012 to 1.002** at Quality 700, **0.970 to 0.937** at Quality 1600 and **0.602 to 0.595** at Fast 2500. The test measures contrast at the rim, which cannot establish the correctness of every brace. [Original noise fit, registration and rim method](../guangzhou-ifc/README.md)

In fresh processes on the GB10 with cached weights and engines, the 101.996 MP linear TIFF took **9.29 s wall time** in automatic Fast, **33.42 s** in Quality 1600 and **33.64 s** in Quality 700. The command itself reported 8.75, 32.72 and 32.97 s respectively. All eight IFC crop outputs matched their full TIFFs at every quantized channel value for all six old/new exports. [Full-frame hashes, timing and ROI checks](full-frames.json)

## Detail checks

![Native platform fence and cab mesh compared with darktable, RawNIND, Fast, Quality and independent low-ISO references](fences.png)

On the platform, Quality traces the chain-link diamonds more continuously than Fast. Beside the cab, both still miss faint crossings. The displayed fence pixels matched the previous implementation in both modes on the platform and on both cab regions under both noise profiles. The building, foliage and all four exact-target crops also matched. The overcast-sky crop changed slightly. We inspected these at native scale. Broader 427-photo and cross-camera checkpoint scores remain historical measurements. [Full platform crops](platform.png) · [Both cab profiles and camera JPEGs](cab.png) · [Classical and RawNIND processing](../fence-replay.md)

![Noisy, RawNIND, both modes and exact target for bark and fur](bark-fur.png)

Bark fissures and individual hairs remain visible. For the 160×160 sRGB8 crops, Fast/Quality scored 29.90/30.06 dB on bark, 33.65/33.94 on fur, 27.60/27.96 on Almaty rooftops and 26.12/27.58 on the Handorf façade. The images are derivatives of photographs by Derek Ramsey (CC BY-SA 2.5), Korall (CC BY 3.0), Nikolai Bulykin and Friedrich Haag (both CC BY-SA 4.0). [Rooftop and façade triplets](architecture.png) · [Bark and fur credits and processing](../fence-replay.md#bark-and-fur-with-exact-targets) · [Architectural source pages and licenses](../../results/native-corpus-100k/step100000-grain1472/readme-gallery.json) · [Replay the fixed set](../../fixed-qualitative.md)
