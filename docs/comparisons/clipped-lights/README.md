# Clipped ornament lights on the GFX100S

## Quality 2

[Native Quality 2 comparison](../../results/quality2-preview/report.md#night-sky-and-highlights) · [With and without `--clipped-lights`](../../results/quality2-preview/lights.png). The optional correction lifts the clipped cyan core to white. The blue control stays blue. It is disabled by default because fully clipped samples cannot identify the original hue.

## Unified Stage 2

Reviewed December 20, 2026. On DSCF3929 at sensor (6032, 6045), the clipped light appears less cyan in Stage 2. Its sRGB8 value is (219, 255, 255), compared with (135, 201, 255) for V7 and (255, 255, 255) for Quality. The genuinely blue light at (5948, 6082) stays blue. None of the three has an all-black pixel in the registered 278×310 rectangle.

![Noisy input, Quality, bundled Unified V7, Unified Stage 2 and same-exposure camera JPEG](../unified-stage2/ornament-lights.png)

The two 144×112 native crops start at (5870, 5874) and (5960, 5984), ISO 640, 0 EV. The two Unified CPU FP32 exports use the original shot and read settings and full-frame grid. The Quality panel comes from the verified original export. The registered JPEG is a visual reference. [Checkpoints, conditioning, coordinates and samples](../unified-stage2/ornament-lights.json) · [Other scenes](../unified-stage2/README.md)

## Fast and Quality in 0.2.2

Fast and Quality both gave some Christmas lights a blue or violet center on DSCF3929. The black holes in the editor screenshot did not reproduce in the project's Fast or Quality sRGB preview. We registered the screenshot to the full sensor export and checked every pixel in its enclosing 278×310 rectangle at (5845, 5844). Before the correction, the darkest pixel's brightest sRGB channel was about 30/255 in both modes. The linear TIFFs also contained zero all-black pixels in that rectangle. Applying the editor's +1.62 EV exposure gain alone to the project output produced zero black pixels.

At sensor (6032, 6045), a complete 2×2 Bayer neighborhood reached sensor white. Fast still estimated camera-linear RGB of (0.51, 1.00, 1.98), which the as-shot white balance and camera matrix rendered blue. Quality estimated (0.58, 1.02, 1.61). The false color was already present in the reconstruction before TIFF quantization. [RAW, checkpoint and full-frame output hashes, registration and pixel measurements](ornaments.json)

| Sensor pixel | Fast before → corrected, sRGB8 | Quality before → corrected, sRGB8 |
| --- | --- | --- |
| Clipped core (6032, 6045) | (100, 104, 255) → (255, 255, 255) | (178, 164, 255) → (255, 255, 255) |
| Blue light (5948, 6082) | (0, 0, 243) → (0, 0, 243) | (0, 0, 251) → (0, 0, 251) |

![Two native ornament crops comparing noisy Malvar, Fast and Quality before and after correction, and the camera JPEG](ornaments.png)

Each panel shows 144×112 native pixels. The RAW origins are (5870, 5874) and (5960, 5984) in the unrotated visible sensor array. All five RAW panels use the camera white balance and matrix, 0 EV and the sRGB transfer function. Both modes used the full 101.996 MP RAF at ISO 640 and the same automatic noise fit (shot 0.0001373893, read variance 1.938867×10⁻⁸). The right column is the camera's same-exposure JPEG, aligned by integer translation with its own tone curve and lens correction. It provides a photographic reference. The original light spectra and unclipped peak intensities are unknown.

On the same registered lights, the 64,000-update sensor-frame DRUNet predicts (135, 201, 255) in the clipped core and (0, 0, 231) at the genuinely blue location. The green-spectrum branch gives (159, 220, 255) and (52, 0, 205) at the same two locations. [Matched native branches and camera JPEG](../../results/unified-frame-spectrum-v9/ornament-lights.png)

The attention model reduces the effect of distant lights on dark pixels in controlled exposures, while the real white core retains a visible cyan cast. [Native comparison and probe locations](../../results/unified-frame-v7/ornament-lights.png) · [Lamp intervention and headroom measurements](../unified-frame/README.md#what-the-sensor-and-bottleneck-contribute)

## What changed

Source version 0.2.2 applies the correction to blended camera-linear RGB in Fast and Quality. A sliding 2×2 Bayer window covers red, blue and both greens at every origin. Its darkest sample controls the weight, rising from zero at 0.96 sensor white to full strength at 1. Four surrounding 2×2 windows, eight pixels away along the sensor axes, check for an isolated light. The weight tapers when any surround sample exceeds 0.5 and reaches zero at 1. Each window affects only its own four pixels. An isolated hot pixel or a light with a color channel below 0.96 supplies insufficient evidence. The outer eight sensor pixels lack a full surrounding neighborhood.

Within a fully supported core, the estimate moves toward the calibrated white point just far enough for each camera channel to reach sensor white and each display channel to reach reference white. The linear export retains highlight headroom. Bulbs with usable color measurements keep their colored edges. A genuinely colored light that clips every Bayer phase can also acquire a white center. Some partially clipped bulbs still show stronger violet fringes than the JPEG. [Implementation](../../../src/demosaic/highlights.py)

The correction changed 18,355 pixels in Fast and 17,525 in Quality across the 102 MP frame. The correction alone took 0.27 and 0.24 seconds respectively on the GB10 workstation. We also exported the lower crop through the built wheel in both modes and matched every preview TIFF code to the full-frame export.

## Fixed-set replay

We reran all 36 native crops per mode and their shifted-grid controls against the 0.2.1 release. Every linear array and display crop matched its prior hash. Both modes still resolve the platform fence diamonds, Quality shows more of the faint cab mesh, and some crossings disappear under both profiles. Platform foliage stays soft and the sky remains smooth. On the IFC frame the helipad rail is clearer at conditioning ISO 700 than at 2500. The tower edge and open sky show the same response at 700, 1600 and 2500. Bark, fur, Almaty rooftops and the Handorf façade retain their prior pixels and exact-target scores. The broad PSNR history still describes the checkpoint evaluations. [Replay receipts](fixed-replay.json) · [Platform and cab](../smooth-sky/README.md#detail-checks) · [IFC comparisons](../ifc/README.md) · [Replay instructions](../../fixed-qualitative.md)
