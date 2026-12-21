# Native image comparisons

Reviewed December 20, 2026. [Open the full gallery](unified-stage2/README.md) for all 37 cases with the two Unified checkpoints, Fast, Quality, Direct CA and Spectral CA. The [model guide](../current-model.md) identifies each checkpoint.

| Subject | What to compare |
| --- | --- |
| [Union Pacific stars](unified-stage2/README.md#union-pacific) | Color alignment, ringing and the effect of refining the embedded lens profile |
| [Bark, fur, rooftops and brickwork](unified-stage2/README.md#exact-targets) | Native noisy, restored and exact target crops with display-space PSNR |
| [Ochanomizu](unified-stage2/README.md#ochanomizu) | Both fences, foliage, sky and building detail with registered ISO 100 exposures |
| [Guangzhou IFC](unified-stage2/README.md#guangzhou-ifc) | Helipad and sky with three noise settings, external methods and tile shifts |
| [Other cameras](../cross-camera-qualitative.md) · [Clipped lights](clipped-lights/README.md) | Separate photographic tests without exact targets |

![Ochanomizu chain link and cab mesh, both Unified models with Quality, Spectral CA and separate exposures](unified-stage2/fences.png)

## Ochanomizu station, Tokyo

The platform and cab are two different fences. The [six-model review](unified-stage2/README.md#ochanomizu) covers both. The earlier [Fast and Quality replay](fence-replay.md) compares their outputs with darktable and RawNIND. The original two-crop cab board, settings and rebuild instructions follow.

The installed inference wheel exported the full 101.996 MP cab frame in **8.64 s with Fast** and **31.98 s with Quality** on the GB10, including process launch, automatic noise conditioning, linear TIFF, JSON and exit. Both used cached weights. Fast used cached engines. These are single-frame observations; the nine-camera-file speed study is linked from the [model guide](../current-model.md).

The two rows are the left and right sections of the green wire fence beside the red train cab. Each cell contains 160×160 original sensor pixels from the same viewpoint. The ISO 6400 input is DSCF3842 from a Fujifilm GFX100S, photographed by Daniel Lawrence Lu (DLLU) on December 31, 2023 at f/1.7, 1/300 s.

![AMaZE and profiled wavelets, RawNIND, Fast, Quality and the independent ISO 100 reference at identical scale](ochanomizu.png)

On the left, all four restorations retain the post. Fast makes the surrounding dark panel smoother and Quality leaves more broken diagonal marks. On the right, Quality and RawNIND show the diagonal rail and some repeating texture above it. The fine crossings visible at ISO 100 are largely missing. The default darktable wavelet export still shows grain in both regions at this exposure lift.

| Method | Input and processing |
| --- | --- |
| darktable | Full DSCF3842 RAF, darktable 5.5.0+1479~g9e36df0344. AMaZE, capture sharpening off, denoise (profiled) initialized with the GFX100S/ISO defaults, wavelets, strength 1. As-shot white balance. CPU full-resolution export. [Actual XMP](ochanomizu.xmp) |
| RawNIND | Released pre-upsampled Bayer UtNet2, SHA256 `3d8d5fab966f790f4adbaf1786ca1ee81cb027d9cd45220787247b0af99fd814`. Uses the established 768×768 context and channel gains fitted to noisy CFA samples. The stored float prediction reproduces the earlier +2 EV panel before re-rendering at +4 EV. [Original inference record](../images/gfx-green-mesh-20231231-v1/RawNIND-preup-right.json) |
| Fast and Quality | Full-frame GPU TIFF exports through the public command. Nominal ISO 6400 shot/read 0.00128/6.5536e−6 after the single-frame fit found insufficient brightness range. Decoded using each TIFF's stored linear headroom. [Inference weights, policies and export hashes](provenance.json) |
| ISO 100 reference | Separate DSCF3835 RAF, f/5.6, 2.5 s, taken 46 s earlier. Independently demosaiced with LibRaw AHD and calibrated to sensor units. Aperture, exposure time and subject motion differ. It serves as a visual reference. [Registration and source hashes](../../configs/gfx-green-mesh-20231231.json) |

All columns use the noisy camera's white balance and color matrix, a ×16 linear display gain and the same sRGB transfer curve. The darktable column takes camera RGB immediately after denoising, before its output color transform or tone mapping. Its buffer already includes white balance, which is removed before applying the common display transform. The original camera JPEGs have their own rendering. [Both camera JPEGs, alternate noise profile and wider scene](../gfx-green-mesh.md)

| Crop origin (x, y) | Left fence | Right fence |
| --- | --- | --- |
| DSCF3842 visible Bayer grid | (806, 6489) | (1026, 6449) |
| darktable active area | (798, 6484) | (1018, 6444) |
| DSCF3835 registered reference | (805, 6489) | (1025, 6449) |

The eight-column, five-row darktable offset was checked at the demosaic **input**. Every floating-point Bayer sample in both 160×160 regions matched the normalized and white-balanced LibRaw sample at the corresponding coordinate. The board uses integer crops only.

## Rebuilding the board

With the comparison RAWs cached locally, export the two TIFFs following the inference guide. Run the darktable CLI against a scratch copy of DSCF3842 and the supplied XMP. Create the config, cache and dump directories first. The native PFM dumps need about 5 GiB of scratch space.

```sh
darktable-cli cab.raf docs/comparisons/ochanomizu.xmp scratch/export.jpg \
  --apply-custom-presets false --core --disable-opencl \
  --configdir scratch/config --cachedir scratch/cache --dumpdir scratch/dumps \
  --dump-pipe demosaic,denoiseprofile --conf write_sidecar_files=never
```

The [board builder](build.py) takes the named modes' TIFFs and JSON sidecars, original RAF, saved RawNIND float prediction, demosaic input PFM and denoiseprofile output PFM. It verifies input and reference identities, tests the alignment and writes the native PNGs. [SHA256 bindings and export provenance](provenance.json)

## Exact photographic targets

[Compare all six models on these same crops](unified-stage2/README.md#exact-targets). The original Fast triplets follow.

![Almaty rooftop and Handorf façade, noisy, Fast and clean at native resolution](exact-targets.png)

These panels use the published native triplets and the matching synthetic observations. The two sources are Nikolai Bulykin's Almaty aerial photograph and Friedrich Haag's Handorf façade, both CC BY-SA 4.0. The crops have been binned, mosaiced, noised, restored and display-rendered. The derivative previews retain CC BY-SA 4.0. [Source pages, exact crops, noise seeds, capture exposure and display settings](../results/native-corpus-100k/step100000-grain1472/readme-gallery.json)
