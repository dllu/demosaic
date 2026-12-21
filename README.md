# Demosaic

Restore a noisy Bayer RAW to a full-resolution **16-bit linear RGB TIFF**. Unified estimates missing colors, suppresses noise and corrects lateral chromatic aberration in one network. It can use the lens calibration embedded in a camera RAW.

**Unified Stage 2** is our strongest completed Unified model for ordinary photographs. Across 427 held-out photos it beats Quality by **0.079 dB** on five ordinary noise conditions and **0.295 dB** when highlights and the ADC-only test are included. Quality still leads in deep shadows and on the measured camera panels. Very faint wires can disappear, and sharpened edges can ring.

[Native comparisons](docs/comparisons/unified-stage2/README.md) · [Model guide](docs/current-model.md) · [Photo and camera results](docs/performance-history.md)

## Setup and inference

On Linux, install Python 3.12+, [uv](https://docs.astral.sh/uv/) and ExifTool. Start with **Unified V7**, the bundled DRUNet. It runs on CUDA or CPU and needs no external encoder.

```sh
git clone --filter=blob:none --sparse https://github.com/dllu/demosaic.git
cd demosaic
git sparse-checkout set src third_party
uv sync --locked --extra ca

.venv/bin/demosaic infer photo.raf photo-linear.tiff --mode unified --preview photo-srgb.tiff
```

Use the linear camera RGB file for editing and the sRGB preview for viewing. The JSON sidecar records the checkpoint, noise estimate, optical calibration and highlight scale.

**Stage 2** uses NAFNet. Its [24k research checkpoint](docs/usage.md#standalone-joint-restoration) is separate from the package. If you have the weights, select them explicitly.

```sh
.venv/bin/demosaic infer photo.raf photo-s2.tiff --mode unified \
  --checkpoint /path/to/nafnet-corpus-v2-optics-024000.safetensors
```

If a high-contrast edge still shows color fringes, try `--ca-prior refined` to fit the lens correction from the full exposure.

For throughput, **Fast** remains the CLI default. A cached 100–102 MP export takes about **8–9 seconds** on an NVIDIA GB10. Fast requires TensorRT and access to DINOv3. [Installation, noise calibration and other modes](docs/usage.md) · [102 MP timings](docs/current-model.md#speed)

## Native comparisons

Open any PNG at 100% to inspect individual sensor pixels. Each row uses the same RAW crop and display exposure across methods. Camera JPEGs keep their own rendering. [Checkpoint hashes, noise settings and all 37 cases](docs/comparisons/unified-stage2/README.md)

### Union Pacific stars

![Quality with geometric CA, Direct CA, bundled Unified, Stage 2 with refined CA and the Provia JPEG](docs/comparisons/unified-stage2/stars.png)

GFX100S DSCF3689, ISO 250. The 146×78 crop starts at (8944, 3567), +2 EV. With a refined lens profile, Stage 2 narrows the star transitions from 4.13 px for geometrically corrected Quality to 2.84 px. A faint bright rim remains. [Full plaque, embedded calibration and edge profiles](docs/comparisons/unified-stage2/README.md#union-pacific)

### Bark and fur with exact targets

![Noisy input, Fast, Unified V7, Unified Stage 2 and exact RGB targets for tree bark and raccoon fur](docs/comparisons/unified-stage2/bark-fur.png)

Simulated ISO 12800, 160×160 at (48, 48), 0 EV. The deep cracks in the bark remain distinct. Some individual hairs still merge into tufts. Bark by Derek Ramsey (CC BY-SA 2.5), raccoon by Korall (CC BY 3.0). [Credits, brickwork and rooftops](docs/comparisons/unified-stage2/README.md#exact-targets)

### Two fences at Ochanomizu

![Platform chain link and both fine green cab regions with Quality, Spectral CA, both Unified models and independent ISO 100 exposures](docs/comparisons/unified-stage2/fences.png)

GFX100S, ISO 6400, 160×160. The platform fence is DSCF3879 at (2240, 6000), +2 EV. The darker cab mesh is DSCF3842 at (806, 6489) and (1026, 6449), +4 EV. Stage 2 recovers more of the left mesh than Quality. Spectral CA shows more crossings but can extend wires across real gaps. The ISO 100 references are separate f/5.6 exposures. [Both noise profiles, camera JPEGs, darktable and RawNIND](docs/comparisons/unified-stage2/README.md#ochanomizu)

### Guangzhou IFC at night

![Helipad and open sky with Unified V7 and Unified Stage 2 alongside the camera JPEG and noisy sky](docs/comparisons/unified-stage2/night.png)

GFX100S DSCF5964, captured at ISO 2500 and processed at ISO 700, +4 EV. These 256×256 crops show the helipad rim beside the windows and a patch of sky. Raising the denoising ISO softens the rim. [Coordinates, all three noise settings and sky texture](docs/comparisons/unified-stage2/README.md#guangzhou-ifc)

[Leica Q2, Sony a7R II and GFX50R](docs/cross-camera-qualitative.md) · [Clipped ornament lights](docs/comparisons/clipped-lights/README.md)

## How it works

A Bayer sensor measures one color per pixel. Unified uses the measured samples, noise level and camera metadata to reconstruct all three colors on the sensor grid. Stage 2 adds a local correction learned from pairs of images with the same detector readings and different optical blur targets. Its training builds on 117,213 freely licensed Commons photographs in corpus v2.

[Architecture](docs/architecture.md) · [Training](docs/training-pipeline.md) · [Commons credits](docs/credits/README.md) · [Documentation](docs/index.md) · [Ongoing experiments](docs/nafnet-detail.md)
