# Demosaic

Restore a noisy Bayer RAW to a full-resolution **16-bit linear RGB TIFF**. The network reconstructs missing colors, reduces noise and corrects lateral chromatic aberration from a single exposure.

**Quality 2** uses the Stage 2 NAFNet weights. It checks the lens calibration against edges across the frame and discounts implausible readings below sensor black. It runs on CPU or CUDA without a separate image encoder.

The [native review](docs/results/quality2-preview/report.md) shows where this helps and where it falls short. On the Union Pacific stars, the median separation of the red, green and blue edges fell from 0.50 to 0.09 pixels. The dark specks detected in the train mesh disappeared. Some bright points and edge halos remain, and very faint wires can still break.

[Model guide](docs/current-model.md) · [Photo and camera benchmarks](docs/performance-history.md) · [Training progress](docs/nafnet-detail.md)

## Setup and inference

On Linux, install Python 3.12+, [uv](https://docs.astral.sh/uv/) and ExifTool. Quality 2 requires the **separate 443 MiB Stage 2 EMA**. The repository and public downloads do not include this file. [Setup without these weights](docs/usage.md#standalone-joint-restoration)

```sh
git clone --filter=blob:none --sparse https://github.com/dllu/demosaic.git
cd demosaic
git sparse-checkout set src third_party
uv sync --locked --extra ca

# Install once from a local copy. The CLI verifies the checkpoint on load.
models="${DEMOSAIC_MODEL_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/demosaic/models}"
mkdir -p "$models"
ln -s /path/to/nafnet-corpus-v2-optics-024000.safetensors "$models/quality2.safetensors"

.venv/bin/demosaic infer photo.raf photo-linear.tiff --preview photo-srgb.tiff
```

Installing the file makes Quality 2 the default. Use `--mode quality2` to require it or add `--checkpoint PATH` with that mode for a one-off export. [CLI defaults, noise profiles and offline use](docs/usage.md)

Edit the linear camera RGB image and use the sRGB preview for viewing. The JSON sidecar records the weight hash, noise estimate, lens fit and highlight scale. If the camera already has a good lens table, compare with `--ca-prior embedded`.

## Native comparisons

Open each PNG at 100% to see individual pixels. All RAW panels in a row use identical sensor coordinates and display settings. Camera JPEGs retain their own rendering. [Checkpoints, noise coefficients and all 37 cases](docs/results/quality2-preview/report.md)

### Union Pacific stars

![Noisy input, Quality 2 and the camera JPEG at the same three stars](docs/results/quality2-preview/stars.png)

GFX100S DSCF3689, ISO 250, +2 EV. This 146×78 crop starts at (8944, 3567). Look for shading inside the stars and a faint bright rim. [Full plaque and edge measurements](docs/results/quality2-preview/report.md#color-alignment)

### Bark and fur with exact targets

![Noisy input, Quality 2 and exact synthetic RGB targets for bark and fur](docs/results/quality2-preview/bark-fur.png)

Simulated ISO 12800, 160×160 at (48, 48), 0 EV. Bark by Derek Ramsey (CC BY-SA 2.5), raccoon by Korall (CC BY 3.0). [Source credits and licenses](docs/comparisons/unified-stage2/README.md#exact-targets)

### Two fences at Ochanomizu

![Noisy input, Quality 2 and independent ISO 100 references for the platform and cab fences](docs/results/quality2-preview/fences.png)

GFX100S, ISO 6400, 160×160. The platform fence is DSCF3879 at (2240, 6000), +2 EV. The cab mesh is DSCF3842 at (806, 6489) and (1026, 6449), +4 EV. The ISO 100 f/5.6 exposures have different aperture and subject motion. [Noise settings and camera JPEGs](docs/results/quality2-preview/report.md#dark-spots-and-mesh)

### Guangzhou IFC at night

![Noisy exposure, Quality 2 and the camera JPEG at the IFC helipad](docs/results/quality2-preview/night.png)

GFX100S DSCF5964, captured at ISO 2500 and processed at ISO 700, +4 EV. The 256×256 crop starts at (9694, 3728) before rotation. Look for the helipad rim beside the windows. [Coordinates, all three noise settings and sky texture](docs/results/quality2-preview/report.md#night-sky-and-highlights)

## How it works

Each Bayer pixel measures one color. Quality 2 uses nearby readings of the same color to handle extreme negative outliers. For camera RAWs it tests red and blue alignment on held-out parts of the sensor before reconstructing RGB. A learned optical correction then uses local detail and estimated blur to sharpen edges.

[Architecture](docs/architecture.md) · [Training](docs/training-pipeline.md) · [Commons credits](docs/credits/README.md) · [Documentation](docs/index.md)
