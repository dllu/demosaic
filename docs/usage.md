# Restoring a photograph

Reviewed December 20, 2026. The CLI restores one RGB pixel per visible sensor pixel from an ordinary 2×2 Bayer RAW. X-Trans and monochrome sensors are unsupported. [Compare models](current-model.md) · [Native examples](comparisons/unified-stage2/README.md)

## Install

Use Linux and Python 3.12 or newer. The lockfile targets CUDA 13 for GPU inference. Install ExifTool (`libimage-exiftool-perl` on Debian or Ubuntu) for camera, lens, aperture and ISO metadata. A sparse source checkout includes the inference code and bundled weights and skips the research galleries.

```sh
git clone --filter=blob:none --sparse https://github.com/dllu/demosaic.git
cd demosaic
git sparse-checkout set src third_party
uv sync --locked --extra ca
.venv/bin/demosaic infer photo.raf photo-linear.tiff --mode unified --preview photo-srgb.tiff
```

## Standalone joint restoration

The bundled **Unified V7** uses a 33.03M-parameter sensor-frame DRUNet trained for 64,000 updates. Its weights are in `src/demosaic/weights/unified-gat-frame.safetensors`. Unified runs on CUDA or CPU without a gated encoder. Use `--mode unified` explicitly because the default is Fast.

**Unified Stage 2** uses a separate NAFNet EMA. Use the editable source checkout above for Stage 2. The inference wheel omits the NAFNet implementation. The 443 MiB research checkpoint is separate from the checkout and Fast/Quality downloads. The example below uses the original research workstation path. On another machine, point `ck` to a copy of the same file. Verify the [checkpoint identity](current-model.md#checkpoints) before inference.

```sh
ck=.cache/unified-v11/nafnet-corpus-v2-optics/nafnet-corpus-v2-optics-024000.safetensors
sha256sum "$ck"
.venv/bin/demosaic infer photo.raf photo-s2.tiff --mode unified --checkpoint "$ck"
.venv/bin/demosaic infer photo.raf photo-refined.tiff --mode unified --checkpoint "$ck" --ca-prior refined
```

The JSON sidecar records the selected weights, noise coefficients and optical settings. Expect a SHA256 starting with `e5919cb6` for V7 and `36fd1642` for Stage 2. The [Stage 2 report](results/native-nafnet-corpus-v2-optics-024000/report.md) distinguishes ordinary PyTorch inference, calibrated plaque measurements and experimental TensorRT tile layouts.

| Unified option | Behavior |
| --- | --- |
| `--ca-prior auto` (default) | Use a supported embedded lens profile. Without one, V7 estimates its own radial field. Stage 2 receives no explicit offsets. |
| `--ca-prior refined` | Fit a radial field from the full Bayer exposure, even for a crop. This also works when there is no embedded profile. Try this if red or cyan rims remain. [Calibration tests](comparisons/unified-frame/full-sensor-registration.md) |
| `--ca-prior decentered` | On camera RAWs, also test a translation per color on held-out sensor patches. [Experimental fit and fallback](nafnet-detail.md#local-run) |
| `--ca-prior blind` or `embedded` | Ignore the lens table or require a supported table respectively. |
| `--blur-sigma R G B` | Supply three known optical blur widths in sensor pixels. Automatic inference uses aperture and pixel pitch when available. |

## Fast and other modes

For Fast, Quality or Spectral CA, obtain access to [DINOv3 ConvNeXt-Small](https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m) and set `HF_TOKEN` or run `.venv/bin/hf auth login`. Fast needs CUDA and TensorRT. Quality also supports CPU with the base installation. Direct CA uses bundled weights and the CA extra.

```sh
uv sync --locked --extra fast --extra ca
.venv/bin/demosaic infer photo.raf photo-fast.tiff --mode fast
.venv/bin/demosaic infer photo.raf photo-quality.tiff --mode quality
```

The first Fast or Quality export downloads the chosen restoration checkpoint and the pinned DINOv3 weights. Fast also builds tile engines for the local GPU. The first engine build and priming export took about 109 s on the GB10. Subsequent launches reuse the plans. Disk caches must be writable. [Cold and warm timings](native-corpus-budget.md)

| Cache | Default | Override |
| --- | --- | --- |
| Restoration weights | `~/.cache/demosaic/models/{fast,quality}.safetensors` | `DEMOSAIC_MODEL_DIR` |
| TensorRT plans | `~/.cache/demosaic/engines` | `DEMOSAIC_ENGINE_DIR` |
| Frozen encoder | Hugging Face Hub cache | `HF_HOME` |

The first two defaults follow `XDG_CACHE_HOME` when set. For an offline workstation, copy the named weights and the approved encoder snapshot in advance. Build TensorRT plans on the target machine. Checkpoint hashes are checked at load time. [Download weights](https://github.com/dllu/demosaic/releases/tag/models-1) · [Checkpoint identities](current-model.md)

## Noise conditioning

Noise variance is modeled as `shot × signal + read` in black-subtracted, white-normalized sensor units. By default the command fits the coefficients on flat patches of the input. When the fit is unreliable, it uses a nominal model at the recorded ISO. The JSON beside the output records the method and both values. A flat scene with missing ISO metadata needs supplied coefficients or a matched profile.

```sh
.venv/bin/demosaic noise-profile calibration.raf camera-iso6400.json
.venv/bin/demosaic infer photo.raf photo.tiff --noise-profile camera-iso6400.json
```

Use a calibration exposure with smooth areas at several brightness levels from the same camera and ISO. The loader checks the fit and camera metadata. To supply a known calibration, pass both `--shot` and `--read`. For the Ochanomizu comparison the nominal ISO 6400 settings are `--shot 0.00128 --read 0.0000065536`.

## RAW and TIFF conventions

The main TIFF is unsigned 16-bit **linear camera RGB**. It can appear dark or green in an ordinary viewer. For viewing, request `--preview`, which applies camera white balance, the camera color matrix and the sRGB transfer curve. Both files honor camera orientation. The scale for highlight editing is in the linear TIFF description and JSON sidecar. Recover the linear value with `stored_code × linear_headroom / 65535`.

Use `--roi X Y WIDTH HEIGHT` for a native crop on the original, unrotated visible sensor grid. For a single-channel Bayer TIFF or NPY, supply the mosaic order and code range, for example `--pattern GRBG --black 64 --white 4095`. These arrays carry no camera metadata. The full research checkout also includes a DNG export helper. [DNG export and darktable editing](dng-export.md)

## Calibrated lateral chromatic aberration

Direct CA predicts linear camera RGB directly from the Bayer mosaic. Each red and blue sample carries its own sensor-coordinate displacement. For camera RAWs it refines a smooth radial field from the full exposure, starting from the embedded nine-knot Fuji calibration when available. A bare mosaic array uses zero supplied displacement. Its weights are bundled. Install the CA extra and use the same sensor ROI and noise options as Quality.

```sh
uv sync --locked --extra ca
.venv/bin/demosaic infer photo.raf corrected.tiff --mode direct-ca
```

For repeating detail in a dark capture, run `.venv/bin/demosaic infer photo.raf restored.tiff --mode spectral-ca` with the same CA extra. It uses the Quality checkpoint and pinned DINOv3 encoder together with bundled optical and decoder weights. It estimates the red/blue displacement on the full frame, including when exporting a crop. [Cab mesh, independent gap and sky checks](comparisons/spectral-ca/README.md)

In a research checkout, pass `--spectral-checkpoint PATH` with `--mode spectral-ca` to run a compatible endpoint. Use `src/demosaic/weights/spectral-ca-boundary.safetensors` for the [boundary-aware model](comparisons/spectral-boundary/README.md). The TIFF sidecar records the checkpoint path and SHA256. For the experimental single-pass optics models, select `src/demosaic/weights/spectral-ca-optical.safetensors` or `src/demosaic/weights/spectral-ca-optical-joint.safetensors`. On a camera RAW, add `--calibrated-optics` to use the spatially validated radial/translation fit, supported embedded lens profiles, aperture-derived blur and transported saturation validity. Add `--anchor-dark-noise` to allow narrow dark-patch fits to scale the camera noise prior. The report gives the tested cameras and limitations. [Calibration, timings and native images](comparisons/ca-optical-inverse/README.md) With TensorRT 11 installed, `--spectral-engine-dir .cache/spectral-engines` compiles the photographic backbone for the current GPU and tile size on first use. Subsequent exports reuse its cache and report the number of tiles processed by each engine. [SNR, artifact controls and native comparisons](comparisons/spectral-support/README.md)

The earlier `--mode quality --joint-ca` reproduces the material-fit experiment. That fit flattens some shaded surfaces, including the plaque stars. [Direct CA comparison and scope](comparisons/direct-ca/README.md) · [Historical material-fit report](comparisons/celebration/README.md)

## Repeating mesh crops

[Compare both fences, conditioning profiles and camera JPEGs](comparisons/unified-stage2/README.md#ochanomizu) · [Earlier experimental wire options and recipes](research-usage.md#repeating-mesh-crops)
