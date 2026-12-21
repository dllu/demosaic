# Restoring a photograph

Reviewed December 20, 2026. The CLI restores one RGB pixel per visible sensor pixel from an ordinary 2×2 Bayer RAW. X-Trans and monochrome sensors are unsupported. [Compare models](current-model.md) · [Native examples](comparisons/unified-stage2/README.md)

## Install

Use Linux and Python 3.12 or newer. The lockfile targets CUDA 13 for GPU inference. Install ExifTool (`libimage-exiftool-perl` on Debian or Ubuntu) for camera, lens, aperture and ISO metadata. A sparse source checkout includes the inference code and bundled weights and skips the research galleries.

```sh
git clone --filter=blob:none --sparse https://github.com/dllu/demosaic.git
cd demosaic
git sparse-checkout set src third_party
uv sync --locked --extra ca
```

## Standalone joint restoration

**Quality 2** is the default when `quality2.safetensors` is installed in the model directory. It uses the [Stage 2 optical EMA](current-model.md#checkpoints) with a calibrated sensor correction and a spatial check on the lens fit. The wheel contains the implementation. The **443 MiB EMA is supplied separately**. Both CPU and CUDA inference work without a gated encoder.

For a one-off export, set `ck` to the checkpoint. The path here is the original training workstation path.

```sh
ck=.cache/unified-v11/nafnet-corpus-v2-optics/nafnet-corpus-v2-optics-024000.safetensors
.venv/bin/demosaic infer photo.raf photo-linear.tiff --mode quality2 --checkpoint "$ck" --preview photo-srgb.tiff
```

To use it by default, [install the local copy](../README.md#setup-and-inference). An editable source checkout also checks its own `.cache/demosaic/models/quality2.safetensors` if no user installation or cache override exists. On the research workstation, `source scripts/env.sh` selects that project cache directly. `demosaic infer --help` shows the resolved default. A file that fails the SHA256 check stops inference. When the file is absent the default remains [Fast](#fast-and-other-modes). For reproducible batch processing, choose `--mode quality2` explicitly so a missing file is an error.

**Without the separate file**, the earlier Unified V7 DRUNet runs directly from the bundled weights on CPU or CUDA. The original Stage 2 policy is also available for comparison.

```sh
.venv/bin/demosaic infer photo.raf photo-bundled.tiff --mode unified
.venv/bin/demosaic infer photo.raf photo-s2.tiff --mode unified --checkpoint "$ck"
```

The sidecar records the resolved mode, SHA256, noise coefficients and optical settings. Quality 2 and the original Stage 2 share the same weights (`36fd1642…`). Check `mode`, `read_likelihood` and `joint_ca.residual_fit` to distinguish their behavior. V7 starts with `e5919cb6`. [Matched inference controls](results/quality2-preview/report.md)

| Lens or blur option | Behavior |
| --- | --- |
| `--ca-prior auto` (default) | Quality 2 checks radial offsets on camera RAWs. Plain arrays receive no lens field. The earlier Unified policy uses the embedded profile if available. Without one V7 estimates a field internally and Stage 2 receives no explicit offsets. |
| `--ca-prior validated` | Keep a fitted offset for each color only when it reduces the median error on held-out quadrants by over 10%. This also works with `--mode unified`. |
| `--ca-prior refined` | Fit a radial field from the full Bayer exposure, even for a crop. This also works when there is no embedded profile. Try this if red or cyan rims remain. [Calibration tests](comparisons/unified-frame/full-sensor-registration.md) |
| `--ca-prior decentered` | On camera RAWs, also test a translation per color on held-out sensor patches. [Experimental fit and fallback](nafnet-detail.md#local-run) |
| `--ca-prior blind` or `embedded` | Ignore the lens table or require a supported table respectively. |
| `--blur-sigma R G B` | Supply three known optical blur widths in sensor pixels. Automatic inference uses aperture and pixel pitch when available. |

For a small saturated light with a dark or tinted center, try `--clipped-lights` in Quality 2 or Unified. It lifts a weak channel only where a compact source has a jointly saturated Bayer cell and a darker surround. It can change the tint of a genuinely colored clipped light. Check the preview against the default. [Ornament control](results/quality2-preview/report.md#night-sky-and-highlights)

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
| Restoration weights | `~/.cache/demosaic/models/{quality2,fast,quality}.safetensors` | `DEMOSAIC_MODEL_DIR` |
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

To replay Spectral CA on dark repeating detail, run `.venv/bin/demosaic infer photo.raf restored.tiff --mode spectral-ca` with the same CA extra. It uses the Quality checkpoint and pinned DINOv3 encoder together with bundled optical and decoder weights. It estimates the red/blue displacement on the full frame, including when exporting a crop. [Cab mesh, independent gap and sky checks](comparisons/spectral-ca/README.md)

In a research checkout, pass `--spectral-checkpoint PATH` with `--mode spectral-ca` to run a compatible endpoint. Use `src/demosaic/weights/spectral-ca-boundary.safetensors` for the [boundary-aware model](comparisons/spectral-boundary/README.md). The TIFF sidecar records the checkpoint path and SHA256. For the experimental single-pass optics models, select `src/demosaic/weights/spectral-ca-optical.safetensors` or `src/demosaic/weights/spectral-ca-optical-joint.safetensors`. On a camera RAW, add `--calibrated-optics` to use the spatially validated radial/translation fit, supported embedded lens profiles, aperture-derived blur and transported saturation validity. Add `--anchor-dark-noise` to allow narrow dark-patch fits to scale the camera noise prior. The report gives the tested cameras and limitations. [Calibration, timings and native images](comparisons/ca-optical-inverse/README.md) With TensorRT 11 installed, `--spectral-engine-dir .cache/spectral-engines` compiles the photographic backbone for the current GPU and tile size on first use. Subsequent exports reuse its cache and report the number of tiles processed by each engine. [SNR, artifact controls and native comparisons](comparisons/spectral-support/README.md)

The earlier `--mode quality --joint-ca` reproduces the material-fit experiment. That fit flattens some shaded surfaces, including the plaque stars. [Direct CA comparison and scope](comparisons/direct-ca/README.md) · [Historical material-fit report](comparisons/celebration/README.md)

## Repeating mesh crops

[Compare both fences, conditioning profiles and camera JPEGs](comparisons/unified-stage2/README.md#ochanomizu) · [Earlier experimental wire options and recipes](research-usage.md#repeating-mesh-crops)
