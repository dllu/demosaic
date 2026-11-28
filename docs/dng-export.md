# Linear DNG and full-resolution JPEG export

`scripts/export_raw_dng.py` restores ordinary Bayer RAW/XMP pairs with a selected
checkpoint. It loads the model once, defaults to IEEE FP32 tiles, and writes a native
RGB16 DNG, a full-resolution sRGB JPEG, an adapted `.dng.xmp`, and a batch JSON
manifest. Source RAWs and XMPs remain read-only. The large-photo DNG writer uses four CPU workers per strip. [102 MP timing and LibRaw decode check](gb10-export.md#where-the-time-went)

```bash
source scripts/env.sh
PYTHONPATH=src uv run python scripts/export_raw_dng.py \
  /mnt/external/demosaic/models/v120-final20000.pt \
  '/path/to/raw/2023-12-31-17*.raf' \
  --only-with-xmp --suffix v120 \
  --output-dir ~/pictures/composites/2023-12-31-ochanomizu \
  --darktable-cli /opt/darktable/bin/darktable-cli --precision float16 --hot-pixels \
  --linear-headroom auto
```

With cached TensorRT FP16 engines, `--trt-fp16-encoder` also works for DNG and JPEG export. Both 1152-pixel GFX DNGs matched the corresponding linear TIFF on LibRaw decode. [Encoder comparison](gb10-encoder-precision.md#standing-gfx-comparisons)

For nearly uniform, partly clipped color at low ISO, `--partial-clipping` applies the sensor estimate before DNG encoding. The tested 102 MP Corpus DNG reproduced the edited TIFF in LibRaw. [Native examples and export cost](partial-clipping.md)

For a negative-exposure edit of white subjects, `--neutral-highlights --linear-headroom auto` reduces casts in jointly clipped areas before the DNG is encoded. Compare the original colors for saturated sky or colored lights. [Full-frame DNG check and exposure comparisons](neutral-highlights.md#full-frame-cost-and-editable-exports)

Quoted globs are expanded by the exporter. By default, every selected input needs
a matching `photo.raf.xmp` or `photo.xmp` (uppercase `.XMP` also works).
`--only-with-xmp` filters out inputs without sidecars. Existing outputs cause an
error before model loading; use `--overwrite` explicitly to replace a batch.
The required `--output-dir` authorizes that directory for this command without
changing the repository-wide output policy. Source directories and the original
Commons corpus are still protected. The script requires `darktable-cli` for
edited JPEGs; `exiftool` optionally copies capture EXIF using a restricted tag
list. The Python DNG writer itself needs neither executable nor extra codecs.

Noise conditioning uses a reliable input-only Haar estimate when identifiable,
otherwise the existing nominal ISO prior. Narrow brightness ranges often trigger
that fallback in night photographs. These priors are not measured camera
profiles. Supply both `--shot` and `--read` to use calibrated coefficients.
The manifest records the estimate, fallback, coefficients, checkpoint/source/XMP
hashes, tile settings, timings and output hashes for every completed image.
Timings are shared-machine observations, not a new model speed claim.

`--self-ensemble dihedral8` enables the optional [eight-view quality mode](dihedral-quality.md).
It uses eight exact sensor rotations/reflections per tile and averages linear
camera RGB before DNG/JPEG output. Hot-pixel correction still runs first. The
batch manifest and each DNG's inference provenance record the selected policy.

For simulated or otherwise known ADC-only input, add `--adc-detail --shot 0 --read 0`. The manifest records activation per frame. Estimated RAW noise and positive shot/read profiles bypass the option. [Quality, runtime and native comparisons](adc-detail.md)

## V120 batch timing

On the GB10 with cached DSCF3879 (102 MP), the V120 FP16 batch exported
the DNG, JPEG and adapted XMP in **39.27 s**, including process start,
model loading, darktable rendering and output hashing. Each row is one
fresh process on the same input and neutral XMP fixture, with 512-pixel
tiles, 64 overlap, batch four and shot/read 0.00128/6.5536e-6.

| Compute mode | Restoration | Complete export |
| --- | ---: | ---: |
| Autotuned IEEE FP32 | 116.31 s | 127.95 s |
| CUDA FP16 | 27.17 s | 39.27 s |
| CUDA FP16 with `--guard-highlights` | 56.42 s | 68.22 s |

Plain and guarded FP16 each reproduced all 305,987,556 DNG pixel codes
from their corresponding linear TIFF at scale 1. For highlight editing,
`--linear-headroom auto` fits each DNG to the restored frame and calibrates
its darktable sidecar. The 102 MP auto DNG took 38.42 s to export and
reproduced every code of the matching auto TIFF. [DNG highlight editing and native crops](dng-headroom.md) ·
[Unit-scale batch receipts](results/v120-linear-headroom-v1/dng.json) ·
[Precision comparison](v120-guarded-precision.md)

With `--tensorrt-cache .cache/tensorrt --fused-vst`, cached V120 FP16
exported the 102 MP auto-scale DNG, JPEG and sidecar in 31.80 s. The DNG
matched every channel code in its compiled TIFF. [Setup and measurements](v120-tensorrt.md)

The exporter also accepts `--fused-vst` for CUDA inverse-table evaluation
and `--skip-clipped-context` for camera-calibrated bypass of DINO on
heavily clipped tiles. Each image's inference record contains the active
policy and tile count. [Precision and clipped-tile measurements](clipped-context.md).

## Hot-pixel correction

`--hot-pixels` repairs isolated bright Bayer outliers **before the restoration
model sees them**, so correction is included in both the DNG and
JPEG. Enabling a darktable preview module after demosaicing cannot repair the
stored Bayer measurements; darktable's module skips RGB linear DNGs. The option
is explicit and off by default, preserving earlier comparison protocols.

The detector compares each site with its eight nearest neighbors of the same
Bayer phase (offsets of two sensor pixels). A candidate must exceed their maximum
by six noise standard deviations and be more than twice as bright. The minimum
excess is .005 in black-subtracted, white-normalized units. Before replacement,
an immediately neighboring site that exceeds its own phase median by three
noise standard deviations protects spatially coherent light detail. Remaining
candidates are replaced with the median of the eight same-phase neighbors.
The original RAW and input array remain unchanged. All decisions read unchanged
input, so results do not depend on processing strips or earlier corrections.

Thresholds are adjustable with `--hot-pixel-sigma`, `--hot-pixel-ratio` and
`--hot-pixel-min-delta`. The noise coefficients are the same ones supplied to
restoration. Counts, phase counts, parameters, coordinate hashes and selected
before/after values are stored in the DNG provenance and batch manifest. The
three-pixel image border, clusters and supported highlights are intentionally
left alone. A genuine unresolved single-color light remains ambiguous in a
single exposure; this is a conservative outlier detector, not a calibrated
sensor defect map. It does not change model weights or training data.

The [complete V112/stronger-RawNIND camera check](camera-outliers.md) now
documents a large localized improvement, mixed scene-level effects and
reference-contaminating fixed-coordinate points, with two native crop triplets.
Its ratio 8 follow-up is exploratory; library/CLI defaults and original benchmark
protocols remain unchanged.

For paired defects, `--hot-pixel-clusters` enables an optional seven-of-eight
neighbor rule and implies `--hot-pixels`. It checks line continuation before
discarding a bright neighbor, and requires another CFA color to corroborate a
small light. This handles same-phase pairs and diagonal pairs in the two green
phases. It leaves a four-pixel border unchanged. The original isolated mode
remains the default. [The roof-speck investigation](hot-pixel-clusters.md) records
confirmed recurring pairs, native V101 context comparisons and remaining
ambiguity for unresolved same-color lights and larger/mixed-color clusters.

On the private four-image GFX100S batch, the selected settings corrected 2,574 and
3,229 sites in the two ISO 6400 captures, and 767 and 1,001 in the ISO 100 captures.
The immediate-neighbor guard retained 1,242/980 additional candidates in the high
ISO frames, including inspected illuminated-façade detail. These are correction
counts, not verified physical defect counts. Original source images and their
sidecars remain read-only; private native before/after crops and machine
receipts stay with the exports. There is no new model-quality or speed claim.

## Output format and sidecars

The DNG contains unbalanced scene-linear camera RGB with three 16-bit channels,
PhotometricInterpretation `LinearRaw`, zero black, white 65535, the original
XYZ-to-camera matrix, inverse camera white balance, and an orientation tag.
White balance, display gamma, color rendering and XMP edits are not baked into
the DNG samples. The samples span camera values from zero to the selected
headroom, rounded once to 16 bits. Scale 1 is the default. Auto or a fixed
scale above 1 retains brighter predictions at the cost of coarser shadow
steps. DNG BaselineExposure records log₂(scale). Uncompressed storage uses
approximately six bytes per native pixel.
The standalone JPEG is quality97 / 4:4:4 by default, with an sRGB ICC profile.
Its dimensions include the orientation but never a downscaled preview.

The adapted darktable history retains exposure, color, tone, lens and sharpening
edits. It replaces the original RAW crop/black-level parameters with zero crop and black, sets the nominal
white point for the selected scale and disables CFA demosaicing, highlight reconstruction, hot-pixel
repair, RAW denoising and profiled denoising. This prevents processing the
restored data twice. `rawprepare` version2 is supported; unfamiliar versions
fail explicitly. The history's cached hashes are removed. Each darktable
invocation uses a temporary configuration, library and cache in the output
directory and CPU rendering; that temporary directory is removed on completion.
Some applications may display a different default rendering of a linear DNG;
the accompanying JPEG and `.dng.xmp` preserve the chosen darktable appearance.

`demosaic.dng.write_dng` is also a Python API for already restored H×W×3 floats;
pass `RawMetadata` returned by `read_raw`, which now retains camera make and the
original matrix. Old metadata without a matrix cannot produce a correctly
profiled DNG and fails explicitly. Existing TIFF inference is unchanged.

Validation covers independent LibRaw decoding, exact 16-bit pixels across partial
strips, orientation and color tags, neutral white balance, protected destinations,
and invalid-image atomicity. Optional darktable integration checks the original
sensor crop is not applied twice. A small CPU batch test exercises RAW decoding,
restoration, DNG/JPEG generation, hashing and refusal to overwrite originals.
Hot-pixel tests cover all four CFA phases, sparse changes, unchanged input,
noise-only data, line/edge/light protection and strip-boundary invariance.
The format follows the [Adobe DNG specification](https://helpx.adobe.com/camera-raw/desktop/dng-and-file-formats/digital-negative.html).
