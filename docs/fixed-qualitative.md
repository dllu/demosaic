# Replaying the fixed qualitative comparisons

Reviewed January 1, 2027. [Noise28 12k](results/native-nafnet-noise28-012000/report.md) completed the 37 cases and the calibrated plaque. Worst star overshoot remains 6.87%. [Pairs28 12k](results/native-nafnet-pairs28-012000/report.md) completed all 37 cases at both channel pooling widths and the separate calibrated plaque. [Anchor28 12k](results/native-nafnet-anchor28-012000/report.md) completed all 37 cases and the separate calibrated plaque. [General4 12k](results/native-nafnet-general4-012000/report.md) and [General28 and Gentle28 at 6k and 9k](results/nafnet-refinement/report.md#compare-saved-weights) include all 37 cases and calibrated stars. The [Directional 384/32 review](results/nafnet-refinement/report.md#native-fp8-at-full-depth) compares FP16 and FP8. [Review map](nafnet-detail.md#january-1-refinement-results) · [Platform](gfx-qualitative.md) · [Cab mesh](gfx-green-mesh.md)

[Fade 12k](results/native-nafnet-fade-012000/report.md), [Envelope 12k](results/native-nafnet-envelope-012000/report.md), [Locality 12k](results/native-nafnet-locality-012000/report.md), [Compact 12k](results/native-nafnet-compact-012000/report.md), [Bands 12k](results/native-nafnet-bands-012000/report.md), [Student 84k](results/native-nafnet-detail-student-084000/report.md), [Detail 72k](results/native-nafnet-detail-072000/report.md) and [Directional 24k](results/native-nafnet-directional-024000/report.md) include all 37 cases and a separate calibrated plaque. The [Quality 2 review](results/quality2-preview/report.md#reproduction) includes the full fixed set and instructions for reproducing the matched controls. The [Unified Stage 2 gallery](comparisons/unified-stage2/README.md) brings together all 37 cases for Stage 2, the bundled V7 DRUNet, Fast, Quality, Direct CA and Spectral CA. The separate [three-camera](cross-camera-qualitative.md) and [ornament](comparisons/clipped-lights/README.md) replays use their own observations.

Use the same Bayer observations and native sensor coordinates for every model review. The [registry](../configs/fixed-qualitative.json) identifies each input and historical reference board by SHA256. It fixes the sensor rectangles, orientation, noise coefficients and display gain. All of the photographs, saved noise draws and capture siblings in this suite are held out of training.

| Scene | What to inspect | Reference and display |
| --- | --- | --- |
| Ochanomizu platform, DSCF3879 | Coarse chain link, foliage, building and overcast sky | Independent DSCF3880 ISO 100 AHD rendering. Nearby fitted noise profile, +2 EV. |
| Ochanomizu cab, DSCF3842 | Left and right fine green mesh at nominal ISO 6400 and the nearby profile | Independent DSCF3835 ISO 100 AHD and both camera JPEGs. RAW panels +4 EV. |
| Kentucky coffee-tree bark and raccoon fur | Fissures and individual hairs on the two frozen ISO 12800 RGGB observations | Exact synthetic RGB targets, 160×160 native at (48, 48), 0 EV. |
| Almaty rooftops and Handorf façade | Mortar, edges and small repeating structure within the original 102 MP synthetic sheet | Exact RGB targets. Frozen noise draw and full inference canvas, +3 EV. |
| Union Pacific celebration plaque, DSCF3689 | Stars, date, small shields, red/cyan rims and star shading, the wreath and six star transitions on visible-sensor row 3601 | Same-exposure Provia JPEG, independently registered. Full-frame fitted noise at ISO 250. RAW +2 EV. |
| Guangzhou IFC, DSCF5964 | Helipad rim, adjacent tower sky, a 96×96 halo, a shifted-grid control and four 512×512 open-sky regions | Same-exposure camera JPEG for the rim. Measured Bayer sites for the sky. Conditioning ISO 700, 1600 and 2500, +4 EV. |

[Plaque crops, star profiles and calibrated Quality](comparisons/celebration/README.md) include geometric controls using the same refined radial field, the embedded profile and an independent local measurement. Use `--mode direct-ca` for the standalone model, and `--mode quality --joint-ca` to reproduce the historical material fit. Use `--mode spectral-ca` for the jointly trained optical measurement path with the Quality backbone. [Released Spectral CA, signed cab contrast, plaque and sky](comparisons/spectral-ca/README.md) · [Four Spectral CA retrains](comparisons/spectral-support/README.md) · [Boundary model, native crops and texture-leakage tests](comparisons/spectral-boundary/README.md)

The direct review includes the date, letters, white rim, wreath and measured green samples inside the stars. [Direct CA review](comparisons/direct-ca/README.md)

The station ISO 100 photographs differ in aperture, exposure time and moving subjects. The IFC camera JPEG has its own tone curve and lens geometry. Only the simulated captures have exact targets. RawNIND and darktable crops in the gallery use matching native coordinates. The [IFC baselines](comparisons/ifc/README.md) use the fixed helipad and the central 256×256 pixels of the eastern sky region. [Station sources and processing](comparisons/fence-replay.md) · [Commons targets and credits](comparisons/README.md)

The two single-pass Spectral CA research checkpoints have standard and calibrated replays of all 37 regions. The comparison includes the stars and wreath, both Ochanomizu captures and all three IFC priors. [Single-pass optical models and native evidence](comparisons/ca-optical-inverse/README.md)

Both 64,000-update bottleneck models and the 13,000-update material branch have replays of all 37 registered cases. The reports include native plaque and mesh comparisons, IFC at all three noise settings and controls for pattern transfer outside the material. [Attention](comparisons/unified-frame/README.md#completed-a100-run) · [Green spectrum](comparisons/unified-frame/spectrum.md) · [Independent material states](comparisons/unified-frame/factorial.md#registered-native-crops)

The [standalone DRUNet-scale review](comparisons/unified-physics/README.md) also compares these 37 cases with Quality and Optical Joint, including the camera JPEG, star profiles and matched geometric correction on the plaque.

## Rebuild the Unified gallery

The [gallery builder](../scripts/build_unified_gallery.py) reads six original, hash-bound run receipts and their cached outputs. The [gallery manifest](comparisons/unified-stage2/gallery.json) lists run labels, source hashes and tile policies. It also records the registration of the separate refined plaque, which uses its own optical fit. This rebuild requires the local fixed cache and the original published baselines. It runs on CPU and leaves the published files untouched when you use the output path below.

```sh
source scripts/env.sh
out=.cache/fixed-qualitative/rebuilt-stage2
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/build_unified_gallery.py --output "$out"
.venv/bin/python scripts/score_cab_contrast.py --spatial-checks \
  --run plaque-v1-fast --run plaque-v1-quality --run direct-ca-v1-release \
  --run spectral-ca-measured-release --run unified-frame-v7 \
  --run native-nafnet-corpus-v2-optics-024000 --output "$out/cab-contrast.json"
```

The builder checks matching ROIs, noise parameters, exposure and saved hashes. After writing each PNG it compares every panel with its input pixels. To add another checkpoint, render it with a new label and preserve the previous board and receipt under their existing names.

## Additional CPU replays

The three-camera test uses two registered crops per camera, the supplied shot/read estimates and the full sensor grid. The camera board uses the previous Unified report’s EV convention. The second command applies the earlier gallery’s display multipliers to the same linear crops after verifying the first board pixel for pixel. The ornament replay reads the cached DSCF3929 pair and the original hash-checked Quality export. Run these in the full checkout with the local assets, approved DINOv3 cache and Stage 2 checkpoint. Choose a fresh output path for each new replay.

```sh
source scripts/env.sh
out=.cache/fixed-qualitative/extra-stage2
mkdir -p "$out"
ck=.cache/unified-v11/nafnet-corpus-v2-optics/nafnet-corpus-v2-optics-024000.safetensors
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python scripts/review_optical_cameras.py \
  "$out/three-cameras.json" "$ck" --compare-bundled "Unified S2" --save-crops "$out/linear"
.venv/bin/python scripts/render_camera_gains.py "$out/three-cameras.json" "$out/linear" "$out/camera-gains.json"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python scripts/review_unified_highlights.py \
  .cache/ornament-3929/*DSCF3929*.raf .cache/ornament-3929/*DSCF3929*.jpg "$out/tiffs" "$out" \
  --checkpoint "Unified V7" src/demosaic/weights/unified-gat-frame.safetensors \
  --checkpoint "Unified S2" "$ck"
```

## Cache and replay

From a full research checkout, install the evaluation and inference dependencies with `uv sync --locked --extra fast --extra eval --extra ca`. Configure the encoder as in the [inference guide](usage.md). The cache command verifies all source bytes, extracts each reference into an individual PNG and checks existing cached crops on repeat runs. It reads the existing local caches first. `--source-dir DIR` can point to a flat backup containing any missing inputs under their registered filenames. The personal full frames stay local. The synthetic sheet can also be rebuilt from the original 32 hash-bound prepared photos and recipes.

```sh
.venv/bin/python scripts/fixed_qualitative.py cache
ck=.cache/unified-v11/nafnet-corpus-v2-optics/nafnet-corpus-v2-optics-024000.safetensors
.venv/bin/python scripts/fixed_qualitative.py render --mode unified --label review-bundled
.venv/bin/python scripts/fixed_qualitative.py render --mode unified --checkpoint "$ck" --label review-stage2
.venv/bin/python scripts/fixed_qualitative.py render --mode fast --label review-fast
.venv/bin/python scripts/fixed_qualitative.py render --mode quality --label review-quality
```

The runner stores inputs under `.cache/fixed-qualitative/sources/`, fixed reference PNGs under `references/<registry SHA256>/`, and predictions under `runs/<label>/<scene>/<profile>/<region>/` within the same cache. Each result has native display pixels, floating-point camera RGB in sensor orientation, and a receipt binding inputs, checkpoint, inference settings, code and output hashes. IFC RGB panels rotate 90° counterclockwise for display. The shifted-grid control moves the tiling origin by 128 sensor columns and restores the same physical pixels. The RAW panels use the same white balance, matrix, exposure and sRGB transfer function within a comparison. The +4 EV display for IFC is independent of the editor pipeline.

To rebuild the earlier Fast and Quality comparison boards, use the labels of the two completed runs and a fresh output directory, then inspect the individual crops at 100%.

```sh
.venv/bin/python scripts/report_fixed_qualitative.py \
  --fast review-fast --quality review-quality \
  --output .cache/fixed-qualitative/public-boards
```

The report builds `ifc-methods.png`, `ifc-sky-texture.png` and `ifc-methods.json` from those two runs and the frozen external baselines. Refresh those three files in `docs/comparisons/ifc/` when the public modes change. The baseline rebuild is documented on the [IFC comparison page](comparisons/ifc/README.md).

For a new compatible training endpoint, render with `--checkpoint /path/to/endpoint` and the corresponding mode policy. Use a fresh label for every run and policy. For a component, evaluate the complete composed inference path and record its component identities. For lateral CA, render a third run with `--mode quality --joint-ca`, then use `scripts/report_ca_fixed.py --fast review-fast --quality review-quality --joint JOINT_LABEL --output NEW_DIRECTORY` to assemble all 37 native comparisons. Add `--direct DIRECT_LABEL` for the standalone model, `--spectral SPECTRAL_LABEL` for Spectral CA, and `--previous-spectral PARENT_LABEL` for its matched parent. To include historical IFC metrics and before-and-after boards in the training report, add `--previous-fast parent-fast --previous-quality parent-quality` to the report command and choose a fresh report directory. Link the comparison from the diary.

[Clipped-light replay against 0.2.1](comparisons/clipped-lights/README.md#fixed-set-replay) · [Smooth-sky boards and measurements](comparisons/smooth-sky/README.md) · [Bookkeeping after training](../AGENTS.md#bookkeeping-after-every-completed-training-run)
