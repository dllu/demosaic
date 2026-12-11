# Documentation

| I want to… | Start here |
| --- | --- |
| Restore a RAW, view the result or reuse a noise profile | [Inference guide](usage.md) |
| Choose between Fast and Quality | [Model guide](current-model.md) |
| Compare both modes with darktable and RawNIND | [Platform fence, cab mesh, bark and fur](comparisons/fence-replay.md) |
| Compare a faint rooftop helipad and open night sky | [Guangzhou IFC, camera JPEG, darktable, RawNIND, Fast and Quality](comparisons/ifc/README.md) |
| Measure dark cab wire contrast against the ISO 100 exposure | [Released Spectral CA](comparisons/spectral-ca/README.md) · [Boundary model, SNR and artifact tests](comparisons/spectral-boundary/README.md) · [Single-pass optics, calibrated CA and texture transfer](comparisons/ca-optical-inverse/README.md) · [Training studies](comparisons/spectral-support/README.md) |
| Inspect color fringing and native star-edge profiles | [Direct CA, geometric Quality, shaded plaque and Provia](comparisons/direct-ca/README.md) · [Historical material fit](comparisons/celebration/README.md) |
| Inspect the standalone signed-GAT model, train plaque, cab mesh and calibrated detector | [Packaged sensor-frame DRUNet](comparisons/unified-frame/README.md) · [Matched green-frequency bottleneck](comparisons/unified-frame/spectrum.md) · [Material training control](comparisons/unified-frame/factorial.md) · [Measured detector noise, optimizer trials and green-reference coordinates](comparisons/unified-frame/native-sensor.md) · [Wide spectral input and detector-noise study](comparisons/unified-frame/carrier-and-proximal.md) · [Paired optics and reference-domain SNR](comparisons/unified-frame/paired-optics.md) · [Decoder noise and four training controls](comparisons/unified-frame/training-controls.md) · [Signed interpolation and clipped highlights](comparisons/unified-frame/signed-interpolation.md) · [Longer paired-optics training, read likelihood and optical encoder](comparisons/unified-frame/camera-trajectory.md) · [Electronic read noise](comparisons/unified-frame/electronic-read-noise.md) · [Photographic motion, optical blur and broad color error](comparisons/unified-frame/photographic-response.md) · [Camera sampling and photographic surfaces](comparisons/unified-frame/source-sampling.md) · [Continuous sensor noise and optical teaching](comparisons/unified-frame/sensor-training-controls.md) · [Lens-width conditioning and the plaque](comparisons/unified-frame/optical-response.md) · [Repeat-exposure and subpixel-motion comparisons](comparisons/unified-frame/photo-variance-phase.md) · [Camera weight averaging, PSF initialization and optical teachers](comparisons/unified-frame/optical-teacher-controls.md) |
| [Independent Bayer readouts](comparisons/unified-frame/cfa-and-photographic-readouts.md) | Real photographic detail, Bayer-pattern errors, noise and measured-camera splits |
| [Crossed Bayer training and channel distillation](comparisons/unified-frame/single-decoder-comparison.md) | Optical response, camera generalization, RGB profiles and native artifact checks |
| [Noise and local green conditioning inside the decoder](comparisons/unified-frame/local-green-conditioning.md) | Both cab directions, flat-field noise and texture beyond a wire ending |
| [Photographic detail and texture beyond wire endings](comparisons/unified-frame/photographic-transfer.md) | Noise-matched filter control, true sensor radiance and matched native images |
| [Local native-backbone trials](comparisons/unified-frame/native-backbones.md) | [Warm NAFNet 80k, native crops and 102 MP GB10 timing](results/native-nafnet-warm-080000/report.md) · [Earlier NAFNet and NAF-X controls](comparisons/unified-frame/native-bakeoff-triage.md) |
| [Shared decoder training](comparisons/unified-frame/shared-decoder.md) | Stagewise calibration, end-to-end update and native photo targets |
| [Finite wire response](comparisons/unified-frame/material-partition.md) | Matched directional fits, fine mesh, open sky and exterior texture and the three-window detector |
| Reproduce the README and night-sky crops | [Fixed inputs, references and replay commands](fixed-qualitative.md) |
| Inspect known targets, other cameras or timings | [Fast benchmark](native-corpus-budget.md) · [Quality benchmark](full-corpus-long100k.md) · [PSNR history](performance-history.md) |
| Inspect the full platform or cab-fence reviews | [Platform, foliage, sky and chain link](gfx-qualitative.md) · [Cab fence and camera JPEGs](gfx-green-mesh.md) |
| Trace a Wikimedia photograph to its creator and license | [Image credits](credits/README.md) |
| Understand the model or reproduce the training data | [Overview diagrams](../README.md#how-it-works) · [Data preparation and sampling](training-pipeline.md) · [Corpus-v2 release and source audits](corpus-v2.md) |
| Export a linear DNG for darktable | [DNG export](dng-export.md) |
| Reproduce research | [Research checkout](../research/README.md) · [Experiment status](experiments.md) · [Full report index](research-index.md) |
| Find archived experiment artifacts or place a new run on the external SSD | [Workstation storage layout](storage.md) |
