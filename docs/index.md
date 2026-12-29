# Documentation

Reviewed December 29, 2026. [Quickstart](../README.md) · [Choose a checkpoint](current-model.md) · [Six-model gallery](comparisons/unified-stage2/README.md)

## Restore photographs

| Task | Guide |
| --- | --- |
| Install Quality 2 or reproduce an earlier export | [Installation and inference](usage.md) · [Checkpoint hashes](current-model.md#checkpoints) |
| Change lens correction or calibrate noise | [Optical settings](usage.md#standalone-joint-restoration) · [Noise profiles](usage.md#noise-conditioning) |
| Edit a linear output | [TIFF scaling](usage.md#raw-and-tiff-conventions) · [DNG and darktable](dng-export.md) |
| Estimate 100 MP runtime | [GB10 measurements by policy](current-model.md#speed) · [Fast across nine files](native-corpus-budget.md) |

## Compare reconstructions

[Multiscale 12k](results/native-nafnet-multiscale-012000/report.md), [FiLM 12k](results/native-nafnet-film-012000/report.md), [Balance 12k](results/native-nafnet-balance-012000/report.md), [Fade 12k](results/native-nafnet-fade-012000/report.md), [Envelope 12k](results/native-nafnet-envelope-012000/report.md), [Locality 12k](results/native-nafnet-locality-012000/report.md), [Compact 12k](results/native-nafnet-compact-012000/report.md), [Bands 12k](results/native-nafnet-bands-012000/report.md), [Student 84k](results/native-nafnet-detail-student-084000/report.md), [Detail 72k](results/native-nafnet-detail-072000/report.md) and [Directional 24k](results/native-nafnet-directional-024000/report.md) have separate [full-panel results](performance-history.md) and [fixed crop reviews](nafnet-detail.md). The [Quality 2 review](results/quality2-preview/report.md) covers all 37 fixed cases and the 24k detail controls on the cab, plaque, bark and fur. The [native gallery](comparisons/unified-stage2/README.md) covers Unified Stage 2, bundled Unified V7, Fast, Quality, Direct CA and Spectral CA.

| Inspect | Images and measurement details |
| --- | --- |
| Color alignment and ringing | [Union Pacific plaque](comparisons/unified-stage2/README.md#union-pacific) · [Calibrated star row](results/native-nafnet-corpus-v2-optics-024000/calibrated-star-row.png) |
| Thin wires, foliage and flat sky | [Ochanomizu](comparisons/unified-stage2/README.md#ochanomizu) · [Platform archive](gfx-qualitative.md) · [Green mesh archive](gfx-green-mesh.md) · [False wire extensions](comparisons/spectral-support/README.md) |
| Noise and fine texture against exact RGB | [Bark, fur, rooftops and brickwork](comparisons/unified-stage2/README.md#exact-targets) |
| Night detail, sky and tile placement | [Guangzhou IFC at three conditioning levels](comparisons/unified-stage2/README.md#guangzhou-ifc) · [darktable and RawNIND processing](comparisons/ifc/README.md#processing) |
| Additional tests with Quality, V7 and Stage 2 | [Leica Q2, Sony a7R II and GFX50R](cross-camera-qualitative.md) · [Clipped ornament lights](comparisons/clipped-lights/README.md) |
| Reproduce images and scores | [Fixed observations and replay](fixed-qualitative.md) · [Photo and camera PSNR history](performance-history.md) |

## Research and training

- [Architecture](architecture.md) · [Training pipeline](training-pipeline.md) · [Corpus v2](corpus-v2.md) · [Image credits](credits/README.md)
- [Stage 1B and Stage 2](nafnet-continuation.md) · [Detail, directional correction and student training](nafnet-detail.md) · [Research questions](research.md)
- [Research checkout](../research/README.md) · [Experiment status](experiments.md) · [Storage](storage.md) · [Documentation maintenance](documentation-maintenance.md)
- [Detailed Unified studies](history/index-through-stage2.md) · [Research archive](research-index.md) · [Diary](../diary/index.md)
