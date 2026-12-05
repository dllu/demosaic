# Choosing a restoration mode

**Fast** is the default for full-size camera files. **Quality** is the slower mode for photographs where fine texture matters most. Both use the original Bayer samples and the same frozen DINOv3 encoder. Their restoration networks have different weights.

**Spectral CA** is an opt-in alternative for repeating detail under strong noise. It uses per-position calibration on the RAW measurements and the full Quality backbone. The released endpoint recovers 60–93% of the ISO 100 cab-mesh contrast in both directions under the two noise priors. Some left-side windows are substantially weaker and the right intersections appear too round. In matched RAW interventions this release transfers 13% of the injected contrast 6–12 pixels beyond its optical support, rising to 17% where another wire family continues. Quality transfers about 1% in both tests. The overcast sky stays visually close to Quality. The new training preserves highlight headroom on bright photos. Standard-panel results are 37.094 dB on 427 photos and 54.194 / 53.767 dB on known / unseen cameras. Three 102 MP cab exports took a median 28.86 s versus 30.82 s for Quality on the same GB10. A 475×244 plaque ROI took 5.43 s versus 4.63 s. [Measured contrast and ordinary photos](comparisons/spectral-ca/README.md) · [Texture leakage and support-model comparisons](comparisons/spectral-support/README.md)

The spatial and chromatic research checkpoints improve the mean on all three standard denoising panels. The [boundary model](comparisons/spectral-boundary/README.md) uses the trained spatial denoiser and optical readout, and tests the position of a wire boundary against the Bayer values. Its cab contrast reaches 64–87% across both directions and priors, and its star width is 3.39 pixels. Across 512 additional photographs it gains 0.096, 0.059 and 0.036 dB in total linear SNR at low, middle and high noise. A wire that ends still transfers 6.5% of its contrast into unchanged detector measurements 6–12 pixels away. Quality transfers less than 1%. The largest photographic regression is a green dashboard dial against black, where averaging the two Bayer orientations reduces SNR. On the GB10 a full 102 MP export takes 45.81 s with the TensorRT backbone, versus 31.08 s for Quality. [Trained components and artifact controls](comparisons/spectral-support/README.md)

Two single-pass research checkpoints use the calibrated original detector coordinates when updating an RGB estimate. The optical readout keeps 63–88% of the cab contrast. Its 427-photo score of 37.245 dB is close to Quality. Training the decoder and wire support together gains 0.17–0.18 dB over Quality in total linear SNR on 512 independent photographs, reduces false continuation to 4.9–5.2% and retains 57–77% of cab contrast. On the standard panels the joint decoder scores 37.245 / 54.336 / 53.909 dB. It also leaves more residual texture on exact flat targets before the export’s RAW-based smooth-region correction. Each model gives wider star edges than the two-pass boundary model. A calibrated Leica Q2 profile reduces a visible fringe on a rock highlight. [Source-bound panels, timings and native comparisons](comparisons/ca-optical-inverse/README.md)

**Direct CA** is the opt-in mode for photographs with visible lateral chromatic aberration. It uses per-pixel red and blue lens displacement during reconstruction. It retains measured shading across the plaque stars and separates the date and shields better than Quality with the same geometric correction. On 128 held-out photos with simulated optics it gains 1.67 dB over applying CA correction after the same network. On the general 427-photo test it scores 33.29 dB, with higher noise and weaker low-light texture than Quality. The earlier `--joint-ca` material fit flattened all three stars. [Plaque, optical controls and standing scenes](comparisons/direct-ca/README.md) · [Historical material fit](comparisons/celebration/README.md)

**Unified** packages the 33.03M sensor-frame attention DRUNet. A phase-shared stem, calibrated detector inputs, blind radial lens fit and a single signed-GAT decoder jointly restore Bayer data. On 427 photographs it scores 36.805 dB. The median plaque-star width is 2.67 px versus 4.13 px for geometrically corrected Quality, with a 0.06 px median RGB midpoint spread. On the separate 512-photo panel, its total SNR trails Quality by 0.81/0.57/0.40 dB. The matched 32.93M green-spectrum variant has slightly sharper star edges and gives up a small amount of general photo SNR and flat-field smoothness. Both run in approximately 31 seconds per 102 MP on the paired GB10 benchmark. [Packaged checkpoint and native report](comparisons/unified-frame/README.md) · [Matched bottleneck study](comparisons/unified-frame/spectrum.md)

| | Fast | Quality |
| --- | --- | --- |
| Restoration trunk | 9 DRUNet residual blocks | 28 DRUNet residual blocks |
| Inference | 1472-pixel tiles, 16 overlap, batch 1, TensorRT | 512-pixel tiles, 64 overlap, batch 4, PyTorch |
| Best use | Rapid full-resolution exports, smooth flat areas | Fine brickwork, foliage and faint repeating structure |
| Fixed 427-photo mean | 36.633 dB | 37.247 dB |
| Known / unseen camera panels | 54.126 / 53.920 dB | 54.337 / 53.978 dB |

The benchmark uses the EMA checkpoints in FP32. The released GPU modes use mixed precision. On the Ochanomizu platform fence both resolve diamonds that RawNIND renders as beads. Quality traces the wires more continuously. The much darker cab mesh exposes a limit of Fast even with its grain filter disabled. Transferring a noise profile from another ISO 6400 frame recovers some diagonal texture in both modes. [Matched crops and filter controls](comparisons/fence-replay.md) · [Speed and image quality](native-corpus-budget.md) · [Comparable PSNR history](performance-history.md)

Both modes fit smooth shading to the measured Bayer grid after tile blending. On Guangzhou IFC this reduces tile-aligned shadows and false open-sky texture. Quality at denoising ISO 700 keeps the helipad rim considerably clearer than automatic Fast. The 427-photo and camera scores above are checkpoint measurements from the original evaluation. The new inference policy has a separate native-crop review. [Sky, fences and exact-target checks](comparisons/smooth-sky/README.md)

Fast and Quality protect the cores of small lights when every Bayer phase clips. On DSCF3929 this removes a false blue center while preserving nearby blue and violet bulbs. Fully clipped cores have uncertain hue. [Native ornament crops and pixel measurements](comparisons/clipped-lights/README.md)

## Checkpoints

| Release weight | SHA256 | Training and evaluation record |
| --- | --- | --- |
| `fast.safetensors` | `8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d` | [Nine-block endpoint](native-corpus-100k.md#completed-100000-update-retrain) |
| `spectral-ca-measured.safetensors` | `bb8498ee6278e68a84a0e87d9c9ac5f1b65b07aa10dcf94c4b87f10b9d582a8b` | [Bundled EMA optical and decoder weights on the Quality backbone](comparisons/spectral-ca/README.md) |
| `ca-direct-v1.safetensors` | `288d93c4792f3050c33792cde8278afae80e9efe2335e20fd1a33c17e2ab71f7` | [Standalone model, bundled EMA](comparisons/direct-ca/README.md) |
| `quality.safetensors` | `9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09` | [Full-trunk endpoint](full-corpus-long100k.md) |

Quality is the inference-only EMA export of training file SHA256 `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The chart uses that original file as its quality reference. Each release weight identifies its source checkpoint in its safetensors metadata. [Release downloads](https://github.com/dllu/demosaic/releases/tag/models-1)

The 64k sensor-frame attention study improves the 6× headroom score by 3.17 dB over its wide parent. It still predicts a cyan white-light core, has stronger low-frequency chroma in dark sky, and can continue thin lines beyond their real boundaries. Changing the training material increases intact wire response and false response inside gaps. [Attention controls](comparisons/unified-frame/README.md#what-the-sensor-and-bottleneck-contribute) · [Matched training controls](comparisons/unified-frame/factorial.md#equal-step-results)

## Full-model choices

[Inference guide](usage.md) · [Other camera comparisons](cross-camera-qualitative.md) · [Archived model and component comparisons](research-current-model.md)
