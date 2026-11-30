# Choosing a restoration mode

**Fast** is the default for full-size camera files. **Quality** is the slower mode for photographs where fine texture matters most. Both use the original Bayer samples and the same frozen DINOv3 encoder. Their restoration networks have different weights.

| | Fast | Quality |
| --- | --- | --- |
| Restoration trunk | 9 DRUNet residual blocks | 28 DRUNet residual blocks |
| Inference | 1472-pixel tiles, 16 overlap, batch 1, TensorRT | 512-pixel tiles, 64 overlap, batch 4, PyTorch |
| Best use | Rapid full-resolution exports, smooth flat areas | Fine brickwork, foliage and faint repeating structure |
| Fixed 427-photo mean | 36.633 dB | 37.247 dB |
| Known / unseen camera panels | 54.126 / 53.920 dB | 54.337 / 53.978 dB |

The scores compare the EMA checkpoints in the benchmark's FP32 evaluation policy. The shipping GPU commands use mixed precision. In the Ochanomizu crop, Quality retains more diagonal texture than Fast. Both miss fine wire crossings visible in the separate ISO 100 exposure. Fast applies a noise-aware grain filter, smooth-field correction and feathered overlaps. Quality uses the full restoration network without a post-process wire fit. [Native comparison](comparisons/README.md) · [Speed and image quality](native-corpus-budget.md) · [Comparable PSNR history](performance-history.md)

## Checkpoints

| Release weight | SHA256 | Training and evaluation record |
| --- | --- | --- |
| `fast.safetensors` | `8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d` | [Nine-block endpoint](native-corpus-100k.md#completed-100000-update-retrain) |
| `quality.safetensors` | `9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09` | [Full-trunk endpoint](full-corpus-long100k.md) |

Quality is the inference-only EMA export of training file SHA256 `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The chart uses that original file as its quality reference. Each release weight identifies its source checkpoint in its safetensors metadata. [Release downloads](https://github.com/dllu/demosaic/releases/tag/models-1)

## Full-model choices

[Inference guide](usage.md) · [Other camera comparisons](cross-camera-qualitative.md) · [Archived model and component comparisons](research-current-model.md)
