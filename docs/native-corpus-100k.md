# Native Corpus retraining for 102 MP exports

The fast Corpus preset scored 28.411 dB on 32 photographic windows in a 102 MP frame. Full Corpus with scene detail scored 31.914 dB on the same pixels. Fine rails can disappear and brickwork loses texture when most of the frame goes through 2× or 4× sensor binning. The packed multiscale student retained every Bayer sample, but its 12,000-update continuation used 48,000 target slots and scored 26.955 dB. The original Corpus run used 1.6 million. [Full-frame comparison](fast-scene-102.md) · [Packed student training and native boards](packed-unfolded-review.md)

## Training

`native-corpus-100k-v1` starts from Corpus 100k EMA, SHA256 `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The native trunk retains nine residual blocks. Every resampling convolution, native skip, camera adapter and DINO pyramid projection inherits its parent weights. All 9,606,656 restoration parameters learn. The DINOv3 ConvNeXt-Small backbone stays frozen. Block selection used the published development-photo measurements of sensitivity to removing individual blocks. Their effects in combination require retraining and direct evaluation. [Block selection evidence](results/v120-block-depth-v1/summary.json) · [Full recipe](../configs/native-corpus-100k.yaml)

The budget is 100,000 updates × 16 native 256×256 target crops. The source order matches the Corpus 100k run. It covers 90,778 Commons photos in shuffled epochs, with 106 public native training fields and 32 paired training scenes supplying the RAW domains. The peak learning rate is 0.0001, with 100 warmup updates and cosine decay. Training uses BF16 convolution and FP32 physical camera operations. The deployment profile uses FP16 TensorRT convolution, native 1152-pixel sensor tiles, overlap 64, batch one and adaptive DINO preview. The earlier local and spatial full-epoch continuations each finished 50,000 updates using the larger trunk. [Parent coverage](full-corpus-long100k.md) · [Completed whole-scene endpoints](scene-50000-cameras.md)

The new run started November 29. Its first deployment checks use a retained 1,000-update EMA checkpoint. The full 100k endpoint, its fixed 427-photo and measured-camera scores, and both standing GFX reviews are pending. The latest reviewed fast trained endpoint is the packed multiscale EMA at 12,000 continuation updates.

```bash
source scripts/env.sh
.venv/bin/demosaic train configs/native-corpus-100k.yaml \
  --initialize /mnt/external/demosaic/models/corpus-100k.pt
```

To continue the same optimizer, EMA, data order and learning-rate schedule after an interruption, use `--resume /mnt/external/demosaic/runs/native-corpus-100k-v1/last.pt` with the same config.
