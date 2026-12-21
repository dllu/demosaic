# Choosing a restoration mode

Reviewed December 20, 2026. [Run the CLI](usage.md) · [Compare all six checkpoints at native resolution](comparisons/unified-stage2/README.md)

**Unified Stage 2** is the best completed Unified checkpoint for general photo reconstruction. Use it if you have the separate NAFNet weights. For a fresh checkout, **Unified V7** runs with the included DRUNet weights. Both take a single Bayer exposure and need no DINOv3 download. **Fast** remains the default for throughput. **Quality** remains the [benchmark reference](../configs/current-model.json).

## Full-model choices

| Use case | Choice | What to watch for |
| --- | --- | --- |
| Everyday photography with calibrated optics | [Unified Stage 2](results/native-nafnet-corpus-v2-optics-024000/report.md) with `--mode unified --checkpoint PATH` | Strong ordinary-photo reconstruction and narrow star transitions. Test refined CA if the lens profile leaves color fringes. Sharpening can ring. Dark cab specks and incomplete crossings remain. |
| Standalone inference with bundled weights | [Unified V7](comparisons/unified-frame/README.md#completed-a100-run) with `--mode unified` | Clean star edges and continuous platform diamonds. Lower general PSNR and less detail in the left cab mesh at nominal ISO. |
| Large batches | [Fast](native-corpus-budget.md) | Shortest measured export. Faint wires and the rooftop rim can soften. |
| Deep shadows, high ISO, measured camera samples | [Quality](full-corpus-long100k.md) | Quieter night sky than Stage 2. Little fine mesh survives. The plain mode leaves color fringing. |
| Very dark repeating wires | [Spectral CA](comparisons/spectral-ca/README.md) | Strongest cab response of these six. Rounded openings and [texture beyond real wire ends](comparisons/spectral-support/README.md) make contrast alone unreliable. |
| Reproduce the earlier calibrated Bayer model | [Direct CA](comparisons/direct-ca/README.md) | Preserves star shading and reduces fringes. Relatively noisy, especially in the sky. |

## Photo and camera evidence

[Matched completed evaluations](performance-history.md) report sRGB PSNR over 427 photographs and measured CFA PSNR on two camera panels. These three averages have different targets. Compare methods within a column. The [native images](comparisons/unified-stage2/README.md) use their own sensor-grid policies.

| Checkpoint | All seven photo conditions (dB) | Known cameras (dB) | Unseen cameras (dB) |
| --- | ---: | ---: | ---: |
| Unified Stage 2 | **37.542** | 53.785 | 53.832 |
| Unified V7 | 36.805 | 53.132 | 52.832 |
| Fast | 36.633 | 54.126 | 53.920 |
| Quality | 37.247 | **54.337** | **53.978** |
| Spectral CA | 37.094 | 54.194 | 53.767 |
| Direct CA | 33.292 | 52.774 | 51.813 |

Stage 2 beats Quality on 416 of 427 source means across all seven conditions. Its **+0.295 dB** gain includes +1.162 dB on ADC-only and +0.508 dB on highlights. On the five ordinary conditions the mean is **37.524 vs 37.445 dB**. ISO 12800 and shadows individually favor Quality by 0.097 and 0.141 dB. [Paired comparisons](results/native-nafnet-corpus-v2-optics-024000/paired-primary.json)

The [Stage 1B parent](results/native-nafnet-warm-corpus-v2-240000/report.md) already achieves these scores. Stage 2 freezes the parent and learns a local optical correction. With no lens or blur information the three numerical panels stay unchanged. With refined calibration the [Union Pacific star transitions](comparisons/unified-stage2/README.md#union-pacific) narrow from 4.09 to 2.84 px. The [new detail training](nafnet-detail.md) is still experimental. The 100-update cab check has no full-panel score.

## Speed

For 100–102 MP RAW to linear RGB16 on an NVIDIA GB10, [Fast](native-corpus-budget.md) takes about 8–9 s with cached TensorRT engines. The [packaged V7 benchmark](comparisons/unified-frame/README.md#full-endpoints-and-costs) measured 36.60 s with embedded calibration on the cab frame. Timings come from different runs.

[Stage 2 export measurements](results/native-nafnet-corpus-v2-optics-024000/report.md#gb10-speed-and-spatial-support) include decoding and writing. The bounded TensorRT implementation took 66–67 s on the cab and platform, compared with about 33 s for Quality. Experimental 384 px tiles took 38.21 and 38.35 s on the cab. Engine builds are excluded. This layout changes the spatial context and still needs full quality evaluation. The gallery uses 512 px tiles for both Unified models.

## Checkpoints

| Inference file | SHA256 |
| --- | --- |
| `nafnet-corpus-v2-optics-024000.safetensors` (separate EMA) | `36fd164291490f62a4ec40cfef9bd8be32599b8e46761066fdec4fdca1ef8853` |
| `unified-gat-frame.safetensors` | `e5919cb653d15a893094201e0de126487fd7f6028a2a9fb12f5eca64d75c6c53` |
| `fast.safetensors` | `8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d` |
| `quality.safetensors` | `9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09` |
| `spectral-ca-measured.safetensors` | `bb8498ee6278e68a84a0e87d9c9ac5f1b65b07aa10dcf94c4b87f10b9d582a8b` |
| `ca-direct-v1.safetensors` | `288d93c4792f3050c33792cde8278afae80e9efe2335e20fd1a33c17e2ab71f7` |

The chart identifies Quality by its original [Corpus 100k](full-corpus-long100k.md) training checkpoint `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The table identifies its inference EMA. Spectral CA also uses the Quality backbone. [Fast and Quality downloads](https://github.com/dllu/demosaic/releases/tag/models-1) · [Bundled model selection](../src/demosaic/release_models.py)

The [Leica, Sony and GFX50R gallery](cross-camera-qualitative.md) and [clipped ornament study](comparisons/clipped-lights/README.md) include separate CPU replays of both Unified models alongside Quality. [Earlier model studies through Stage 2](history/current-model-through-stage2.md) · [Previous model and component archive](research-current-model.md)
