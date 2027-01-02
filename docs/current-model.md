# Choosing a restoration mode

Reviewed January 1, 2027. [Run the CLI](usage.md) · [Compare all six checkpoints at native resolution](comparisons/unified-stage2/README.md)

**Quality 2** is the preferred local installation. It runs the completed Stage 2 NAFNet with a correction for extreme negative sensor readings and a lens fit checked on unseen parts of the frame. [Install or select it](usage.md#standalone-joint-restoration) · [Native review and inference controls](results/quality2-preview/report.md)

The CLI uses Quality 2 when its SHA256-bound EMA is installed as `quality2.safetensors`. The weights are separate from the package. Fast remains the default without that file. **Quality** remains the [benchmark reference](../configs/current-model.json). The new policy has a native review and calibration tests. Full photo, camera and speed measurements below apply to the original policies.

## Full-model choices

| Use case | Choice | What to watch for |
| --- | --- | --- |
| Everyday photography | Quality 2 (`--mode quality2`) | The cab speck detector finds zero across both profiles. The plaque shows much less fringing. Some isolated colored points, bright rims and broken crossings remain. Use `--ca-prior embedded` for a trusted lens profile. |
| Deep shadows, high ISO and measured camera samples | [Quality](full-corpus-long100k.md) | Leads the original Stage 2 on both measured panels. Little fine cab mesh survives and the plain mode leaves fringes. |
| Throughput | [Fast](native-corpus-budget.md) | Shortest measured export. Faint wires and the rooftop rim can soften. |

### Earlier implementations

Keep [the original Stage 2 policy](results/native-nafnet-corpus-v2-optics-024000/report.md) for reproducing the published scores. The earlier standalone variants are retained for comparisons and compatibility. Their [six-model gallery](comparisons/unified-stage2/README.md) predates Quality 2.

- The bundled [V7 DRUNet](comparisons/unified-frame/full-sensor-registration.md) trails Stage 2 on all three broad panels. With refined calibration it still has narrower star transitions (2.44 vs 2.84 px) and lower central bright overshoot (0.51% vs 2.19%) in the original reviews.
- [Spectral CA](comparisons/spectral-ca/README.md) shows the strongest fine cab mesh but can [extend wires past gaps](comparisons/spectral-support/README.md). [Direct CA](comparisons/direct-ca/README.md) preserves star shading but leaves a noisy sky.

## Photo and camera evidence

[Matched completed evaluations](performance-history.md) report sRGB PSNR over 427 photographs and measured CFA PSNR on two camera panels. These three averages have different targets. Compare methods within a column. The [native images](comparisons/unified-stage2/README.md) use their own sensor-grid policies.

| Checkpoint | All seven photo conditions (dB) | Known cameras (dB) | Unseen cameras (dB) |
| --- | ---: | ---: | ---: |
| [Noise28 12k](results/native-nafnet-noise28-012000/report.md), zero lens prior | 37.363 | 54.015 | 53.773 |
| [Pairs28 12k](results/native-nafnet-pairs28-012000/report.md), zero lens prior | 37.363 | 54.036 | 53.764 |
| [Anchor28 12k](results/native-nafnet-anchor28-012000/report.md), zero lens prior | 37.377 | 54.037 | 53.746 |
| [General28 6k](results/native-nafnet-general28-006000/report.md), zero lens prior | 37.380 | 54.180 | 53.902 |
| [General28 9k](results/native-nafnet-general28-009000/report.md), zero lens prior | 37.369 | 54.105 | 53.816 |
| [Gentle28 6k](results/native-nafnet-gentle28-006000/report.md), zero lens prior | 37.386 | 54.165 | 53.934 |
| [Gentle28 9k](results/native-nafnet-gentle28-009000/report.md), zero lens prior | 37.381 | 54.086 | 53.863 |
| [General4 12k](results/native-nafnet-general4-012000/report.md), zero lens prior | 37.044 | 54.034 | 53.712 |
| [Gentle28 12k](results/native-nafnet-gentle28-012000/report.md), zero lens prior | 37.379 | 54.045 | 53.826 |
| [General28 12k](results/native-nafnet-general28-012000/report.md), zero lens prior | 37.365 | 54.004 | 53.751 |
| [Generalbase 12k](results/native-nafnet-generalbase-012000/report.md), zero lens prior | 37.327 | 54.048 | 53.740 |
| [Innovation 12k](results/native-nafnet-innovation-012000/report.md), zero lens prior | 37.328 | 54.079 | 53.758 |
| [Multiscale 12k](results/native-nafnet-multiscale-012000/report.md), zero lens prior | 37.261 | 54.001 | 53.634 |
| [FiLM 12k](results/native-nafnet-film-012000/report.md), zero lens prior | 37.254 | 54.097 | 53.759 |
| [Balance 12k](results/native-nafnet-balance-012000/report.md), zero lens prior | 37.256 | 54.072 | 53.721 |
| [Fade 12k](results/native-nafnet-fade-012000/report.md), zero lens prior | 37.364 | 54.163 | 53.830 |
| [Envelope 12k](results/native-nafnet-envelope-012000/report.md), zero lens prior | 37.398 | 54.126 | 53.800 |
| [Locality 12k](results/native-nafnet-locality-012000/report.md), zero lens prior | 37.399 | 54.128 | 53.811 |
| [Compact 12k](results/native-nafnet-compact-012000/report.md), zero lens prior | 37.400 | 54.119 | 53.802 |
| [Bands 12k](results/native-nafnet-bands-012000/report.md), zero lens prior | 37.399 | 54.119 | 53.803 |
| [Student 84k](results/native-nafnet-detail-student-084000/report.md), zero lens prior | 36.535 | 53.578 | 53.548 |
| [Detail 72k](results/native-nafnet-detail-072000/report.md) and [Directional 24k](results/native-nafnet-directional-024000/report.md), zero lens prior | **37.545** | 53.725 | 53.640 |
| Unified Stage 2 | 37.542 | 53.785 | 53.832 |
| Unified V7 | 36.805 | 53.132 | 52.832 |
| Fast | 36.633 | 54.126 | 53.920 |
| Quality | 37.247 | **54.337** | **53.978** |
| Spectral CA | 37.094 | 54.194 | 53.767 |
| Direct CA | 33.292 | 52.774 | 51.813 |

Stage 2 beats Quality on 416 of 427 source means across all seven conditions. Its **+0.295 dB** gain includes +1.162 dB on ADC-only and +0.508 dB on highlights. On the five ordinary conditions the mean is **37.524 vs 37.445 dB**. ISO 12800 and shadows individually favor Quality by 0.097 and 0.141 dB. [Paired comparisons](results/native-nafnet-corpus-v2-optics-024000/paired-primary.json)

[Stage 1B](results/native-nafnet-warm-corpus-v2-240000/report.md) and Stage 2 match on the three panels because the optical head receives zero lens shift and blur. The same holds for the [detail and directional pair](nafnet-detail.md#december-22-results). Neither pair measures Quality 2’s complete corrected policy.

The [Detail and Directional models](results/native-nafnet-directional-024000/cab-comparison.png) recover more of the right-hand cab mesh. Detail gains 0.025 dB in shadows and 0.019 dB at ISO 12800 over Stage 2. Quality still leads in both. Calibrated star transitions measure 2.68 px for Directional, 2.81 for the student and 2.84 for Stage 2. Measured camera losses, greater [wire leakage](results/native-nafnet-detail-072000/report.md#noise-and-fine-structure) and persistent bright rims argue for keeping the current default.

The [Compact and Bands models](nafnet-detail.md#december-27-selective-results) improve both camera panels over Directional. On ordinary photos they trail Quality by about 0.036 dB. The [right cab mesh](results/native-nafnet-compact-012000/cab-comparison.png) recovers much of the contrast lost in the 18-block student. Calibrated stars narrow to 2.59 px but worst bright overshoot reaches 5.85%. Both models pass the dark-speck check.

[Locality’s extra penalty](results/native-nafnet-locality-012000/report.md#wire-leakage) reduces the distant response to a crossing from 2.23 to 2.19 DN16 RMS versus Bands. Quality reaches 1.34. The response to intact wires weakens slightly. Locality’s [native mesh](results/native-nafnet-locality-012000/cab-comparison.png) looks close to Bands and both still trail Quality in shadows.

[Noise28 12k](results/native-nafnet-noise28-012000/report.md) changes general PSNR by −0.0013 dB versus General28. High-noise repeat SNR improves by 0.016 dB, leaving a 1.29 dB gap to Quality. The weakest nominal cab diagonal reaches only 14.76% of the independent reference. Narrow-overlap timings are pending. The [recovery queue](results/nafnet-recovery/report.md) will compare the actual deployment engines and read-corrected Quality 2 on canonical crops. Full-frame lens fitting is evaluated separately.

[Pairs28 12k](results/native-nafnet-pairs28-012000/report.md) reduces the distant response to a wire edit by 12% versus General28, with weaker mesh contrast in every direction and profile. Both [384/32 CLI times](results/native-nafnet-pairs28-012000/report.md#102-mp-export) exceed 30 s. Wider channel pooling helps left contrast at the expense of the right. [Native cab crops](results/native-nafnet-pairs28-012000/cab-comparison.png)

[Anchor28 12k](results/native-nafnet-anchor28-012000/report.md) recovers about 82% of General28’s photo PSNR loss from 6k to 12k, while both camera means still trail General28 at 6k. The 384/32 CLI averages [29.29 and 29.53 s](results/native-nafnet-anchor28-012000/report.md#102-mp-export). Repeat noise, gaps in the dim mesh and 7.05% worst calibrated star overshoot limit the benefit.

[General28 and Gentle28 at 6k and 9k](results/nafnet-refinement/report.md#compare-saved-weights) beat their own 12k weights on both camera means. General28 at 6k leads this group on ordinary photos. At 9k it has the strongest nominal left cab mesh, though crossings still break up. [General4 12k](results/native-nafnet-general4-012000/report.md) drops 0.283 dB against Generalbase and weakens the right mesh.

[Gentle28 12k](results/native-nafnet-gentle28-012000/report.md) gains 0.007 dB on ordinary photos over [General28 12k](results/native-nafnet-general28-012000/report.md) but still trails Quality by 0.197 dB at ISO 12800 and 0.221 dB in shadows. [Calibrated star width](results/native-nafnet-gentle28-012000/report.md#union-pacific-plaque) grows from 2.44 to 2.47 px and worst overshoot rises from 6.86% to 7.20%. Right cab mesh improves under both profiles. Gaps persist on the left.

[Generalbase and Innovation](results/nafnet-innovation/report.md#completed-pair) cut distant crossing response to 0.810 and 0.799 DN16 RMS. Both retain sharp calibrated stars but miss left cab crossings and trail original Stage 2 by about 0.165 dB on ordinary noise.

[Multiscale 12k](results/native-nafnet-multiscale-012000/report.md) cuts distant crossing response from 2.354 to 1.681 DN16 RMS versus FiLM. The left mesh weakens, six of eight contrast readings fall and both measured camera panels decline. Keep the public modes unchanged.

[Balance 12k](results/native-nafnet-balance-012000/report.md) and [FiLM 12k](results/native-nafnet-film-012000/report.md) retain 2.45 px star transitions. Both lose about 0.11 dB on full427 versus Fade and increase distant crossing leakage. FiLM improves seven of eight cab contrasts over Balance but still misses left crossings. See the [FiLM graph measurements](#speed) for a faster export policy.

[Fade 12k](results/native-nafnet-fade-012000/report.md) improves both small camera panels relative to Envelope but trails Quality by 0.062 dB on ordinary photos. It narrows the calibrated stars to 2.45 px at the cost of 7.26% worst overshoot. Six cab measurements weaken. Its fastest exports averaged 30.55 and 30.24 s.

[Envelope’s combined bound](results/native-nafnet-envelope-012000/report.md#union-pacific-plaque) keeps the star width at 2.59 px. Center-row overshoot falls from 2.61% to 1.76% versus Locality, but the maximum across five rows rises to 6.81%. The right cab mesh stays clear, the left still breaks up and the dark-speck count stays at zero. Ordinary photos trail Quality by 0.038 dB.

## Speed

For 100–102 MP RAW to linear RGB16 on an NVIDIA GB10, [Fast](native-corpus-budget.md) takes about 8–9 s with cached TensorRT engines. The [packaged V7 benchmark](comparisons/unified-frame/README.md#full-endpoints-and-costs) measured 36.60 s with embedded calibration on the cab frame. Timings come from different runs.

[Stage 2 export measurements](results/native-nafnet-corpus-v2-optics-024000/report.md#gb10-speed-and-spatial-support) include decoding and writing. The bounded TensorRT implementation took 66–67 s on the cab and platform, compared with about 33 s for Quality. Experimental 384 px tiles took 38.21 and 38.35 s on the cab. Engine builds are excluded. This layout changes the spatial context and still needs full quality evaluation. The gallery uses 512 px tiles for both Unified models. The [Detail](results/native-nafnet-detail-072000/report.md#102-mp-export) and [Directional](results/native-nafnet-directional-024000/report.md#102-mp-export) models take about 40–41 s with the 384 px layout and 65–66 s with the bounded layout.

The [18-block student](results/native-nafnet-detail-student-084000/report.md#102-mp-export) averaged 29.44 s on the cab and 29.35 s on the platform with 384 px tiles and 64 px overlap. Its bounded path took about 45 s. Separate native tests showed less distant wire leakage than Directional, weaker real mesh crossings and wider star transitions. Quality at the faster export settings remains unverified.

At 384 px with 32 px overlap, [Compact](results/native-nafnet-compact-012000/report.md#102-mp-export) averaged 32.7 s and [Bands](results/native-nafnet-bands-012000/report.md#102-mp-export) 31.7–31.9 s. The same architecture took 38–39 s with 64 px overlap. [Locality](results/native-nafnet-locality-012000/report.md#102-mp-export) took 41.8–50.7 s at 384/32 under variable GPU load, with paired Quality at 48–49 s.

[Envelope](results/native-nafnet-envelope-012000/report.md#102-mp-export) averaged 30.29 s on the cab and 30.34 s on the platform at 384/32. Paired Quality took 31.13 and 31.15 s. At 512/64, batch one took about 34.4 s and batch four about 37.6 s. Full-panel scores and fixed crops use different settings from the timed exports.

[FiLM with full optical CUDA Graph replay](results/nafnet-innovation/report.md#full-frame-timings) averaged **28.77 s on the cab repeat and 28.81 s on the platform** at 384/32. The same TensorRT engine without graph replay averaged 31.79 and 31.29 s. Both files matched byte for byte. The initial cab measurements varied with GPU load. This experimental layout still needs its own quality evaluation and the result does not establish Quality 2 speed.

The [Directional depth test](results/nafnet-depth/report.md#full-frame-depth-timings) averaged 28.93 and 28.80 s on a 28-block subset before retraining. The full teacher took 30.27 and 29.92 s. Neither timing includes the new learned models’ pooling and conditioning. The trained [General28](results/native-nafnet-general28-012000/report.md#102-mp-export) took 31.19 and 31.17 s including the CLI at 384/32 with optical graph replay. The same layout took [29.39 and 29.41 s on Gentle28](results/native-nafnet-gentle28-012000/report.md#102-mp-export). The Quality control also ran about 1.4 s faster in that session. The [GB10 benchmarks](results/nafnet-refinement/report.md#deployment-tests-first) put full-depth Directional at 29.43 and 29.35 s with native FP8 at 384/32. Its 37.545 dB photo score uses FP32. FP8 exceeds the usual error tolerance under synthetic stress and lacks broad PSNR validation. Encoder30 initialization reached 27.74 and 27.87 s at 448/32. Its trained weights are pending.

At 384/32 with optical graph replay, [Generalbase](results/native-nafnet-generalbase-012000/report.md#102-mp-export) took 29.39 and 29.36 s including the CLI. [Innovation](results/native-nafnet-innovation-012000/report.md#102-mp-export) took 31.15 and 30.76 s. Both reproduced their corresponding TIFFs without graph replay. The native quality review used larger tiles.

## Checkpoints

| Inference file | SHA256 |
| --- | --- |
| `nafnet-corpus-v2-optics-024000.safetensors` (local name `quality2.safetensors`) | `36fd164291490f62a4ec40cfef9bd8be32599b8e46761066fdec4fdca1ef8853` |
| `unified-gat-frame.safetensors` | `e5919cb653d15a893094201e0de126487fd7f6028a2a9fb12f5eca64d75c6c53` |
| `fast.safetensors` | `8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d` |
| `quality.safetensors` | `9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09` |
| `spectral-ca-measured.safetensors` | `bb8498ee6278e68a84a0e87d9c9ac5f1b65b07aa10dcf94c4b87f10b9d582a8b` |
| `ca-direct-v1.safetensors` | `288d93c4792f3050c33792cde8278afae80e9efe2335e20fd1a33c17e2ab71f7` |

The chart identifies Quality by its original [Corpus 100k](full-corpus-long100k.md) training checkpoint `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The table identifies its inference EMA. Spectral CA also uses the Quality backbone. [Fast and Quality downloads](https://github.com/dllu/demosaic/releases/tag/models-1) · [Bundled model selection](../src/demosaic/release_models.py)

The [Leica, Sony and GFX50R gallery](cross-camera-qualitative.md) and [clipped ornament study](comparisons/clipped-lights/README.md) include separate CPU replays of both Unified models alongside Quality. [Earlier model studies through Stage 2](history/current-model-through-stage2.md) · [Previous model and component archive](research-current-model.md)
