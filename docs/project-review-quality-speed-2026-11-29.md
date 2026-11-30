# Project Review: Breaking the Fine-Detail and 102 MP Runtime Ceilings

**Review date:** 2026-11-29 (`America/Los_Angeles`)  
**Scope:** Read-only architectural, algorithmic, systems, and literature review of `demosaic` as of `HEAD` (`1a55a1bd`) plus the concurrent working-tree `fast_scene` measurements (`docs/fast-scene-102.md`). No existing code, checkpoints, configs, or receipts were modified.

---

## Executive Summary

After more than 200 documented experiments, `demosaic` has built a genuinely strong, physically grounded 16-bit joint demosaicing and denoising (JDD) pipeline: **Corpus 100k EMA** reaches **37.247 dB** on the fixed 427-photo benchmark (+2.35 dB over V43; +0.207 dB over V120), **54.337 / 53.978 dB** on known/unseen measured-CFA camera panels, and **10.06 s warm / 10.96 s fresh** on a 102 MP GFX100S frame on the NVIDIA GB10 using cached FP16 TensorRT engines and 1152-pixel adaptive-DINO tiles ([gb10-tile-readback.md](gb10-tile-readback.md), [full-corpus-long100k.md](full-corpus-long100k.md)).

However, the project has hit **two structural ceilings** that incremental tuning of the current stack cannot break:

1. **The Fine-Detail Ceiling:** Scaling training 5× from V120 (20k) to Corpus 100k (1.6M target slots) reduced ISO 6400 weak-band MSE by **95% through lower noise variance** while leaving signed weak-detail recovery stuck near **12%** on the 64-photo faint panel and **36.5%** at ISO 12800 ([full-corpus-faint-noise.md](full-corpus-faint-noise.md), [full-corpus-long100k-weak-band.md](full-corpus-long100k-weak-band.md)). Meanwhile, ~100+ follow-up studies on analytical Bayer carrier/phase/gap post-filters (`--scene-detail`) recover periodic diagonal wire strands (0.56% → 27.04% synthetic weak mesh contrast) only at the cost of **25.72 s of CPU runtime** (43.87 s total), **false continuation inside true gaps** (0.19 → 2.17 DN16), and zero help for non-periodic fine detail (foliage veins, fur, fine brickwork, clipped flower petals).
2. **The GB10 Runtime Ceiling:** Meeting the 10-second launch-to-exit goal on 102 MP with `--fast-scene-detail` (9.26–9.79 s) currently requires downsampling 86.5% of the frame to 2× or 4× coarser resolution before the neural network, sacrificing **3.50 dB** on exact-target photography (31.91 → 28.41 dB) and erasing thin rails ([fast-scene-102.md](fast-scene-102.md)).

Both ceilings stem from **fixable architectural, objective, data, and hardware-mapping choices**, not fundamental limits of the task:

| Bottleneck | Root Cause in Current Codebase | Highest-Leverage Fix |
| --- | --- | --- |
| **Weak fine details erased at high ISO** | Strictly pixelwise MMSE/Charbonnier loss ([losses.py](../src/demosaic/losses.py)) forces $\mathbb{E}[x \mid y]$ phase-averaging; 2019 local `DRUNet` lacks attention, frequency/wavelet paths, or iterative data consistency. | Modern **dual-domain / CFA-native backbone** (NAFNet/KBNet/MambaIRv2 + DWT/Fourier) with **deep unfolding (HQS/PGD)** + **DTCWT/Focal-Frequency/log-luminance loss**, plus an opt-in **Posterior-Mean Rectified Flow (PMRF)** or **tunable detail-transport refiner**. |
| **Bright lights crush dark detail & create tile seams** | Per-tile `amin`/`amax` normalization ([pretrained_rgb.py](../src/demosaic/pretrained_rgb.py#L211-L260)) rescales contrast and noise maps discontinuously per tile. | **Global/physical GAT scaling** (tile-invariant `asinh`/exposure-anchored coordinates) — restores dark-shadow dynamic range, improves 1152px detail, and enables smaller overlap (16–24 px). |
| **DINOv3 blind in shadows & blown highlights** | Frozen DINO receives raw un-denoised, un-exposed `render(malvar(packed))` ([pretrained_rgb.py](../src/demosaic/pretrained_rgb.py#L785-L885)), which is near-black noise soup at −4 EV and flat white at clipping; fused only via additive bias. | **Exposure-normalized, tone-compressed, lightly pre-filtered preview** for DINO + **FiLM/SFT modulation** + **1× multi-scale whole-image pass** replacing redundant per-tile DINO. |
| **Real-camera & dark-mottle sim-to-real gap** | `optical_blur_probability = 0` ([training-pipeline.md](training-pipeline.md)); pure i.i.d. Poisson+Gaussian noise ([noise.py](../src/demosaic/noise.py)); 100% sRGB-gamut Wikimedia targets; 256×256 fixed training crops. | **Physics-based CMOS noise (ELD/PMN: Tukey Lambda read noise, row noise, hot pixels, PRNU)** + **real optical PSF/CA** + **wide-gamut color augmentation** + **progressive crop training (256→512)**. |
| **102 MP takes 10–18 s (full quality) or 44 s (`--scene-detail`)** | GB10 has massive Tensor Cores (~200–1000 TFLOPS) but only **273 GB/s LPDDR5X** bandwidth. Full-resolution 64-ch `DRUNet` (~281 TMAC, 16 full-res 3×3 convs) is memory-bandwidth-starved; DINO FPN runs in eager PyTorch; no CUDA Graphs; TRT `level=2`; `--scene-detail` runs Python/SciPy loops on CPU. | **Immediate (no retrain):** fuse DINO FPN into TRT, `builder_optimization_level=5`, CUDA Graphs, GPU-port `--scene-detail` (25.7 s → <0.5 s). **Next-gen (3–5 s at full quality):** **lossless 2×2 packed-Bayer (H/2×W/2) GAT+DWT student** distilled from Corpus 100k + clean GT, with **Blackwell FP8-QAT** (`ModelOpt`). |

---

## Part 1: Deep Audit of the Current System

### 1.1 Architectural & Mathematical Bottlenecks in `PretrainedRgbDemosaic`

Inspecting [pretrained_rgb.py](../src/demosaic/pretrained_rgb.py), [dino_pyramid.py](../src/demosaic/dino_pyramid.py), [losses.py](../src/demosaic/losses.py), and [vst.py](../src/demosaic/vst.py) exposes five concrete structural weaknesses:

#### A. Per-Tile Min/Max Normalization Destroys Contrast Invariance and Creates Seams
In [pretrained_rgb.py](../src/demosaic/pretrained_rgb.py#L211-L260), `physical_rgb_features()` normalizes each tile independently using its own extrema:

```python
offset = rgb.amin((1, 2, 3), keepdim=True)
image_range = rgb.amax((1, 2, 3), keepdim=True) - offset
span = torch.maximum(image_range, 8 * sigma.amax((1, 2, 3), keepdim=True))
normalized = (rgb - offset) / span
noise = (sigma / span).expand(-1, -1, 2 * h, 2 * w)
```

This creates four compounding problems on high-resolution photography:
1. **Dynamic-range crushing:** If a single bright lamp or specular glint enters a 512×512 or 1152×1152 tile, `span` jumps by 5×–20×. Every weak shadow detail in that tile (such as a 2%-contrast dark fence) is scaled down by the same factor, pushing subtle gradients near FP16 precision limits and feeding an artificially tiny `sigma / span` to DRUNet.
2. **Tile-size degradation:** Larger tiles (1152×1152 = 5.06× the area of 512×512) are statistically much more likely to contain an outlier highlight or deep black pixel, directly explaining why 1152-pixel tiles lost ISO 100 fine texture compared to 512-pixel tiles in [gb10-tile-geometry.md](gb10-tile-geometry.md).
3. **Seam errors & forced 64-pixel overlap:** Two overlapping tiles see completely different `offset` and `span` values. When overlap was reduced from 64 to 32 pixels ([corpus100k-overlap.md](corpus100k-overlap.md)), full-frame RMS jumped to **11.50 DN16** specifically near bright lights and seams.
4. **Unnecessary legacy artifact:** Because the Generalized Anscombe Transform (GAT, [vst.py](../src/demosaic/vst.py)) already stabilizes noise variance to $\sigma \approx 1$ across the entire intensity range, per-tile min/max scaling exists only to appease the 2021 `[0, 1]`-pretrained DRUNet weights! A global, tile-invariant compression (e.g., fixed `asinh(z / s)` or frame-whitepoint-anchored GAT scaling) eliminates all four defects simultaneously.

#### B. A 2019-Era Local Backbone (`DRUNet`) Operating on Pre-Demosaiced Malvar RGB
- **No non-local, dynamic, or frequency primitives:** `RgbRestorationTrunk` ([pretrained_rgb.py](../src/demosaic/pretrained_rgb.py#L43-L140)) consists purely of 28 `3×3 Conv → ReLU → 3×3 Conv` residual blocks (`64/128/256/512`). It has no spatial or channel self-attention, no state-space long-range propagation, no dynamic/spatially-adaptive kernels, and no frequency/wavelet decomposition. Its effective receptive field is severely local and isotropic — poorly matched to integrating weak coherent lines or repeating meshes over 64–256 px baselines.
- **Early Malvar correlation before denoising:** Before the trunk runs, `malvar(z, colors)` ([cfa.py](../src/demosaic/cfa.py#L113-L186)) applies fixed 5×5 linear filters to noisy GAT Bayer samples. This correlates previously independent per-pixel shot/read noise across RGB channels and spatial neighbors, and introduces aliasing/zippering on near-Nyquist structures. The true sparse Bayer measurements are injected only **once** at layer 0 via a single 1×1 `measurement_adapter(21 → 64)`. There is no iterative data-consistency projection (unfolded HQS/ADMM/PGD) inside the network to verify predictions against actual CFA sites.
- **No explicit green-first guidance:** In a Bayer array, green is sampled at 2× the spatial density of red and blue (quincunx lattice). Standard RGB DRUNet treats R, G, B symmetrically after Malvar instead of exploiting clean high-frequency green structure to guide R/B recovery (as in SGNet and modern CFA-aware networks).

#### C. Frozen DINOv3 Receives Noise-Corrupted, Un-Exposed, Clipped Previews
In [pretrained_rgb.py](../src/demosaic/pretrained_rgb.py#L785) and [pretrained_rgb.py](../src/demosaic/pretrained_rgb.py#L882), DINOv3 ConvNeXt-Small receives `render(malvar(packed), wb, matrix)` directly:
- **Shadow blindness:** On underexposed high-ISO captures like DSCF3842 (the green cab mesh, displayed at **×16 = +4 EV**), raw linear values are ~`0.001–0.01`, which `linear_to_srgb()` maps into dark, heavy-chroma-noise soup (`0.01–0.10` sRGB). A frozen foundation model pretrained on well-exposed clean photographs cannot extract meaningful semantic structure from un-exposed noisy Malvar pixels.
- **Highlight blindness:** On overexposed regions, `render()` clamps to `[0, 1]` before DINO runs, turning textured highlights into flat `(1, 1, 1)` white rectangles. This directly explains why simply **turning DINO off** on clipped tiles (`--skip-clipped-context`) jumped the Corpus 100k yellow dahlia from **27.70 → 29.06 dB** ([clipped-context.md](clipped-context.md))!
- **Additive-only fusion:** [dino_pyramid.py](../src/demosaic/dino_pyramid.py#L133-L152) injects DINO features strictly as additive offsets (`x + offset * gate`) into `x2, x3, x4`. Additive offsets cannot multiplicatively gate/modulate denoising strength or directional filtering the way **FiLM / SFT (Spatial Feature Transform)** or **cross-attention** does.
- **Scale mismatch in `WholeSceneRestorer`:** In [scene_restoration.py](../src/demosaic/scene_restoration.py), whole-image previews are capped at `long_side=1024`. On a 102 MP GFX100S image (`11662×8746`), a 160×160 native cab ROI shrinks to **14×14 pixels** (less than one stride-16/32 token) and covers **0.26–0.58%** of the scene, compared to **10.02%** median coverage during training ([training-scale-pipeline-review-2026-11-17.md](training-scale-pipeline-review-2026-11-17.md#L82-L88)). That 20×–40× scale mismatch explains why aligned vs. shuffled whole-scene context yielded near-identical fine-detail scores.

#### D. Loss Function & The Fundamental MMSE Blur Ceiling
In [losses.py](../src/demosaic/losses.py#L242), Corpus 100k is trained with:
$$\mathcal{L} = \mathcal{L}_{\text{Charb,lin}} + 0.5\,\mathcal{L}_{\text{Charb,sRGB}} + 0.1\,\mathcal{L}_{\text{grad}} + 0.1\,\mathcal{L}_{\text{highlight}} + 0.1\,\mathcal{L}_{\text{sensor}}$$

Three fundamental limitations arise directly from this objective:
1. **MMSE / L1 Posterior-Averaging Collapse:** Under high ISO (6400–12800), faint high-frequency details (wires, leaves, fur, fabric) have genuine uncertainty in exact sub-pixel phase and amplitude given noisy Bayer samples. Any strictly pixelwise distortion loss ($L_2$, $L_1$, Charbonnier) forces the optimal network to predict the **posterior mean/median**, which mathematically averages over plausible phases and **cancels out oscillating high-frequency signals** (Blau & Michaeli, CVPR 2018; Ohayon et al., ICML 2024). The project's own repeat-noise analysis ([full-corpus-faint-noise.md](full-corpus-faint-noise.md)) directly confirmed this: 95% of Corpus 100k's weak-band MSE gain over V120 was variance reduction, not signal amplitude recovery.
2. **Severe Shadow Under-Weighting:** Linear camera Charbonnier (`epsilon = 1e-3`) weights a 1% relative error in bright highlights (`0.50`) **100× more** than a 1% relative error in dark shadows (`0.005`), and even sRGB gamma transitions to a linear slope (`12.92x`) below `0.00313`. The existing `noise_normalized_sensor_loss` and `multiscale_sensor_loss` in [losses.py](../src/demosaic/losses.py#L102-L160) were left disabled (`weight=0.0`) in Corpus 100k, and no **log-luminance (stop-domain)** loss is used — despite [scene-detail.md](scene-detail.md#L29) observing that stop-domain error strongly tracks perceptual shadow/wall mottle.
3. **No Directional / Spectral / Multi-Scale Structure Loss:** The `gradient` term is a 1-pixel horizontal/vertical `torch.diff` in sRGB. It is blind to diagonal orientations (like a 45° chain-link/cab mesh), multi-scale textures, and spectral bias (neural networks naturally converge far slower on high spatial frequencies).

#### E. Data, Optics, and Real-Sensor Physics Gaps
Inspecting [data.py](../src/demosaic/data.py), [noise.py](../src/demosaic/noise.py), and [training-pipeline.md](training-pipeline.md):
- **Zero optical blur / lens MTF / chromatic aberration:** Current training recipes set `optical_blur_probability: 0.0`. Yet [sensor-optical-transfer.md](sensor-optical-transfer.md) demonstrated that realistic optical blur ($\sigma = 0.55\text{–}0.85$ px) drops weak-wire recovery from 22.44% down to 14.59%. Real lenses also have lateral chromatic aberration (per-channel R/B shifts) and defocus PSF roll-off.
- **Over-simplified i.i.d. Poisson-Gaussian noise:** [noise.py](../src/demosaic/noise.py) simulates only pure Poisson shot noise + i.i.d. Gaussian read noise + uniform 16-bit quantization. Real cameras (GFX100S, GFX50R, Q2, a7R II) exhibit **heavy-tailed non-Gaussian read noise** (modeled by Tukey Lambda distributions), **row/column readout banding**, **hot/warm pixel clusters** (explaining the persistent cyan/blue speck in DSCF3842 left cab!), **dark-current shading / black-level offset drift**, and **PRNU**.
- **Strict sRGB gamut ceiling:** Wikimedia Commons Quality Images are 8-bit sRGB JPEGs converted to linear sRGB. Every synthetic camera training patch therefore originates strictly inside the sRGB color gamut. Real cameras capture wide-gamut colors (vivid yellow dahlias, saturated LEDs, foliage) outside sRGB, causing out-of-distribution extrapolations that manifest as large ADC flat-palette color biases (up to 1,490+ DN16 raw error in [current-model.md](current-model.md#L207)) and unseen-camera regressions.
- **Fixed 256×256 training crops:** Training exclusively on 256×256 patches caps learned spatial context, even though inference runs at 512–1152 px and the project's own [optical-raw-evidence.md](optical-raw-evidence.md) proved that widening coherent support from 32→64 px raises weak-wire detection from 49.2% to 90.2%.

---

### 1.2 Hardware Roofline & Systems Audit on NVIDIA GB10 (`sm_121`)

The target hardware — **NVIDIA DGX Spark (GB10 Grace Blackwell Superchip)** — has an unusual compute-to-bandwidth profile that dictates what optimizations actually matter:

| Hardware Parameter | NVIDIA GB10 (DGX Spark) | Implication for `demosaic` |
| --- | --- | --- |
| Architecture | Blackwell (`sm_121`), 5th-gen Tensor Cores | Native FP16, **FP8 (E4M3/E5M2)**, and **NVFP4** acceleration |
| Peak Tensor Compute | ~200 TFLOPS FP16, ~500 TFLOPS FP8, ~1000 TOPS FP4 (sparse) | Compute is abundant for dense matrix/conv math |
| Unified Memory | 128 GB LPDDR5X-8533 (256-bit), **273 GB/s** shared CPU/GPU | **Severely memory-bandwidth-bound** compared to discrete GDDR/HBM GPUs! |
| FP16 Ridge Point | $\approx 200\text{ TFLOPS} / 0.273\text{ TB/s} \approx \mathbf{730\text{ FLOPs/byte}}$ | Any layer with arithmetic intensity $< 730\text{ FLOPs/byte}$ is **memory-bound**, not compute-bound |

#### Why Current Corpus 100k Stalls at ~10.0–14.5 s on 102 MP
1. **DRUNet's full-resolution stages violate the GB10 roofline:**
   - Across 520 tiles at 512×512 (136.3 MP processed due to 34% overlap), the 56 dense 3×3 residual convolutions execute **~281 TMAC (~562 TFLOPs)** ([weak-detail-global-context-production-review-2026-11-16.md](weak-detail-global-context-production-review-2026-11-16.md#L303-L326)). At 1152×1152 (`88 tiles = 116.8 MP`, 14.5% overlap), it is still **~241 TMAC**.
   - Worse, **16 of the 56 convolutions** (`m_down1` + `m_up1`, 64 channels at full tile resolution) have an arithmetic intensity of only **~288 FLOPs/byte** in FP16 — **2.5× below GB10's ridge point**! A single `1×64×1152×1152` FP16 feature map is **162 MB**, vastly exceeding L2 cache and forcing repeated LPDDR5X round-trips at 273 GB/s.
   - Measured timings confirm this: at 1152/B1 with adaptive DINO, the **DRUNet TRT trunk alone takes 7.75–8.02 s** out of the 10.06 s total restore ([gb10-encoder-precision.md](gb10-encoder-precision.md#L22-L27), [gb10-tile-readback.md](gb10-tile-readback.md#L9-L14)).
2. **Engine fragmentation & eager PyTorch glue ([trt_graph.py](../src/demosaic/trt_graph.py), [trt_inference.py](../src/demosaic/trt_inference.py)):**
   - Every batch executes: PyTorch `pack` → Triton `malvar` → PyTorch `render` → **TRT Engine 1 (DINO stages 0..3 → 4 FP32 tensors written to LPDDR5X)** → **Eager PyTorch FPN (`laterals`, `interpolate`, `smooth`, `projections`, `gates`)** → Triton `project_input_head` → **TRT Engine 2 (DRUNet)** → Triton `output_rgb` → Triton `vst_cuda` → pinned D2H copy.
   - The DRUNet TRT plan is built with `builder_optimization_level = 2` ([trt_inference.py](../src/demosaic/trt_inference.py#L207)) rather than TensorRT 11's max fusion levels (4–5), and `config.max_aux_streams = 0` ([trt_graph.py](../src/demosaic/trt_graph.py#L130)).
   - No **CUDA Graph capture** is used; every batch re-validates shapes, allocates `torch.empty_strided` outputs, and submits dozens of separate kernels from Python.
3. **CPU-bound `--scene-detail` (25.72 s of a 43.87 s export!):**
   - [scene_plane.py](../src/demosaic/scene_plane.py#L175-L219) loops in Python over every 160×160 cell (~4,000 cells on 102 MP), calling `scipy.ndimage.gaussian_filter`, NumPy plane fits, and `scipy.fft.rfft2` on CPU! Moving this to batched PyTorch/Triton GPU kernels (as partially piloted in [fast_scene.py](../src/demosaic/fast_scene.py)) is a massive, quality-preserving speedup.
4. **Why earlier `packed-isotropic` (V72/V73) and `FP8 PTQ` pilots gave false negatives:**
   - `packed_isotropic.py` ([packed_isotropic.py](../src/demosaic/packed_isotropic.py)) scored ~29 dB not because packed-Bayer processing is inherently bad, but because it **omitted GAT stabilization**, **omitted physical anchors**, used **bilinear instead of Malvar**, **unshuffled a second time to quarter resolution (H/4×W/4)**, and trained from scratch without distillation.
   - The FP8 pilot ([corpus100k-faster-inference.md](corpus100k-faster-inference.md), [fast-scene-102.md](fast-scene-102.md#L34)) used **post-training quantization (PTQ)** on a network trained without quantization awareness, causing 8.42 DN16 quiet-chroma drift and unoptimized Q/DQ placement. **FP8 Quantization-Aware Training (QAT)** was never tested.

---

## Part 2: Extensive Literature Review — Missed Techniques & Ideas (2020–2026)

Previous project reviews ([weak-detail-literature-2026-11.md](weak-detail-literature-2026-11.md), [weak-detail-global-context-production-review-2026-11-16.md](weak-detail-global-context-production-review-2026-11-16.md)) covered NTIRE 2026 AWGN, AIM 2025 RAW, Structural Guidance JDD, NLFeMF, IDF, PixIE, DVANet, DehazeXL, UHD-Processor, JDD-LI, TLC, Noise2Self, and Conformal Risk Control.

Below are **eight major bodies of literature that the project has not yet tapped**, directly addressing fine-detail reconstruction and 102 MP runtime.

### 2.1 Escaping the MMSE Blur Trap Without Uncontrolled Hallucination

| Paper / Method | Venue | Core Idea | Direct Relevance to `demosaic` |
| --- | --- | --- | --- |
| **Blau & Michaeli**, *The Perception–Distortion Tradeoff* | CVPR 2018 | Proves mathematically that minimizing MSE/L1 alone forces $\hat{x} = \mathbb{E}[x \mid y]$, which is provably blurry whenever $p(x \mid y)$ has variance (phase/texture ambiguity). | Explains *why* 5× corpus scaling and ~100 MSE-gated tweaks cannot raise ISO 6400 weak-detail response past ~12–36%. |
| **Ohayon, Michaeli & Elad**, **PMRF** (*Posterior-Mean Rectified Flow*) | ICLR 2025 ([arXiv:2410.02418](https://arxiv.org/abs/2410.02418)) | Proves the optimal minimum-MSE photo-realistic estimator is obtained by first computing the **MMSE posterior mean** $\hat{x}_{\text{MMSE}}$, then applying an **optimal-transport Rectified Flow** from $\hat{x}_{\text{MMSE}}$ to the clean distribution $p(x)$. | **Perfect architectural fit:** Corpus 100k *already is* a near-optimal MMSE predictor! A small, fast, **measurement-conditioned 1–4 step Rectified Flow** starting from Corpus 100k's output (anchored by Bayer CFA consistency) can sharpen weak meshes, foliage, and fur with **minimum possible MSE penalty** and **zero sky hallucination**! |
| **Delbracio & Milanfar**, **InDI** (*Inversion by Direct Iteration*) & **Liu et al.**, **I2SB** (*Image-to-Image Schrödinger Bridge*) | TMLR 2023 / ICML 2023 | Directly bridge the degraded image distribution to clean images via straight/most-probable trajectories rather than starting from pure Gaussian noise. | Straight trajectories distill cleanly into **1–2 steps** (`OSEDiff`, NeurIPS 2024; `OFTSR` / `FlowSlider`, 2025–2026) and expose a **continuous fidelity-vs-detail slider** (`FlowSlider`, 2026; `IDaS-SR`, 2026) so users choose exact MMSE vs. crisp detail without retraining. |
| **Jiang et al.**, **Focal Frequency Loss (FFL)** | ICCV 2021 | Computes a dynamic frequency-domain weight matrix in 2D DFT space that up-weights "hard" spatial frequencies where the network's spectrum lags ground truth. | Directly attacks neural spectral bias against high-frequency fine wires, foliage, and brick mortar without GAN hallucination. |
| **Kingsbury / Selesnick / Wavelet-Loss Restorers**, **Dual-Tree Complex Wavelet Transform (DTCWT) Supervision** | IEEE SPM / TIP | Decomposes residuals into **6 oriented complex sub-bands** ($\pm 15^\circ, \pm 45^\circ, \pm 75^\circ$) across scales with approximate **shift-invariance** and explicit **phase/magnitude separation**. | Unlike isotropic 1-pixel `torch.diff` or shift-sensitive Haar DWT, a DTCWT magnitude+phase loss explicitly supervises **diagonal crossings** (like the GFX cab mesh!) and multi-scale micro-texture without aliasing or ringing. |

### 2.2 Modern Frequency-, Wavelet-, and CFA-Native Restoration Backbones

| Paper / Method | Venue | Core Idea | Direct Relevance to `demosaic` |
| --- | --- | --- | --- |
| **Liu, Yang & Chen**, **DFENet** (*Frequency Enhancement for Image Demosaicking*) + **LineSet37** | arXiv:2503.15800 (Mar 2025) | Divide-and-conquer dual-path demosaicing: a **spatial path** reconstructs missing detail while a **Fourier frequency-selection path** guided by the CFA spectrum explicitly suppresses aliasing/moiré and restores high-frequency line patterns. Introduces **LineSet37** for high-frequency line benchmarks. | Directly solves CFA aliasing/moiré and fine-line loss inside an end-to-end neural network — far more general than hand-crafted 2-sinusoid post-filters. **LineSet37** is also an immediately usable synthetic diagnostic benchmark. |
| **Liu et al.**, **SGNet** (*Self-Guidance Network for JDD*) | CVPR 2020 | Exploits the Bayer 2:1 green sampling advantage by reconstructing the green channel first (on the dense quincunx lattice) and using it as an explicit structural guidance map for red and blue reconstruction. | Fixes the current trunk's blind post-Malvar RGB symmetry; especially effective against false purple/green color fringing on fine fences and edges. |
| **Liu et al.**, **MWCNN** (*Multi-level Wavelet CNN*) & **Zou et al.**, **Wave-Mamba** (*Wavelet State Space Model for UHD*) | CVPRW 2018 / ACM MM 2024 ([arXiv:2405.00405](https://arxiv.org/abs/2405.00405)) | Replaces lossy strided convolutions with **invertible DWT/IWT** downsampling/upsampling so **zero high-frequency information is discarded** at encoder transitions; processes low-frequency structure with lightweight global SSM/attention blocks and high-frequency sub-bands with dedicated detail blocks. | Directly addresses both **fine detail retention** and **GB10 memory bandwidth** (lossless 2× spatial reduction at entry without blurring away wire phase). |
| **Chen et al.**, **NAFNet** (*Nonlinear Activation Free Network*) | ECCV 2022 | Replaces expensive `3×3` ResBlocks + ReLU with `SimpleGate` (channel-split multiply) + `Simplified Channel Attention` + depthwise convs: **~63G MACs** vs DRUNet's ~140G+ MACs at 256×256 while **beating DRUNet by +0.5 dB on SIDD**. | Strongest proven CNN drop-in replacement for DRUNet: dramatically lower FLOPs and better PSNR, trivial to export to TensorRT FP16/FP8. |
| **Zhang et al.**, **KBNet** (*Kernel Basis Network*) & **Cui et al.**, **ConvIR** | arXiv:2303.02881 / IEEE TPAMI 2024 | **KBNet** learns a compact basis of spatially-adaptive dynamic kernels fused per pixel (reaching **40.35 dB on SIDD** at ~57–104G MACs); **ConvIR** uses multi-shape large-kernel convolutions and frequency attention to match Transformers with pure hardware-friendly convolutions. | Spatially adaptive kernel bases let the network apply **oriented anisotropic filtering along a wire** and **isotropic smoothing on sky** natively, without hand-crafted gates. |
| **Guo et al.**, **MambaIRv2** (*Attentive State Space Restoration*) & **Li et al.**, **GRL** (*Anchored Stripe Self-Attention*) | CVPR 2025 / CVPR 2023 | **MambaIRv2** fixes causal Mamba scanning with non-causal attentive state spaces ($\mathcal{O}(N)$ complexity, global receptive field, surpasses HAT/SRFormer); **GRL** uses anchored stripe attention for explicit global/regional/local self-similarity. | Gives the trunk **true tile-wide / non-local self-similarity** (essential for integrating weak repeating textures like fences, masonry, and fabric across 100+ pixels) at linear cost rather than $\mathcal{O}(N^2)$. |
| **Kong et al.**, **FFTformer** & **Mao et al.**, **LoFormer** & **Zhou et al.**, **FPro** | CVPR 2023 / CVPR 2024 / ECCV 2024 | **FFTformer** computes frequency-domain self-attention via element-wise products; **LoFormer** runs local windowed frequency-channel self-attention; **FPro** dynamically modulates low- and high-frequency bands via learned frequency prompts. | Explicitly models **cross-frequency correlations** (e.g., fundamental + 2nd harmonic + junction difference band of a wire mesh) inside the learned network rather than via brittle hand-coded FFT peak pickers. |

### 2.3 Deep Unfolding / Physics-Consistent Iterative Restoration

| Paper / Method | Venue | Core Idea | Direct Relevance to `demosaic` |
| --- | --- | --- | --- |
| **Kokkinos & Lefkimmiatis**, *Iterative Joint Image Demosaicking and Denoising Using a Residual Denoising Network* | IEEE TIP 2019 | Unrolls a proximal gradient / majorization-minimization solver with explicit **Bayer CFA data-fidelity steps** alternating with a learned denoising prior. | Unlike `PretrainedRgbDemosaic` (which injects Bayer measurements only once at layer 0), **3–4 unrolled stages** with closed-form per-pixel Bayer proximal updates enforce physical consistency with every measured R/G/B site *after* deep denoising — eliminating flat-palette ADC color drift and preserving exact weak measured contrast! |
| **Zhang et al.**, **DPIR / ProxUnroll** & **Unfolded ADMM/HQS JDD** (2024–2026) | TPAMI 2021 / arXiv 2025–2026 | Unrolls $K$ HQS/ADMM steps where the data subproblem has an exact pixelwise closed-form update in Bayer space ($x_{k+1} = \frac{\mathbf{M}^\top y / \sigma^2 + \mu_k z_k}{\mathbf{M}^\top \mathbf{M} / \sigma^2 + \mu_k}$), paired with a lightweight shared or stage-specific neural proximal operator. | In GAT space, the data-fidelity update is **trivially closed-form and elementwise** (essentially zero compute!), works at **every noise level including ADC-only ($\sigma \to 0$, where it automatically becomes exact CFA projection!)**, and eliminates the need for bolted-on `--adc-detail` or coarse color repairs! |

### 2.4 Realistic CMOS Sensor Noise Modeling & Data Strategy

| Paper / Method | Venue | Core Idea | Direct Relevance to `demosaic` |
| --- | --- | --- | --- |
| **Wei et al.**, **ELD** (*Physics-Based Noise Formation Model for Extreme Low-Light Raw Denoising*) | CVPR 2020 / TPAMI 2021 | Models real CMOS noise as Poisson shot + **Tukey Lambda heavy-tailed read noise** + **Gaussian row-banding noise** + quantization. | Directly explains and fixes dark-shadow mottling and outlier hot/warm specks (like the persistent cyan speck in DSCF3842) that i.i.d. Poisson+Gaussian training never prepares the network for. |
| **Feng et al.**, **PMN / LRID** (*Learnability Enhancement for Low-Light Raw Denoising*) | TPAMI 2024 | Introduces **Dark Shading Correction (DSC)** and **Shot Noise Augmentation (SNA)** to bridge paired real dark frames and synthetic noise models. | Directly applicable to the project's personal GFX100S/GFX50R/Q2/a7R II training cameras: capturing 20–50 dark frames per camera (or calibrating per-camera Tukey-$\lambda$ + row noise) lets synthetic Commons data match real camera noise statistics far more tightly. |
| **Zhang et al.**, *Rethinking Noise Synthesis and Modeling in Raw Denoising* | CVPR / ICCV | Shows real sensor noise has subtle **spatial correlation** and per-channel variance differences; introduces pattern-aligned noise synthesis. | Explains why real-camera unseen-CFA and dark-field errors lag synthetic benchmarks even when nominal shot/read match. |
| **Liu et al.**, *Learning Raw Image Denoising with Bayer Pattern Unification and Bayer Preserving Augmentation* | CVPRW 2019 | **Bayer Pattern Unification** crops 0–1 pixels on top/left to map *any* Bayer pattern (`BGGR`, `GRBG`, `GBRG`) onto canonical **`RGGB`** before the network, then un-crops at output. | **Free quality & capacity boost!** Right now Corpus 100k wastes capacity learning all 4 Bayer phases (`PATTERNS` conditioning across 21 channels). Canonicalizing every input to `RGGB` via a 0/1-pixel crop gives **4× effective sample efficiency** for CFA-phase filters and eliminates phase-dependent biases (like the GBRG vs RGGB sickle discrepancy in [corpus100k-trt-dino.md](corpus100k-trt-dino.md#L125-L133))! |

### 2.5 Efficient UHD Restoration, Quantization & Hardware Optimization (GB10)

| Paper / Method | Venue | Core Idea | Direct Relevance to `demosaic` |
| --- | --- | --- | --- |
| **Wang et al.**, **UHDformer** (*Ultra-High-Definition Restoration Transformer*) | AAAI 2024 | Uses dual-space correlation matching to transfer high-resolution spatial features into a compact low-resolution processing space, cutting parameters by up to 97% while preserving fine UHD detail. | Shows how to process 102 MP images without either paying 64-ch full-res DRUNet costs or suffering `--fast-scene-detail`'s −3.50 dB naive binning loss. |
| **Fan & Zhang**, **JD3Net** (*Lightweight Packed-Bayer Isotropic JDD*) | WACVW 2026 | Operates directly on packed 4-channel Bayer grids (`H/2×W/2`) with lightweight blocks for real-time JDD. | Validates packed `H/2×W/2` (NOT `H/4×W/4` as in V72/V73!) as the natural native grid for fast Bayer JDD — when paired with GAT stabilization and teacher distillation. |
| **Ding et al.**, **RepVGG / Structural Re-parameterization for SR/Restoration** (*ECBSR*, ACM MM 2021; *RepConv* QAT, 2024–2025) | CVPR 2021 / 2024–2025 | Trains rich multi-branch conv+edge-filter blocks (Sobel, Laplacian, 1×1, 3×3) that algebraically **fold into a single 3×3 convolution at inference time** with zero extra latency. | Ideal for a fast distilled student: gives rich directional/edge inductive bias during training at **zero inference cost** and folds cleanly into TensorRT FP8/FP16. |
| **NVIDIA TensorRT ModelOpt (FP8 QAT)** & **CompSRT / 2DQuant** (2024–2026) | NVIDIA / CVPR / ECCV 2024–2025 | **FP8 (E4M3) Quantization-Aware Training** with explicit `Q/DQ` nodes (keeping stem, residual skips, and tail in FP16/FP32) + **Hadamard / distribution-aware quantization** tames restoration activation outliers that break PTQ. | Directly unlocks Blackwell `sm_121` **5th-gen FP8 Tensor Cores** AND **halves LPDDR5X activation traffic** (the #1 GB10 bottleneck!) without the 8.42 DN16 PTQ chroma regression. |
| **TensorRT Strongly-Typed Fused Graphs + CUDA Graph Capture** | NVIDIA TensorRT 11 Docs (2025–2026) | Fusing multi-stage subgraphs (e.g., DINO + FPN + trunk) into a single engine at `builder_optimization_level=4..5` and capturing the per-tile pipeline in a **CUDA Graph** eliminates host enqueue overhead and intermediate global-memory round-trips. | Directly cuts latency on the *existing* Corpus 100k model without changing a single weight. |

---

## Part 3: Concrete Ways to Improve Quality (Especially Fine Details)

Ranked by **expected fine-detail impact vs. engineering risk**, avoiding ideas already exhausted by the repo's 200+ experiments.

### Priority Q1: Canonical Bayer Unification (`RGGB` Normalization) + Tile-Invariant Physical Scaling
**Effort:** Low–Medium | **Expected Impact:** High (broad PSNR, dark-shadow detail, seam/tile-size invariance)

1. **Canonical `RGGB` Unification (Liu et al., CVPRW 2019):**
   - Any Bayer array (`BGGR`, `GRBG`, `GBRG`) becomes exact `RGGB` by shifting the origin by `(0/1, 0/1)` pixels (handled via 1-pixel phase-preserving border extension at frame edges).
   - Removes the need for the network to learn 4 separate CFA phase permutations across 12 one-hot mask channels, **quadrupling effective filter reuse** on fine Bayer structures and eliminating cross-phase asymmetry (such as the RGGB/GBRG gaps seen in [corpus100k-trt-dino.md](corpus100k-trt-dino.md)).
2. **Replace Per-Tile `amin`/`amax` Normalization with Tile-Invariant GAT Scaling:**
   - Replace `offset = rgb.amin()`, `span = amax - amin` in [pretrained_rgb.py](../src/demosaic/pretrained_rgb.py#L211-L260) with a smooth, strictly **per-pixel / global-anchored** monotonic compression in GAT space — e.g., $u = \operatorname{asinh}(z / s_0)$ (with fixed scale $s_0 \approx 16$ or $32$, or globally anchored to the sensor white point `GAT(1.0)`).
   - **Why this matters for fine details:** A bright streetlamp in one corner of a tile can no longer compress the faint dark cab mesh in the opposite corner by 10×. Furthermore, two overlapping tiles compute **identical inputs** in their overlap region, eliminating tile-size degradation (1152 vs 512) and seam errors.

### Priority Q2: Replace 2019 `DRUNet` with a CFA-Native, Dual-Domain, Unfolded Backbone
**Effort:** High (new training run) | **Expected Impact:** Very High (simultaneously improves both fine detail AND speed!)

Stop trying to patch a 2019 post-Malvar RGB ResNet with post-hoc heuristic heads. Build a modern V2 backbone incorporating four proven advances:

1. **Lossless Packed-Bayer (`H/2 × W/2`) + Haar/DWT Multi-Scale Stem:**
   - Operate directly on the **4 GAT-stabilized canonical `RGGB` channels** at `H/2 × W/2` (preserving 100% of raw sensor information with zero Malvar noise correlation!) concatenated with explicit noise-level & white-point maps (`asinh(GAT(1.0))`, `log(wb)`, camera matrix, and per-pixel saturation mask `raw >= 0.98`).
   - Add an auxiliary **green-channel self-guidance branch (SGNet-style)** that first estimates the dense quincunx green detail map before guiding R/B cross-color interpolation.
2. **Modern Mixing Blocks (NAFNet + KBNet/Dynamic-Kernel + Frequency/SSM Bottleneck):**
   - Replace dense `3×3 + ReLU + 3×3` ResBlocks with **NAFBlock** (for raw speed & efficiency) augmented at mid/high scales with **Kernel Basis / Spatially-Adaptive Directional Filtering (KBNet/ConvIR)** (so the network naturally learns oriented anisotropic smoothing along wires vs. isotropic smoothing on sky) and **Non-Causal Attentive SSM (`MambaIRv2`) or Local Frequency Attention (`LoFormer` / `FFTformer` / `DFENet`)** at `H/4` and `H/8` to aggregate coherent repeating structures across the entire tile!
3. **Lightweight Deep Unfolding (2–3 HQS/Proximal Data-Consistency Steps):**
   - Instead of a single open-loop pass, run $K = 2\text{ or }3$ lightweight stages (or a 2-stage coarse→fine cascade) separated by an **exact closed-form Bayer data-consistency update** in GAT space:
     $$\hat{x}_{\text{DC}} = \hat{x} + \lambda(\sigma_{\text{loc}}, m_{\text{clip}}) \cdot \mathbf{M}^\top \big(y_{\text{GAT}} - \mathbf{M} \hat{x}\big)$$
     where $\lambda \in [0, 1]$ is conditioned on local SNR and saturation mask (and automatically approaches $1$ when $\sigma \to 0$ on unsaturated sites).
   - **Payoff:** Mathematically prevents the network from hallucinating huge flat-color DC biases (eliminating the 765–34,629 DN16 ADC bias bugs!) and anchors weak measured high-frequency contrast directly to the raw photosites at every stage.

### Priority Q3: Fix DINOv3 Conditioning (Exposed Pre-Filtered Preview + FiLM/SFT + Multi-Scale Scene Context)
**Effort:** Medium | **Expected Impact:** Medium–High (shadows, highlights, sky-vs-texture separation)

1. **Give DINOv3 a Clean, Properly Exposed, Unclipped Preview:**
   - Before feeding DINOv3, compute a **fast 2×2-binned, auto-exposed, tone-mapped (Reinhard / log-compressed) preview** (using a quick local/global exposure estimate or the output of a fast Stage-1 denoiser in a 2-stage unfolded model!), instead of raw clipped noisy Malvar sRGB.
   - Now DINO actually *sees* dark underexposed fences (+4 EV) without drowning in chroma noise AND sees highlight structure (yellow dahlia petals, bright skies) without flat white clipping!
2. **Replace Additive Bias Fusion with FiLM / SFT Modulation:**
   - In [dino_pyramid.py](../src/demosaic/dino_pyramid.py), let the DINO pyramid predict per-scale **`(gamma, beta)` Spatial Feature Transform (SFT/FiLM)** parameters (`x * (1 + gamma) + beta`), allowing semantic context to **modulate local filtering strength and directional selectivity** rather than only adding an offset.
3. **Train Multi-Scale Whole-Scene Context Without the 40× Resolution Gap:**
   - For whole-image context, either (a) run DINO once on a **2048–3072 px** full-frame preview (still <30 ms on GB10!) + a **regional 2×-downsampled tile context** so the semantic receptive field spans 2048+ native pixels at matched training/test scale ratios, and (b) train with **progressive crop sizes (`256 → 384 → 512`)** and **matched scene-to-crop area ratios** (avoiding the 10% train vs 0.26% test mismatch).

### Priority Q4: Upgrade Losses for Fine Detail Without Hallucination — and Add an Opt-In PMRF Detail Stage
**Effort:** Low–Medium (loss upgrade) / Medium–High (PMRF stage) | **Expected Impact:** Very High (directly breaks the MMSE blur wall!)

#### Stage A — Better Deterministic Fidelity Losses (Drop-in for Next Full-Model Training)
Upgrade [losses.py](../src/demosaic/losses.py) while keeping exact fidelity guarantees:
1. **Enable Noise-Normalized & Stop-Domain (Log-Luminance) Supervision:**
   - Turn on `noise_normalized_sensor_loss` and add a **multi-scale log-luminance (stop-domain) Charbonnier loss** ($\log_2(\max(Y, 2^{-12}))$) at pixel and 16×16 block scales. This directly equalizes gradient signal between −4 EV dark fences/walls and bright highlights, addressing both dark-field mottling and shadow detail loss.
2. **Replace 1-Pixel `torch.diff` with Oriented DTCWT + Focal Frequency Loss (FFL):**
   - **DTCWT sub-band loss** ($\pm 15^\circ, \pm 45^\circ, \pm 75^\circ$ across 2–3 scales) explicitly penalizes attenuated diagonal crossings and wrong-phase edges without shift-sensitivity.
   - **Focal Frequency Loss (Jiang et al., ICCV 2021)** dynamically up-weights under-recovered high-frequency bins on every batch, fighting CNN spectral bias while remaining strictly ground-truth anchored (zero hallucination incentive).
3. **Unclipped-Channel-Guided Highlight Supervision:**
   - Retain `sensor_target` above `1.0` (already supported via `retain_sensor_target=True`) and supervise **color-ratio consistency** (`R/G`, `B/G` in linear camera space) in partially clipped highlights using the unclipped channels, eliminating the need for brittle post-hoc `--neutral-highlights` / `--partial-clipping` heuristics that desaturate blue skies or turn white backdrops pink.

#### Stage B — Breaking the MMSE Blur Barrier via **PMRF (Posterior-Mean Rectified Flow)**
Even with the best deterministic backbone and losses, **no point estimator can beat the MMSE theorem on extreme ISO 6400–12800 faint structures**. Rather than writing 100 more hand-crafted 2-sinusoid FFT post-filters (`--scene-detail`), adopt **Posterior-Mean Rectified Flow (Ohayon, Michaeli & Elad, ICLR 2025)** as a **clean, opt-in detail-recovery stage** (`--detail-flow` or replacing `--scene-detail`):

- **How it works:**
  1. Run the fast MMSE base model (Corpus 100k or V2 backbone) to obtain $\hat{x}_{\text{MMSE}}$ (already flat-safe on skies and accurate in color!).
  2. Train a compact, **Bayer-measurement-conditioned Rectified Flow** velocity network $v_\theta(x_t, t, y_{\text{RAW}}, \sigma, \hat{x}_{\text{MMSE}})$ that transports $x_0 = \hat{x}_{\text{MMSE}}$ (optionally plus calibrated tiny posterior-variance noise only where local Bayer innovation exceeds the noise floor!) to the clean distribution $x_1 = x_{\text{clean}}$ along straight ODE paths $x_t = (1-t)\hat{x}_{\text{MMSE}} + t x_1$.
  3. At inference, integrate **1 to 4 Euler/Heun steps** — with **CFA measurement consistency** projecting each step onto the noisy Bayer likelihood ball ($\|\mathbf{M} x - y\| / \sigma \le \tau$), AND a **user-controllable slider $\alpha \in [0, 1]$** (`FlowSlider`-style) interpolating smoothly from pure MMSE ($\alpha = 0$) to full crisp detail ($\alpha = 1$).
- **Why this beats both pure GANs/diffusion AND hand-crafted carrier post-filters:**
  - Unlike generic diffusion, starting from $\hat{x}_{\text{MMSE}}$ is **theoretically proven to achieve the minimum possible MSE for a given level of perceptual sharpness** (Ohayon et al., ICLR 2025).
  - Unlike `--scene-detail`'s 2-sinusoid FFT fits, a learned flow refiner naturally handles **non-periodic foliage, fur, curved/perspective fences, occluding rails, brick mortar, and clipped flower veins** — and runs in **<1–2 s on GB10 GPU** instead of 25.7 s on CPU!
  - Conditioning on the local **Bayesian/chi-square innovation residual** $(y - \mathbf{M}\hat{x}_{\text{MMSE}})/\sigma$ keeps smooth skies **strictly untouched** while activating detail recovery only where raw photosites carry unexplained energy.

### Priority Q5: Close the Sim-to-Real Gap in Training Data & Noise Physics
**Effort:** Low–Medium | **Expected Impact:** High on real cameras (GFX100S, GFX50R, Q2, a7R II)

1. **Upgrade [noise.py](../src/demosaic/noise.py) to an ELD/PMN Physics Model:**
   - Add **Tukey Lambda heavy-tailed read noise** ($\lambda \in [-0.15, 0.25]$), **row/column correlated banding noise** (small random per-row offsets), **sparse hot/warm pixel impulses** (0.01%–0.1% of sites, eliminating single-pixel cyan/blue specks like in DSCF3842 without needing a separate `--hot-pixels` pass), and **mild PRNU / spatial cross-talk**.
   - Measure dark frames from your own GFX100S / GFX50R / Q2 / a7R II (taking 20 lens-cap dark frames per ISO takes 2 minutes!) to bound the realistic parameter ranges without overfitting to any single camera.
2. **Re-enable Realistic Optical PSF + Chromatic Aberration Augmentation:**
   - Re-enable `optical_blur_probability ~ 0.35–0.50` in [data.py](../src/demosaic/data.py) with realistic **lens MTF / Airy / mild Gaussian ($\sigma \in [0.25, 0.90]$ px)** AND **per-channel lateral CA shifts** (0.1–0.6 px R/B offset), applying the PSF to *both* noisy input and clean target (so the model learns to preserve optically softened weak contrast rather than sharpening out-of-focus bokeh or discarding blurred wires, matching [sensor-optical-transfer.md](sensor-optical-transfer.md)).
3. **Wide-Gamut Color & High-Frequency Synthetic Augmentation:**
   - Expand training color gamut beyond the sRGB triangle by applying **random saturation/chroma-push transforms in linear/camera space** (and sampling wide-gamut flat/gradient/texture patches) to permanently eliminate the raw ADC orange/magenta flat-palette bias.
   - Add **LineSet37-style multi-angle/curved/perspective/occluded thin-line & foliage-vein synthetic data** alongside progressive **256 → 384 → 512** training crops so the network actually trains at the context scale needed to integrate weak periodic textures.
4. **Leverage Free Open-License 16-bit RAW Corpora:**
   - Alongside Wikimedia Commons JPEGs and your personal RAWs, consider incorporating openly licensed multi-camera 16-bit linear RAW datasets (e.g., **MIT-Adobe FiveK** DNGs where license permits, **Raise-RAW**, **SID / ELD / LRID** paired low-light RAWs, **OpenImages/CC0 high-res photography**, or binned high-res personal ISO 100 RAWs from your GFX100S — remember a single 102 MP ISO 100 GFX100S RAW binned 4×4 yields an ultra-clean, **true wide-gamut 16-bit linear 6.4 MP ground-truth frame** with zero JPEG compression or sRGB gamut clipping!).

---

## Part 4: Concrete Ways to Improve Running Time (Target: <5 s for 102 MP at Full Quality on GB10)

Rather than trading away 3.50 dB with coarse spatial binning (`--fast-scene-detail`), we can break the 10-second barrier — and realistically target **3–6 seconds end-to-end for 102 MP at equal or better quality** — through a two-tier engineering plan tailored specifically to GB10's **273 GB/s LPDDR5X + Blackwell Tensor Core** roofline.

### Tier 1: Immediate Zero-Retrain Speedups on Existing Corpus 100k (Expected: 10.06 s → ~7.0–8.0 s warm; `--scene-detail` 43.9 s → ~10–12 s)

| # | Optimization | Where in Code | Expected Gain | Quality Impact |
| --- | --- | --- | --- | --- |
| **S1** | **GPU-Port `--scene-detail` (`refine_smooth_region`, `_periodic_query`, carrier FFTs)** | [scene_plane.py](../src/demosaic/scene_plane.py), [mesh_carrier_fit.py](../src/demosaic/mesh_carrier_fit.py) | **−25.0 s** (25.72 s CPU → **<0.5 s** batched GPU PyTorch/Triton!) | **0.00 dB** (bit-exact / FP32 equivalent) |
| **S2** | **Fuse `DinoPyramidContext` FPN into the DINO TensorRT Engine + Try Single Combined Engine** | [dino_pyramid.py](../src/demosaic/dino_pyramid.py#L133-L152), [trt_graph.py](../src/demosaic/trt_graph.py#L104-L125) | **−0.5 to −1.2 s** (eliminates writing/reading 4 full-res FP32 ConvNeXt stage tensors to LPDDR5X + 10 eager PyTorch FPN ops per batch) | **0.00 dB** (identical math) |
| **S3** | **Enable TensorRT `builder_optimization_level = 4..5` + Multi-Aux-Streams + FP16 DINO Residuals** | [trt_inference.py](../src/demosaic/trt_inference.py#L207), [trt_graph.py](../src/demosaic/trt_graph.py#L104-L131) | **−0.8 to −1.5 s** (unlocks Myelin vertical fusion on Blackwell `sm_121`, cutting LPDDR5X round-trips between consecutive 3×3 convs) | Negligible (<0.001 dB; verify on 427-photo panel) |
| **S4** | **Capture Per-Batch Pipeline in a CUDA Graph (with Static Buffers)** | [trt_inference.py](../src/demosaic/trt_inference.py#L64-L104), [inference.py](../src/demosaic/inference.py#L502-L556) | **−0.4 to −0.8 s** (eliminates per-batch `torch.empty_strided`, `set_input_shape`, and dozens of Python→CUDA kernel launches across 88–520 tiles) | **0.00 dB** (bit-exact) |
| **S5** | **GPU Strip Accumulation + Direct GPU RGB16 Quantization (Exploiting GB10 128 GB UMA)** | [inference.py](../src/demosaic/inference.py#L464-L576), [io.py](../src/demosaic/io.py) | **−0.8 to −1.5 s** on RAW→TIFF export (blend overlapping tile rows directly into a rolling GPU strip, run headroom/sRGB/uint16 quantization in one fused Triton kernel, write contiguous uint16 rows directly to disk — eliminating 1.22 GB CPU FP32 accumulation + 0.57–1.46 s CPU quantization) | **0.00 dB** (bit-exact uint16) |
| **S6** | **Avoid Cold Triton Cache-Key & Startup Overhead** | [gb10-tile-readback.md](gb10-tile-readback.md#L28), [inference.py](../src/demosaic/inference.py#L675-L716) | **−0.5 to −0.9 s** on fresh CLI runs (pre-compiled AOT CUDA/PTX kernels for `malvar_cuda`, `drunet_cuda`, `projection_cuda`, `vst_cuda` instead of Triton JIT cache hashing; memory-mapped `safetensors` checkpoint instead of `torch.load` + SHA256 re-read) | **0.00 dB** |

### Tier 2: Structural & Precision Speedups (Expected: **2.5–4.5 s** for 102 MP at **≥ Corpus 100k Quality**!)

To break past GB10's LPDDR5X bandwidth ceiling cleanly — with **zero quality drop** — four structural levers compound multiplicatively:

1. **Lossless Packed-Bayer (`H/2 × W/2`) Modern Student Backbone (3×–4× Speedup):**
   - Moving the restoration trunk from full-res RGB (`H×W`, 64 ch) to **lossless 4-channel canonical-RGGB packed resolution (`H/2 × W/2`, 48–64 ch)** using **NAFNet / RepConv / KBNet + Haar DWT** blocks reduces spatial pixel count by **4×**, cuts MACs from **~241 TMAC → ~55–75 TMAC**, and cuts level-1 activation size from **162 MB → ~30–40 MB** (dramatically improving GB10 L2 cache residency!).
   - **Critical lesson from V72/V73:** Keep GAT stabilization, keep physical anchors (or tile-invariant scaling), operate at **`H/2 × W/2`** (never `H/4 × W/4` at the stem!), and train via **online knowledge distillation from Corpus 100k EMA + clean ground truth** (0.5 teacher + 0.5 clean GT + DTCWT/FFL losses) so the student converges rapidly and surpasses DRUNet rather than learning from scratch.
2. **Blackwell FP8 Quantization-Aware Training (`ModelOpt` E4M3) (1.6×–1.9× Additional Speedup):**
   - Unlike the failed FP8 PTQ test, train/fine-tune the hidden conv blocks with **NVIDIA ModelOpt FP8-QAT (`E4M3`)** while keeping the Bayer input stem, residual skip additions, data-consistency updates, and RGB output head in **FP16/FP32**.
   - On GB10 (`sm_121`), FP8 **doubles Tensor Core throughput AND halves activation memory bandwidth** — directly attacking the 273 GB/s LPDDR5X wall!
   - Combined with **structural re-parameterization (RepConv / ECBSR)**, multi-branch training blocks fold into single FP8 `3×3` convs in TensorRT.
3. **Eliminate Per-Tile DINO via Single-Pass Whole-Image Context + Lightweight Distilled Local Stem (1.25×–1.4× Additional Speedup):**
   - Running DINOv3 ConvNeXt-Small 88–520 times per 102 MP image is inherently redundant.
   - Instead, run **DINOv3 ONCE per frame** on a single 1536–2048 px exposure-normalized preview (**~25–40 ms total for the entire 102 MP photo!**) to supply whole-scene FiLM/SFT context to every tile, while distilling the local high-frequency multi-scale semantics into the packed-Bayer encoder itself. That removes **~2.0–2.5 seconds** of per-tile DINO work completely — with zero brittle clipping thresholds!
4. **Shrink Tile Overlap from 64 px → 16–24 px (1.10×–1.22× Additional Speedup):**
   - Once per-tile min/max normalization is replaced by tile-invariant global GAT scaling (Priority Q1), adjacent tiles agree seamlessly up to the network's boundary receptive field. Dropping overlap from 64→24 px cuts processed pixels from **136.3 MP → 111.7 MP** at 512 px (−18%) and **116.8 MP → 106.5 MP** at 1152 px (−9%) with negligible seam error.

#### Combined 102 MP Runtime Projection on NVIDIA GB10

| Pipeline Configuration | Warm Restore (102 MP) | Fresh RAW → Linear TIFF | Quality vs. Corpus 100k (427-photo / Fine Detail) |
| --- | ---: | ---: | --- |
| Current Corpus 100k (512/64, native DINO) | 14.45 s | 17.88 s | Baseline (37.25 dB) |
| Current Corpus 100k (1152/64, adaptive DINO) | 10.06 s | 13.46 s | −0.011 dB (slight fine-detail loss) |
| Current `--scene-detail` (512/64 + CPU Bayer) | ~40.5 s | 43.87 s | Better walls & periodic cab mesh; gap leakage |
| Current `--fast-scene-detail` (multi-scale bin) | ~6.5 s | 9.55 s | **−3.50 dB** on exact-target photos |
| **Phase 1: Corpus 100k + S1–S6 (zero retrain)** | **~7.5–8.5 s** | **~9.5–10.5 s** | **Identical to Corpus 100k** (`--scene-detail` adds <0.5 s!) |
| **Phase 2: Packed-Bayer NAF/KBNet + Single-Pass DINO + FP8-QAT** | **~2.5–4.0 s** | **~4.0–5.5 s** | **Equal or better (+0.2–0.5 dB expected)** |
| **Phase 2 + Opt-in 2-Step PMRF Detail Flow** | **~4.5–6.5 s** | **~6.0–8.0 s** | **Breaks MMSE blur barrier on mesh, foliage, fur** |

*(Projections are roofline-grounded engineering estimates, not measured benchmarks; each phase should be validated with matched paired timing and the fixed 427-photo + known/unseen camera + GFX qualitative panels.)*

### Bonus: Training Throughput Improvements
Inspecting [training-scale-pipeline-review-2026-11-17.md](training-scale-pipeline-review-2026-11-17.md) and [data.py](../src/demosaic/data.py) also highlights easy training speedups for the next-generation model runs:
- **Move augmentation, homography, optical PSF, Bayer mosaicking, and Poisson/ELD noise to GPU** (via batched PyTorch/Kornia/Triton ops) — remember CPU simulation + Bayer packing consumed **62% of reader time**!
- **Pre-shard / WebDataset / memory-mapped contiguous chunks** for the 90,778 cached images instead of opening individual `.npy` files per draw, and replace every-step GPU→CPU `batch_fingerprint` copies with periodic/async witnesses on production scaling runs.
- **Train with `torch.compile(mode="max-autotune-no-cudagraphs")`** on the pure-tensor restoration trunk blocks (currently `compile_restoration_blocks` only supports `packed-isotropic`).

---

## Part 5: Recommended Execution Roadmap

A disciplined three-phase sequence maximizes information gain per GPU-hour while preserving the repository's strong evaluation hygiene:

### Phase 1 — Immediate Zero-Retrain Wins (1–2 Weeks, Zero Training Compute)
1. **GPU-port `--scene-detail`** ([scene_plane.py](../src/demosaic/scene_plane.py)) into batched PyTorch/Triton kernels to collapse its 25.7 s CPU overhead to <0.5 s.
2. **Fuse `DinoPyramidContext` FPN into TensorRT + test `builder_optimization_level=4..5` + CUDA Graph capture** ([trt_graph.py](../src/demosaic/trt_graph.py), [trt_inference.py](../src/demosaic/trt_inference.py)) — target **<8.5 s warm / <10.0 s fresh CLI** on 102 MP with **exact Corpus 100k quality** (no −3.50 dB multi-scale binning).
3. **Add `LineSet37` (DFENet, 2025) + dark-frame sensor calibration** (20 dark frames from GFX100S/GFX50R/Q2/a7R II) to quantify heavy-tailed read noise, row noise, and high-frequency aliasing errors.

### Phase 2 — Next-Generation Architecture, Physics & Training (3–5 Weeks)
1. **Canonical `RGGB` Unification + Tile-Invariant Global GAT Scaling** (eliminates bright-light contrast crushing, tile-size sensitivity, and 4-phase redundancy).
2. **Modern Packed-Bayer (`H/2 × W/2`) Unfolded Backbone:**
   - 2–3 unfolded HQS/PGD stages with exact closed-form Bayer data consistency in GAT space.
   - NAFNet + Kernel-Basis (`KBNet`) / Dual-Domain Frequency (`DFENet`/`LoFormer`) / `MambaIRv2` blocks operating at `H/2`–`H/16` via invertible Haar DWT.
   - Single-pass **exposure-normalized, tone-mapped DINOv3** fused via **FiLM/SFT modulation** (plus lightweight distilled local encoder).
3. **Upgraded Loss & Realistic Data:**
   - Charbonnier + **stop-domain log-luminance** + **noise-normalized sensor** + **oriented DTCWT** + **Focal Frequency Loss** + unclipped-channel highlight color-ratio loss.
   - **ELD/PMN noise model** (Tukey Lambda + row noise + hot pixels) + **optical PSF & lateral CA** + **wide-gamut augmentation** + **progressive crops (256 → 384 → 512)**.
   - Distill initially from Corpus 100k EMA + clean GT, then continue on clean GT + paired real RAWs.
4. **Blackwell FP8-QAT (`ModelOpt`)** fine-tuning on hidden layers → single fused TensorRT engine targeting **2.5–4.0 s warm / 4.0–5.5 s end-to-end on 102 MP**.

### Phase 3 — Breaking the MMSE Fine-Detail Wall (2–4 Weeks)
1. **Measurement-Conditioned Posterior-Mean Rectified Flow (`PMRF`) Refiner:**
   - Build a compact 1–4 step Rectified Flow starting directly from Phase 2's MMSE output $\hat{x}_{\text{MMSE}}$, conditioned on raw Bayer innovation $(y - \mathbf{M}\hat{x}_{\text{MMSE}})/\sigma$ and DINO semantic features, with hard Bayer likelihood-ball consistency and a continuous **fidelity-vs-detail slider** ($\alpha \in [0, 1]$).
   - Evaluate strictly on the standing GFX100S platform & fine green cab mesh, Q2/Sony/GFX50R crops, exact-gap wire fixtures, foliage/fur/brickwork triplets, and flat-sky null controls (measuring both weak-detail recovery AND false-gap/flat-sky safety).

---

## References

- **Blau & Michaeli (CVPR 2018):** *The Perception–Distortion Tradeoff.*
- **Chen et al. (ECCV 2022):** *Simple Baselines for Image Restoration (NAFNet).*
- **Chu et al. (ECCV 2022):** *Improving Image Restoration by Revisiting Global Information Aggregation (TLC).*
- **Cui et al. (IEEE TPAMI 2024):** *Revitalizing Convolutional Network for Image Restoration (ConvIR).*
- **Delbracio & Milanfar (TMLR 2023):** *Inversion by Direct Iteration: An Alternative to Denoising Diffusion for Image Restoration (InDI).*
- **Ding et al. (CVPR 2021):** *RepVGG: Making VGG-style ConvNets Great Again* (and ECBSR, ACM MM 2021).
- **Fan & Zhang (WACVW 2026):** *JD3Net: Lightweight Joint Demosaicing and Denoising.*
- **Feng et al. (IEEE TPAMI 2024):** *Learnability Enhancement for Low-Light Raw Image Denoising: A Data Perspective (PMN/LRID).*
- **Guo et al. (CVPR 2025):** *MambaIRv2: Attentive State Space Restoration.*
- **Jiang et al. (ICCV 2021):** *Focal Frequency Loss for Image Reconstruction and Synthesis (FFL).*
- **Kokkinos & Lefkimmiatis (IEEE TIP 2019):** *Iterative Joint Image Demosaicking and Denoising Using a Residual Denoising Network.*
- **Kong et al. (CVPR 2023):** *Efficient Frequency Domain-based Transformers for High-Quality Image Deblurring (FFTformer).*
- **Li et al. (CVPR 2023):** *Efficient and Explicit Modelling of Image Hierarchies for Image Restoration (GRL).*
- **Liu et al. (CVPRW 2018):** *Multi-level Wavelet-CNN for Image Restoration (MWCNN).*
- **Liu et al. (CVPRW 2019):** *Learning Raw Image Denoising with Bayer Pattern Unification and Bayer Preserving Augmentation.*
- **Liu et al. (CVPR 2020):** *Joint Demosaicing and Denoising with Self Guidance (SGNet).*
- **Liu et al. (ICML 2023):** *I²SB: Image-to-Image Schrödinger Bridge.*
- **Liu, Yang & Chen (arXiv:2503.15800, 2025):** *Frequency Enhancement for Image Demosaicking (DFENet & LineSet37).*
- **Mao et al. (CVPR 2024):** *LoFormer: Local Frequency Transformer for Image Deblurring.*
- **NVIDIA (2025–2026):** *DGX Spark / GB10 Porting & Optimization Guide*; *TensorRT 11 Strongly-Typed Graphs, CUDA Graphs & ModelOpt FP8 QAT.*
- **Ohayon, Michaeli & Elad (ICML 2024):** *The Perception–Robustness Tradeoff in Deterministic Image Restoration.*
- **Ohayon, Michaeli & Elad (ICLR 2025, arXiv:2410.02418):** *Posterior-Mean Rectified Flow: Towards Minimum MSE Photo-Realistic Image Restoration (PMRF).*
- **Wang et al. (AAAI 2024):** *Ultra-High-Definition Low-Light Image Enhancement: A Benchmark and Transformer-Based Method (UHDformer).*
- **Wei et al. (CVPR 2020 / IEEE TPAMI 2021):** *A Physics-Based Noise Formation Model for Extreme Low-Light Raw Denoising (ELD).*
- **Wu et al. (NeurIPS 2024):** *One-Step Effective Diffusion Network for Real-World Image Super-Resolution (OSEDiff).*
- **Zhang et al. (arXiv:2303.02881, 2023):** *KBNet: Kernel Basis Network for Image Restoration.*
- **Zhou et al. (ECCV 2024):** *Seeing the Unseen: A Frequency Prompt Guided Transformer for Image Restoration (FPro).*
- **Zou et al. (ACM MM 2024, arXiv:2405.00405):** *Wave-Mamba: Wavelet State Space Model for Ultra-High-Definition Low-Light Image Enhancement.*
