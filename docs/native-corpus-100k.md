# Native Corpus retraining for 102 MP exports

The fast Corpus preset scored 28.411 dB on 32 photographic windows in a 102 MP frame. Full Corpus with scene detail scored 31.914 dB on the same pixels. Fine rails can disappear and brickwork loses texture when most of the frame goes through 2× or 4× sensor binning. The packed multiscale student retained every Bayer sample, but its 12,000-update continuation used 48,000 target slots and scored 26.955 dB. The original Corpus run used 1.6 million. [Full-frame comparison](fast-scene-102.md) · [Packed student training and native boards](packed-unfolded-review.md)

The full nine-block retrain finished in 13 h 8 min. It gained 2.612 dB over binned fast Corpus on the 102 MP sheet. The fixed 427-photo score rose to 36.633 dB. [Deployed 100–102 MP profile and native examples](native-corpus-budget.md) · [Final checkpoint, exact photo comparisons and real-camera review](#completed-100000-update-retrain)

## Training

`native-corpus-100k-v1` starts from Corpus 100k EMA, SHA256 `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The native trunk retains nine residual blocks. Every resampling convolution, native skip, camera adapter and DINO pyramid projection inherits its parent weights. All 9,606,656 restoration parameters learn. The DINOv3 ConvNeXt-Small backbone stays frozen. Block selection used the published development-photo measurements of sensitivity to removing individual blocks. Their effects in combination require retraining and direct evaluation. [Block selection evidence](results/v120-block-depth-v1/summary.json) · [Full recipe](../configs/native-corpus-100k.yaml)

The budget is 100,000 updates × 16 native 256×256 target crops. The source order matches the Corpus 100k run. It covers 90,778 Commons photos in shuffled epochs, with 106 public native training fields and 32 paired training scenes supplying the RAW domains. The peak learning rate is 0.0001, with 100 warmup updates and cosine decay. Training uses BF16 convolution and FP32 physical camera operations. The deployment profile uses FP16 TensorRT convolution, native 1152-pixel sensor tiles, overlap 64, batch one and adaptive DINO preview. The earlier local and spatial full-epoch continuations each finished 50,000 updates using the larger trunk. [Parent coverage](full-corpus-long100k.md) · [Completed whole-scene endpoints](scene-50000-cameras.md)

The native run started November 29 and completed all 100,000 updates on November 30. Training resumed from durable checkpoints at 7,000 and 13,000 after the workers exited at logged updates 7,400 and 13,250. The second worker received SIGTERM while paused for benchmarking. Both resumptions restored the optimizer and EMA with identical frozen training source. The 64 audited replayed targets matched their source, noise and camera conditioning, and all 26 logged learning rates matched. BF16 losses differed by up to 0.000877. The duration counts the replayed work in each worker. The 13k resume runs independently of benchmark pauses. Intermediate reviews cover 1k, 5k, 18k and 50k below. The 100k EMA is bound below. Its release review compares the actual trained weights and fresh-process exports. [First resume](results/native-corpus-100k/resume-007000.json) · [Second resume](results/native-corpus-100k/resume-013000.json)

```bash
source scripts/env.sh
.venv/bin/demosaic train configs/native-corpus-100k.yaml \
  --initialize /mnt/external/demosaic/models/corpus-100k.pt
```

To continue the same optimizer, EMA, data order and learning-rate schedule after an interruption, use `--resume /mnt/external/demosaic/runs/native-corpus-100k-v1/last.pt` with the same config.

## First 1,000 updates

The intermediate EMA scored **29.874 dB** on the 102 MP sheet, compared with **28.411** for fast Corpus and **31.913** for full Corpus with scene detail. It improved 24 of the 32 windows against fast Corpus. The largest loss was 2.86 dB and the largest gain 4.65 dB. Full Corpus led on every window. The 32-photo training monitor scored 34.637 dB, compared with the parent's 37.212 on that monitor. [Per-photo full-frame scores](results/native-corpus-100k/step001000/sheet.json)

The fixed 427-photo panel gives **34.695 dB**, compared with 30.704 for the packed multiscale student and 37.247 for the full parent. Known/unseen measured-CFA scores are **53.829/53.296 dB** against the parent’s 54.337/53.978 dB. LineSet37 gives 22.562 dB against the parent's 27.653. Canonical scores use CUDA IEEE FP32 EMA. The sheet and standing images use the deployment TensorRT profile. The first 1,000 optimizer steps took 434.72 s through the last training sample, before its validation. [Training and weight identity](results/native-corpus-100k/step001000/training.json) · [Fixed observations](results/native-corpus-100k/step001000/primary.json) · [LineSet37](results/native-corpus-100k/step001000/lineset.json) · [PSNR history](performance-history.md)

Six fresh exports took 10.16 and 8.82 s on the ISO6400 platform, 8.78 and 8.71 s on the ISO6400 cab and 8.85 and 8.81 s on the ISO100 platform. Each decoded the cached RAF and closed an 11,662 × 8,746 linear RGB16 TIFF. The isolated GB10 had cached TensorRT engines. Building and priming the engines on a small platform ROI took 136.77 s separately. These first measurements used the shared checkout's in-progress Triton launch settings. [Commands, plans, input hashes and timings](results/native-corpus-100k/step001000/timing.json)

A second six-launch run with the repository’s tracked CUDA kernels took **8.83–9.13 s**. All six TIFFs matched the corresponding shared-checkout exports byte for byte. This repeat used cached plans and local RAWs. The two rounds also occurred at different times on the shared GB10. [Tracked-source timings](results/native-corpus-100k/step001000/clean-timing.json) · [Paired TIFF hashes](results/native-corpus-100k/step001000/output-check.json)

To reproduce the progress checkpoint on a GB10 with the project's TensorRT runtime installed, use the cached platform RAW and its recorded ISO6400 noise prior. The output is linear RGB16.

```bash
source .cache/v120-trt-v1/env.sh
ck=/mnt/external/demosaic/runs/native-corpus-100k-v1/step001000.safetensors
raw=$(jq -r .noisy configs/gfx-qualitative-20231231.json)
.venv/bin/demosaic infer "$ck" "$raw" /mnt/external/demosaic/output/native-1k.tif \
  --shot 0.00128 --read 0.0000065536 --native-speed \
  --tensorrt-cache .cache/native-corpus-100k/plans
```

The native triplets use deployment EMA `4c1e2e7adcd9c24e7ee817634e01becc4072e5fe5a56d702bb3bf9b96acf544b`, GRBG, shot/read 0.00128/6.5536e−6, capture exposure ×0.125 and display ×8. Each panel shows the original 160×160 pixels. The comparisons include the binned fast preset and full scene-detail control.

In the Almaty park, the small circular structures are easier to distinguish. The fine roof pattern and surrounding vegetation still look painted over. Source canvas [246, 88, 768, 768], ROI [286, 295, 160, 160]. Nikolai Bulykin, CC BY-SA 4.0. [Original photograph](https://commons.wikimedia.org/wiki/File:%D0%90%D0%BB%D0%BC%D0%B0%D1%82%D1%8B,_%D0%BF%D0%B0%D1%80%D0%BA_28_%D0%BF%D0%B0%D0%BD%D1%84%D0%B8%D0%BB%D0%BE%D0%B2%D1%86%D0%B5%D0%B2_%D1%81%D0%B2%D0%B5%D1%80%D1%85%D1%83_%282%29.jpg) · [Matched five-panel comparison](results/native-corpus-100k/step001000/images/sheet-0-comparison.png)

![Noisy Bayer rendering, native 1k EMA and exact target](results/native-corpus-100k/step001000/images/sheet-0.png)

At the Handorf façade, the beams, spokes and brick courses are clearer. Dark patches and broken mortar lines remain visible. Source canvas [250, 78, 768, 768], ROI [299, 314, 160, 160]. Friedrich Haag, CC BY-SA 4.0. [Original photograph](https://commons.wikimedia.org/wiki/File:Handorf_B%C3%A4ckerstra%C3%9Fe_10_003_2021_06_20.jpg) · [Matched five-panel comparison](results/native-corpus-100k/step001000/images/sheet-1-comparison.png)

![Noisy Bayer rendering, native 1k EMA and exact target](results/native-corpus-100k/step001000/images/sheet-1.png)

### Real captures at update 1,000

On the GFX100S platform, both coarse fence directions are visible, but the mesh background is mottled. Leaf edges are less blurred than in fast Corpus, with more color speckle. The thin cables and building bracket are weaker than in full Corpus. Faint patches remain in the sky. On the cab, both noise profiles give broad color blotches and few fine crossings. Fast Corpus shows a conspicuous periodic pattern even across the rail. The independent ISO100 exposures and the cab JPEGs are qualitative references. [Four platform regions, four cab/profile regions and six Q2/Sony/GFX50R windows](results/native-corpus-100k/step001000/native.json) · [Platform foliage](results/native-corpus-100k/step001000/images/main-foliage.png) · [Cab, nominal right](results/native-corpus-100k/step001000/images/mesh-nominal-fine-green-mesh-right.png)

The two Q2 windows remain soft. The Sony airplane windows retain their edges and the bright wall is smooth. The GFX50R building seam remains visible, with less separation of small grains on the darker concrete than in full Corpus. These are six qualitative windows under their recorded camera profiles.

### Correcting flat shading within the export budget

Add `--flat-shading` to the native-speed command for broad blotches in smooth areas. It fits affine planes separately to the RAW Bayer phases over windows of 256, 512 and 1024 sensor pixels. The shot and read variances determine which windows support a plane. Only a smoothly interpolated adjustment to 8×8 block means transfers to the denoised RGB. The network supplies the native pixel detail.

| Exact target, 32 cases each | Native 1k EMA | With flat shading |
| --- | ---: | ---: |
| Underexposed photograph | 29.207 dB | 29.207 dB |
| Smooth wall | 46.893 dB | 55.167 dB |
| Soft cloud | 46.945 dB | 51.515 dB |
| Mesh with planted gaps | 42.534 dB | 43.829 dB |

The separate 102 MP photography sheet also stayed at 29.874 dB. Signed weak wire response stayed near zero. The overcast platform sky became smoother, with detrended green RMS falling from 19.29 to 3.85 linear 16-bit codes. The other three platform panels, all four cab panels and all six Q2/Sony/GFX50R panels retained the same displayed RGB values. The cab still lacks true crossings. [Material means and displayed-pixel checks](results/native-corpus-100k/step001000-flat/comparison.json) · [Per-case results, sources, native boards and exact targets](results/native-corpus-100k/step001000-flat/native.json) · [102 MP sheet](results/native-corpus-100k/step001000-flat/sheet.json)

Each triplet below shows noisy, corrected and exact pixels at 100%. These are procedurally generated wall and cloud fields from the locked material study, at sensor ROI [286, 295, 160, 160], GRBG, shot/read 0.00128/6.5536e−6, capture exposure ×0.25 and display ×4. Both use the same 1k EMA identified above.

![Noisy wall, native EMA with corrected shading and exact wall](results/native-corpus-100k/step001000-flat/images/wall-0.png)

![Noisy cloud, native EMA with corrected shading and exact cloud](results/native-corpus-100k/step001000-flat/images/cloud-0.png)

Eight fresh processes exported 102 MP linear RGB16 TIFFs in **9.11–9.51 s** on the isolated GB10 with cached engines. This covers two launches each on the ISO6400 platform and cab, the ISO100 platform and an independent GFX100S daylight exposure from raw.pixls.us. All used the tracked CUDA kernels. An odd-origin sky ROI matched all 76,800 corresponding codes in the full export. [Timing, input hashes and commands](results/native-corpus-100k/step001000-flat/timing.json) · [ROI verification](results/native-corpus-100k/step001000-flat/roi-check.json)

In a separate diagnostic, applying spectral shrinkage to the learned native output recovered 27.63% of signed weak mesh amplitude. The error inside intentionally empty gaps rose from 0.61 to 3.39 DN16. Estimating each correction on half the Bayer lattice and checking its signed local amplitude on the other half gave 7.67% response and 1.34 DN16 gap error. On the actual right cab crop, diagonal structure reappeared but the rail still broke up and a repeating pattern crossed it. A multiscale local RAW residual-mean correction on top of the flat adjustment changed the exact photograph mean by just +0.005 dB. The released option uses the flat adjustment alone. [Source, matched observations and cab diagnostics](results/native-corpus-100k/step001000-flat/detail-diagnostics.tar.xz)

## Update 5,000

The 5k EMA reaches **30.264 dB** on the same 102 MP photo sheet, gaining **1.853 dB** over fast Corpus and **0.390 dB** over native 1k. It improved 31/32 windows versus 1k and 25/32 versus fast Corpus. The full Corpus control still led all 32. Eight fresh launches using the tracked CUDA kernels wrote 102 MP RGB16 TIFFs in **8.98–9.37 seconds** across the four RAWs. The checkpoint is `/mnt/external/demosaic/runs/native-corpus-100k-v1/step005000.safetensors`. Use it with the `--native-speed` command above. The first 5,000 updates covered 80,000 target slots in 3,056.86 seconds of elapsed training-loop time, including earlier validation and isolated benchmark pauses. The 32-photo training monitor reached 35.417 dB. [Training identity and source hashes](results/native-corpus-100k/step005000/training.json) · [Paired per-photo scores](results/native-corpus-100k/step005000/sheet.json) · [Full export commands, timings and shapes](results/native-corpus-100k/step005000/timing.json)

The fixed 427-photo mean reached **35.472 dB**, up 0.777 dB from 1k and 4.768 dB over the packed multiscale student. Full Corpus leads by 1.775 dB. Known/unseen measured-CFA scores reached **54.000/53.506 dB**, and LineSet37 reached **23.745 dB**, up from 22.562 at 1k. All use EMA and CUDA IEEE FP32. Across the seven noise and exposure settings, 1k to 5k improved 425–427 of 427 photographs per setting after averaging each photograph’s four Bayer phases. ADC-only gained 1.23 dB and still trails full Corpus by 2.89 dB. The ISO12800 prior gained 0.48 dB and trails by 1.19 dB. [Condition breakdown and paired intervals](results/native-corpus-100k/step005000/conditions.json) [Raw observation scores](results/native-corpus-100k/step005000/primary.json) · [LineSet37](results/native-corpus-100k/step005000/lineset.json) · [Updated history](performance-history.md)

The park's small circular roofs have cleaner boundaries than in the binned result. At Handorf the wheel spokes and vertical beams separate, while mortar is discontinuous and color mottling remains on the brick. The two native 160×160 triplets use the same Almaty and Handorf sources, ROIs, GRBG, shot/read coefficients and ×8 display specified in the 1k review. The 5k EMA SHA256 is `27a469ec1d86915dd870c7e4ee0f25e394e920885e1e8cda89ea179dfca989bd`. [Park controls](results/native-corpus-100k/step005000/images/sheet-0-comparison.png) · [Handorf controls](results/native-corpus-100k/step005000/images/sheet-1-comparison.png)

![Noisy Almaty park, native 5k EMA and exact reference](results/native-corpus-100k/step005000/images/sheet-0.png)

![Noisy Handorf façade, native 5k EMA and exact reference](results/native-corpus-100k/step005000/images/sheet-1.png)

On DSCF3879 the coarse fence diamonds remain visible over a mottled background. Foliage is grainier than full Corpus. The dark building bracket loses small openings and the plain sky has a faint color cast. On DSCF3842 the rail is more legible than under the binned preset, while most fine crossings are missing under both priors. Straight horizontal and vertical color discontinuities in the left and right crops line up with tile edges. The two Q2 windows remain soft, the Sony windows remain well defined and GFX50R concrete retains its main edge. ISO100 AHD and the two camera JPEGs are independent qualitative references. [All 14 native crops, noise priors and coordinates](results/native-corpus-100k/step005000/native.json) · [Left cab, nominal](results/native-corpus-100k/step005000/images/mesh-nominal-fine-green-mesh-left.png) · [Right cab, transferred prior](results/native-corpus-100k/step005000/images/mesh-profile3879-fine-green-mesh-right.png)

The [5k deployment review](native-corpus-deployment.md) measures tile-boundary and sky corrections, five additional 100 MP RAWs, and heavily clipped inputs. It includes 102 MP cases that exceed ten seconds.

### Faint ISO6400 texture at update 5,000

Across four independent noise draws, the 5k EMA retains **11.56%** of the signed contrast in the faintest natural texture band. Full Corpus retains **11.69%**. The paired difference is −0.13 percentage points, with a 95% photo-bootstrap interval of −2.59 to +2.15 points. Fine-band error rises from 11.75 to 19.96 linear DN16 RMS. Across noise draws the variance rises from 77.91 to 345.61 DN16², accounting for 99.5% of the extra mean squared error. The historical full-Corpus measurements reproduced from the saved FP32 predictions. [Per-photo results, uncertainty and checkpoint identities](results/native-corpus-100k/step005000-faint/faint.json) · [Matched original study](full-corpus-faint-noise.md)

The test uses 64 held-out photographs, four Bayer patterns per source and four ISO6400 draws per pattern, totaling 1,024 observations. The 2,104 qualifying 16×16 regions come from 48 sources. The band spans 1/8–1/3 cycles per native pixel. In the first preselected crop, the 5k image adds mottling below the branch-shaped boundary. In the second, small light and dark patches interrupt the shield shapes. The outlines within the shields are weak in both models. The 160×160 triplets show noisy Malvar, 5k EMA and exact synthetic pixels at ROI [48, 48, 160, 160], RGGB, shot/read 0.00128/6.5536e−6, display ×1 and contrast ×4 around the same local reference mean. [First native triplet](results/native-corpus-100k/step005000-faint/056ea4c22db1faea173e109d83ecba1df10a1e53-triplet.png) · [Second native triplet](results/native-corpus-100k/step005000-faint/059947d9a94d2e5c6d21c270bd5d9204bd91b580-triplet.png) · [Replay procedure](results/native-corpus-100k/step005000-faint/procedures.tar.xz)

## Update 18,000

The 18k EMA reaches **30.459 dB** on the native 102 MP photo sheet. It gains **2.048 dB** over binned fast Corpus and **0.195 dB** over the native 5k checkpoint. It improves 25/32 photographs versus the binned export and 27/32 versus 5k. Full Corpus with scene detail leads all 32, by 1.454 dB on average. These captures used the same 1152/64 adaptive FP16 export with the standard overlap and FP32 output convolution as the earlier plain native checkpoints. The last isolated launch-to-exit measurements for this architecture were 8.98–9.37 s at 5k. [102 MP sheet and controls](results/native-corpus-100k/step018000/sheet.json) · [Isolated 5k timing](results/native-corpus-100k/step005000/timing.json)

The retrain used 288,000 target slots by this point, including 9,037 Commons batches, 4,455 native RAW batches and 4,508 paired batches. Its ordinary-photo order finished the first pass over all 90,778 sources at update 17,039. Elapsed training-loop time was 11,095.87 s across the three workers, including validation, earlier benchmark pauses and 650 replayed logged updates. The EMA is `f4099d631862b07bb0342d3422f0dc87239afffb8a0cc2d98cea87feb1b04675` at `/mnt/external/demosaic/runs/native-corpus-100k-v1/step018000.safetensors`. [Checkpoint, frozen source and clock binding](results/native-corpus-100k/step018000/training.json) · [Matched parent source order](full-corpus-long100k.md)

| CUDA IEEE FP32 panel | Native 5k | Native 18k | Full Corpus |
| --- | ---: | ---: | ---: |
| Fixed 427 photographs | 35.472 | 35.940 | 37.247 |
| Known measured-CFA scenes | 54.000 | 53.974 | 54.337 |
| Unseen measured-CFA scenes | 53.506 | 53.646 | 53.978 |
| LineSet37, ADC only | 23.745 | 23.955 | 27.653 |

The known-camera mean fell 0.027 dB as the photo and unseen-camera panels improved. The ADC-only photo condition still trails full Corpus by 2.05 dB, the highlight condition by 1.78 dB and the ISO12800 condition by 0.92 dB. [Canonical inputs and scores](results/native-corpus-100k/step018000/primary.json) · [LineSet37](results/native-corpus-100k/step018000/lineset.json) · [Conditions and photo-paired intervals](results/native-corpus-100k/step018000/conditions.json) · [Version history](performance-history.md)

Both 160×160 triplets show noisy Malvar, native 18k and exact synthetic pixels. The observations use GRBG, shot/read 0.00128/6.5536e−6, capture ×0.125 and display ×8. In the Almaty park the individual round structures separate, while the radial roof markings blend together. At Handorf the wheel spokes and timbers survive. Dark streaks and broken mortar rows remain on the brick. The park canvas is [246, 88, 768, 768], with ROI [286, 295, 160, 160]. The Handorf canvas is [250, 78, 768, 768], with ROI [299, 314, 160, 160]. Sources are Nikolai Bulykin and Friedrich Haag respectively, both CC BY-SA 4.0. [Credits, source hashes, geometry and comparison boards](results/native-corpus-100k/step018000/sheet.json)

![Noisy Almaty park, native 18k EMA and exact target](results/native-corpus-100k/step018000/images/sheet-0.png)

![Noisy Handorf façade, native 18k EMA and exact target](results/native-corpus-100k/step018000/images/sheet-1.png)

On DSCF3879 the coarse wire diamonds remain coherent against a mottled background. Some leaf boundaries and building bracket openings are clearer than at 5k. The sky still has a faint uneven cast. On DSCF3842 the vertical rail survives, while the fine crossings are largely missing on both sides under both priors. The transferred profile reveals a few more weak diagonal marks on the right. The ISO100 exposures and both cab JPEGs are independent qualitative references. The Q2 crops stay soft, the Sony airplane windows remain distinct against the bright wall and the GFX50R concrete keeps its seam and surface grain. [All 14 native boards and exposure settings](results/native-corpus-100k/step018000/native.json) · [Platform foliage](results/native-corpus-100k/step018000/images/main-foliage.png) · [Cab right with both JPEGs](results/native-corpus-100k/step018000/images/mesh-profile3879-fine-green-mesh-right.png)

Across four independent ISO6400 noise draws on the 64-photo test, the 18k checkpoint retains 13.19% of faint signed texture contrast, up from 11.56% at 5k. Residual variance also rises from 345.61 to 427.19 DN16². Full Corpus has 11.69% response and 77.91 DN16² variance. The extra texture in 18k includes visible grain in flat surfaces. [Repeated-draw measurements and native triplets](results/native-corpus-100k/step018000-faint/faint.json)

The [residual grain study](native-corpus-grain.md) compares the native mixed-precision export with a noise-conditioned correction on the 18k EMA.


## Update 50,000

The halfway EMA reached **30.802 dB** on the 32 photographic windows in a 102 MP frame. On identical noisy pixels it gained 2.391 dB over binned fast Corpus (26/32 images improved) and 0.343 dB over native 18k (31/32 improved). Full Corpus with scene detail led on all 32, by 1.111 dB on average. The plain native deployment used the same 1152/64 tiles, adaptive DINO and FP16 encoder as at 18k. Eight earlier launches of the same architecture with 5k weights took 8.98–9.37 s. Training continued during the 50k review. [Deployment scores, controls and source geometry](results/native-corpus-100k/step050000/sheet.json) · [Earlier isolated timing](results/native-corpus-100k/step005000/timing.json)

The run delivered 800,000 target slots, including 25,090 Commons, 12,414 native and 12,496 paired batches of 16. It completed its first two passes over all 90,778 ordinary photos. Training-loop time through the last update was 25,136.28 s, including earlier validation, benchmark pauses and the 650 replayed updates. Exported EMA SHA256 `6886307318648abfd8cec31fc0b225f740fa12c6df6ebde16e53f67552f17014` corresponds to `/mnt/external/demosaic/runs/native-corpus-100k-v1/step050000.safetensors`. [Frozen recipe, checkpoint identity, source mixture and training clock](results/native-corpus-100k/step050000/training.json)

| IEEE FP32 EMA panel | Nine blocks at 18k | Nine blocks at 50k | Full Corpus |
| --- | ---: | ---: | ---: |
| Fixed 427 photographs, seven conditions and four CFAs | 35.940 | 36.398 | 37.247 |
| Known camera measured-CFA | 53.974 | 54.113 | 54.337 |
| Unseen camera measured-CFA | 53.646 | 53.828 | 53.978 |
| LineSet37, ADC only | 23.955 | 25.100 | 27.653 |

The remaining gap to full Corpus is 1.159 dB on ADC-only photos, 1.125 dB on highlights and 0.679 dB at the ISO12800 prior. The 32-image training monitor gave 36.319 dB. [Fixed observations](results/native-corpus-100k/step050000/primary.json) · [Condition breakdown](results/native-corpus-100k/step050000/conditions.json) · [LineSet37](results/native-corpus-100k/step050000/lineset.json) · [Source-bound version history](performance-history.md)

At 100%, the Almaty rooftops separate more clearly than in the binned export. Radial texture on each roof remains soft. The Handorf beams and rosette spokes survive, with discontinuous brick mortar and less discoloration than at 18k. Each triplet shows noisy Malvar, native 50k and exact synthetic target. Both use GRBG, shot/read 0.00128/6.5536e−6, capture ×0.125 and display ×8. The park uses canvas [246, 88, 768, 768] and ROI [286, 295, 160, 160]. Handorf uses canvas [250, 78, 768, 768] and ROI [299, 314, 160, 160]. Sources are Nikolai Bulykin and Friedrich Haag respectively, both CC BY-SA 4.0. [Matched park comparison](results/native-corpus-100k/step050000/images/sheet-0-comparison.png) · [Matched façade comparison](results/native-corpus-100k/step050000/images/sheet-1-comparison.png)

![Noisy Almaty rooftops, native 50k and exact reference](results/native-corpus-100k/step050000/images/sheet-0.png)

![Noisy Handorf façade, native 50k and exact reference](results/native-corpus-100k/step050000/images/sheet-1.png)

On DSCF3879 the main chain-link diamonds hold together and the small bracket openings are clearer than at 18k. The background and foliage remain mottled, and the sky retains a faint cast. On DSCF3842 both priors retain the vertical rail. Most fine crossings are missing on both sides, with a few diagonal traces on the right under transferred conditioning. The ISO100 exposures and both camera JPEGs are qualitative references. The Q2 blue surfaces are soft. The Sony aircraft windows remain distinct alongside the smooth wall. The GFX50R concrete seam and some surface grain survive. [All 14 native views, noise coefficients and display exposure](results/native-corpus-100k/step050000/native.json) · [Platform building](results/native-corpus-100k/step050000/images/main-building-detail.png) · [Right cab with both camera JPEGs](results/native-corpus-100k/step050000/images/mesh-profile3879-fine-green-mesh-right.png)

On the 64-photo repeated-draw test, native 50k cut sampling variance from 427.19 at 18k to 194.79 DN16². Signed faint contrast fell from 13.19% to 10.82%. Full Corpus gave 77.91 DN16² and 11.69%. On the native triplets the branch boundary is visible, but the delicate streaks around it largely disappear. The shield outlines survive and the interior figures remain blurred. Adding the residual grain correction brought error RMS from 15.92 to 12.14 DN16 and signed contrast to 9.77%. The complete corrected deployment scored 30.881 dB on the 102 MP sheet. [Repeated ISO6400 draws and native triplets](results/native-corpus-100k/step050000-faint/faint.json) · [50k grain, independent exposures and crop review](native-corpus-grain.md#update-50000)


## Completed 100,000-update retrain

The trained nine-block model uses all native Bayer sites. It finished **100,000 optimizer updates at batch 16**, the same 1.6 million target slots as the full Corpus parent. The new run used 49,970 Commons batches, 25,016 native RAW batches and 25,014 paired RAW batches. The 531,903 ordinary-photo slots cover five complete shuffled passes over all 90,778 photos and a sixth visit to 78,013 of them. All 5,056 logged ordinary-photo records matched the bound source ID, cache SHA256 and draw index, including replayed slots. The protected platform and cab scenes and their siblings stayed out of training. [Actual source trace and order audit](results/native-corpus-100k/step100000/coverage.json)

Across the three workers the elapsed training-loop time through the last optimizer update was **47,295.91 s (13 h 8 min 16 s)**. That includes earlier validation, previous benchmark pauses and the 650 replayed updates. The final 32-photo training monitor scored 36.565 dB. Every exported restoration tensor matched the saved EMA. The deployment checkpoint is `/mnt/external/demosaic/runs/native-corpus-100k-v1/step100000.safetensors`, SHA256 `8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d`. The frozen DINOv3 weights are resolved separately. The training checkpoint, optimizer and raw weights are retained at the adjacent `step100000.pt`. [Training identity, frozen recipe, parent and segment clocks](results/native-corpus-100k/step100000/training.json)

The fixed 427-photo panel reached **36.633 dB** in IEEE FP32 with EMA weights. The last 50,000 updates gained 0.235 dB (95% paired photo interval 0.221–0.252 dB), improving 425 of 427 source means. Full Corpus leads on all 427, by 0.615 dB on average (0.592–0.638 dB). Known/unseen measured-CFA scores reached **54.126/53.920 dB**, compared with 54.337/53.978 dB for the parent. LineSet37 rose from 25.100 dB at 50k to **25.698 dB**, against 27.653 dB for the parent. The fixed 427 photos and 32 sheet source IDs were checked against all 90,778 ordinary training IDs. [Source-balanced paired results and split check](results/native-corpus-100k/step100000/paired-photos.json) · [Seven noise and exposure conditions](results/native-corpus-100k/step100000/conditions.json) · [Camera coverage](results/native-corpus-100k/step100000/primary.json) · [LineSet37](results/native-corpus-100k/step100000/lineset.json) · [Updated performance history](performance-history.md)

The plain 1152/64 native EMA scored **31.023 dB** on 32 matched photographic windows in one 102 MP sensor frame. It gained **2.612 dB** over binned fast Corpus (26/32 photos improved) and 0.221 dB over native 50k (31/32 improved). Full Corpus with scene detail led on all 32, by 0.890 dB on average. At Almaty the surrounding rooftop boundaries and small domes separate. The radial ornament still loses fine structure. At Handorf the wheel spokes, timber edges and several brick courses survive, while the binned export shows a conspicuous crosshatch and blurred mortar. Small lettering and roof grain remain softer than the target. [Matched full-frame photographic observations](results/native-corpus-100k/step100000/sheet.json)

Both native 160×160 triplets use the final EMA, GRBG, shot/read 0.00128/6.5536e−6, capture ×0.125 and display ×8. The Almaty source canvas is [246, 88, 768, 768] with local ROI [286, 295, 160, 160], Nikolai Bulykin, CC BY-SA 4.0. Handorf uses canvas [250, 78, 768, 768] and local ROI [299, 314, 160, 160], Friedrich Haag, CC BY-SA 4.0. [Almaty including the binned control and full Corpus](results/native-corpus-100k/step100000/images/sheet-0-comparison.png) · [Handorf including both controls](results/native-corpus-100k/step100000/images/sheet-1-comparison.png)

![Noisy Almaty rooftops, native 100k EMA and exact synthetic target](results/native-corpus-100k/step100000/images/sheet-0.png)

![Noisy Handorf façade, native 100k EMA and exact synthetic target](results/native-corpus-100k/step100000/images/sheet-1.png)

On DSCF3879 the plain endpoint retains the coarse fence diamonds, slender foliage outlines and several triangular bracket openings. The fence background is softer and blotchier than full Corpus and the plain sky has a faint cast. The DSCF3842 rail remains visible. Most fine mesh is missing under the nominal prior and the transferred right-hand view contains short diagonal streaks. Both ISO100 photographs and both cab JPEGs remain qualitative references. The Q2 surfaces are soft, the Sony aircraft windows remain distinct against a smooth background and the GFX50R concrete retains its joint and granular texture. [All fourteen standing native crops, both cab priors and display settings](results/native-corpus-100k/step100000/native.json)
