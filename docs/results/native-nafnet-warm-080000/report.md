# Warm NAFNet at 80,000 updates

The 80,000-update EMA used 2,560,000 examples in 56.50 active training hours. The separate primary evaluation took 16.1 minutes. Checkpoint SHA256 `9a55d847a76330133f6d5fd1191a5dabb65d994a9d75b2aea6be625b8d8d3955`.

The photo manifest SHA256 is `73bb83775dbd586037af779c4acf39319fd95ac5851bd4ef4c3facb1d3c73c63`. The RGB initialization traces to donor `cd685efaae01f7c4e9951f2deab05780079c8eb1e49ed664b72f6db04dabb445`.

The run initialized the NAFNet trunk and scaled RGB head from the SIDD donor. Effective batch size was 32. Photo crops grew from 192 to 256 to 320 pixels. The sample mix was 75% Commons photographs, 15% paired camera observations, 5% native targets, 3% PixelShift and 2% flats. Primary scores use the EMA in single-exposure CUDA IEEE FP32 with a zero lens prior. The native camera review uses FP16 with embedded lens data and the registered noise profiles. [Endpoint and policies](checkpoint.json) · [Training recipe and measured duration](training.json)

## Full-frame GB10 benchmark

The accelerated 80k model took **61.25–61.56 s** from CLI launch to exit on the two GFX100S RAWs. Each TIFF contains 11,662 × 8,746 native pixels of linear camera RGB16 (101.996 MP). The default 80k policy took 163.2 s on the cab. TensorRT with its larger tile grid delivered **2.66×** the throughput there, but the project’s 30 s target would require a further **2.05×** speedup. Shipping Quality completed the same exports in 33.3–33.9 s.

| Cached ISO 6400 RAW | Model and execution | Full CLI wall time (s), individual runs | Tiled restoration (s) | PyTorch peak allocation (GB) |
| --- | --- | --- | --- | ---: |
| DSCF3842 cab | NAFNet 80k, default PyTorch | 163.27, 163.17 | 160.37, 160.33 | 1.27 |
| DSCF3842 cab | NAFNet 80k, TensorRT | 61.56, 61.27 | 57.90, 57.70 | 1.43 |
| DSCF3842 cab | Quality, both paired runs | 33.94, 33.67 / 33.52, 33.42 | 30.44, 30.23 / 30.17, 29.92 | 2.29 |
| DSCF3879 platform | NAFNet 80k, TensorRT | 61.25, 61.54 | 57.81, 57.98 | 1.43 |
| DSCF3879 platform | Quality | 33.30, 33.41 | 29.88, 29.81 | 2.29 |

Each block ran Quality, candidate, candidate, Quality under the project GPU lock. Each export used a fresh CLI process, a cached RAF, a local TIFF destination and automatic noise estimation, which selected nominal ISO 6400 on both scenes. The candidate used embedded Fuji lens calibration. Wall time includes process startup, model and engine load, RAW decoding, restoration and writing the TIFF and sidecar. The measurement excludes engine building and subsequent file hashing. Peak allocation is PyTorch’s allocator metric. TensorRT workspace and other processes also use unified memory. The GB10 was shared with background corpus workers throughout the benchmark. [Cab eager timings](eager-cab-timing.json) · [Cab TensorRT timings](../v11-backbone-gate0/nafnet-warm-080000-raw-timing.json) · [Platform TensorRT timings](trt-platform-timing.json)

NAFNet’s default grid uses 713 tiles of 512 pixels, overlap 128, batch two. TensorRT uses 130 tiles of 1024 pixels, overlap 64, batch one. All 2,080 hidden patches per frame ran through the bound engines. Quality uses 520 tiles of 512 pixels, overlap 64, batch four. At a fixed 1024-pixel tile size the three synthetic amplitude tests took 438–444 ms with TensorRT and 1,007–1,017 ms in eager FP16. The engine’s largest RMS error against IEEE FP32 was 0.000927 in normalized camera RGB on the highest-amplitude input. Each repeated full-frame export produced a byte-identical TIFF within its method and scene. [Static validation, device, software and engine hashes](../v11-backbone-gate0/nafnet-warm-080000-engine-1024.json)

At the **same 1024 grid**, TensorRT versus eager FP16 had a median per-crop linear RMS difference of 0.30 DN16 across all 37 cases. The largest crop RMS was 6.93 DN16 on bark. On the 8-bit displays the largest crop RMS was 0.234 codes (Handorf façade), with an individual maximum difference of 7 codes anywhere in the set. Changing just the eager grid from 512/128 to 1024/64 had a larger effect, with median 3.53 and maximum 18.47 DN16 RMS (IFC helipad at ISO 1600). On the accelerated native boards the specks, incomplete cab diamonds and rough platform-fence openings remain visible. The 1024-grid eager and TensorRT replays both yielded 11 left and 13 right cab specks at each prior. [Matched-grid arithmetic comparison](../v11-backbone-gate0/nafnet-warm-080000-deployment/numerics.json) · [Grid-only comparison](../v11-backbone-gate0/nafnet-warm-080000-deployment/grid.json) · [Cab](../v11-backbone-gate0/nafnet-warm-080000-deployment/cab.png) · [Platform](../v11-backbone-gate0/nafnet-warm-080000-deployment/platform.png) · [Exact targets](../v11-backbone-gate0/nafnet-warm-080000-deployment/exact-targets.png)

Both 160 × 160 nominal-ISO cab crops were also read directly from the timed full-frame TensorRT TIFF. All **153,600 RGB channel values** matched the corresponding independent ROI replay after encoding with the full frame’s linear headroom. The platform timing used nominal ISO 6400, while its registered standing crop uses the station fit. [TIFF hash, crop coordinates and encoded comparisons](full-frame-cab-crops.json) · [Verification program](check-full-frame.py)

To repeat the paired timings on this workstation with the validated local plans, run from the repository root. The output paths below are separate from the published receipts.

```bash
source scripts/env.sh
ck=.cache/unified-v11/nafnet-warm/nafnet-warm-080000.safetensors
flock .cache/unified-v11/training.lock .venv/bin/python scripts/time_native_raw_export.py "$ck" .cache/80k-cab-repeat.json
flock .cache/unified-v11/training.lock .venv/bin/python scripts/time_native_raw_export.py "$ck" .cache/80k-platform-repeat.json --scene platform
flock .cache/unified-v11/training.lock .venv/bin/python scripts/time_native_raw_export.py "$ck" .cache/80k-eager-repeat.json --eager
```

## Matched numerical panels

| Panel | PSNR (dB) | Δ vs Quality (dB, paired 95% interval) | Wins vs Quality | Δ vs circular-pupil-576 (dB) |
| --- | ---: | ---: | ---: | ---: |
| 427 photos | 36.744 | -0.503 [-0.535, -0.472] | 12/427 | -0.524 |
| Known cameras | 53.832 | -0.505 [-0.981, +0.000] | 1/4 | -0.463 |
| Unseen cameras | 53.848 | -0.131 [-0.311, +0.024] | 2/5 | -0.045 |

The 80k EMA improved over its own 2k EMA on **427 of 427 photographs**, by 2.298 dB on average (paired 95% interval +2.223 to +2.376). The known and unseen camera gains were 0.098 and 0.145 dB, with both intervals spanning zero. Against shipping Quality, the largest known-scene loss was 1.137 dB on 7D-1. On the separate 512-photo six-repeat test, total linear SNR trailed Quality by 0.280, 0.413 and 0.650 dB at low, middle and high gain. [Same-run 2k comparison](paired-vs-2k.json) · [Camera scenes](paired-primary.json) · [Repeat-exposure results](confirm-snr.json)

On 128 held-out photos with simulated chromatic aberration, supplying the lens field improved the 80k result by 1.401 dB over blind inference (96/128 wins). With the supplied field it averaged 35.364 dB versus 35.533 for geometrically corrected Quality and 35.677 for the 2k NAFNet. Both paired intervals against these comparators span zero. [Optical comparisons on matched sources](paired-optics-vs-2k.json)

On the fixed **16-photo development subset**, ordinary-noise PSNR rose from 36.605 dB at 20k to 36.910 at 40k, 37.008 at 60k and 37.036 at 80k. The last 20,000 updates added 0.028 dB on that subset. Each measurement used the same 80 observations. [20k](../v11-backbone-gate0/nafnet-warm-preview-020000.json) · [40k](../v11-backbone-gate0/nafnet-warm-preview-040000.json) · [60k](../v11-backbone-gate0/nafnet-warm-preview-060000.json) · [80k](../v11-backbone-gate0/nafnet-warm-preview-080000.json)

The five ordinary-noise conditions average -0.522 dB versus Quality. The full427 result above includes ADC-only and highlights.

| Photo condition | Δ vs Quality (dB) |
| --- | ---: |
| adc-only | -0.323 |
| iso100-prior | -0.445 |
| iso1600-prior | -0.542 |
| iso12800-prior | -0.555 |
| shadows | -0.502 |
| highlights | -0.593 |
| legacy-noise | -0.565 |

[Recipe, source and timing](training.json) · [Per-panel comparisons](paired-primary.json) · [Optical targets](optical.json) · [Flat nulls](flat-nulls.json)

## Sensitivity to negative sensor samples

A second test used 128 synthetic dark flat fields with known RGB values, four Bayer patterns, four brightness levels and the two registered cab noise profiles. Each field was restored twice in IEEE FP32, with identical photon and Gaussian read noise. The second observation added the negative-only sampler from the planned Stage 1B recipe at its calibrated frequency. It changed 186 detector samples, 128 of them inside the scored area. At each of those sites we measured the largest green-channel drop within 5 × 5 native pixels and RGB RMS error against the true flat. Values below are camera-linear DN16. [Inputs, per-site measurements and calibration hash](synthetic-negative-tail.json) · [Replay program](../../../scripts/probe_nafnet_shadow_tail.py)

| Model | Median green drop | 90th percentile green drop | Median local RGB RMS, before → after |
| --- | ---: | ---: | ---: |
| Quality | 4.8 | 50.2 | 4.0 → 6.0 |
| Warm NAFNet 80k | 90.9 | 695.4 | 6.4 → 47.0 |

The isolated negative samples darken the 80k reconstruction much more than Quality even on a surface with no wire or texture to reconstruct. This gives Stage 1B a repeatable test alongside the real cab images. On the separate 96-surface flat and slope panel without injected tails, mean green high-pass RMS was 13.98 DN16 for NAFNet and 3.91 for Quality. [Flat-field and slope controls](flat-nulls.json)

## Native comparisons

Reviewed all 37 registered cases against shipping outputs and the available references at native resolution. The fixed run used 512-pixel tiles with 128-pixel overlap and batch two. [Crop coordinates, display exposures, noise conditioning and checkpoint hashes](fixed-run.json)

**Ochanomizu platform, DSCF3879 at +2 EV.** NAFNet leaves the fence diamonds visible, with darker, rougher openings than Quality. The building braces and leaf tips merge compared with the independent ISO 100 frame. A few colored points stand out in an otherwise even sky. High-pass sky RMS is 7.49 DN16, versus 0.33 for Quality and 2.17 for circular-pupil. [Platform, building, foliage and sky](platform.png) · [Camera-linear sky measurement](platform-sky.json)

**Fine green cab mesh, DSCF3842 at +4 EV.** At nominal ISO 6400, NAFNet retains 21% and 26% of the two ISO 100 wire contrasts on the left, and 34% and 37% on the right. The station fit gives 17% and 21% on the left, and 31% and 33% on the right. At both settings it retains more modulation than Quality in all four directions. Many crossings still disappear, especially on the left. On the right, mottling and isolated purple-black specks break up the lattice. DSCF3835 and both camera JPEGs are photographic references with different rendering, aperture or shutter time. [Native comparisons with both JPEGs](cab.png) · [Directional contrast](cab-contrast.json)

The original RAW replay reproduced the saved linear crops exactly. At nominal ISO the speck detector counted 10 left and 15 right. At the station fit it counted 11 and 14. Quality scored zero throughout. Replacing 41 unusually negative Bayer samples at nominal ISO or 74 at the station fit in a diagnostic copy removed all detected specks. The incomplete wire crossings persisted. This activates the scheduled synthetic negative read-noise tail for Stage 1B. [Original and edited crops](shadow-specks/cab-specks.png) · [Per-site diagnostic](shadow-specks/cab-specks.json) · [Bound training decision](shadow-specks/training-decision.json)

**Guangzhou IFC, DSCF5964 at +4 EV.** ISO 700 retains the most helipad rim texture and also shows the most grain. At 1600 and 2500 the larger braces remain legible while the inner markings soften. Across the three priors the tower boundary stays distinct, with a faint broad light band along it. The four open-sky views look largely smooth with isolated colored points most apparent at 700. Shifting the tile grid changes the registered tower crop by 4.35, 6.37 and 8.49 DN16 RMS respectively (Quality 4.35, 5.52 and 5.70). [ISO 700 and camera JPEG](ifc-iso700.png) · [ISO 1600](ifc-iso1600.png) · [ISO 2500](ifc-iso2500.png) · [Shifted-grid measurements](fixed.json)

In a second grid test, moving the overlap from 128 to 144 or 160 pixels at fixed tile size changed the four open-sky ROIs by 0.34–1.54 DN16 RMS across the three ISO settings. The helipad, which includes bright clipped windows, moved by 51–80 DN16 RMS under the same changes. [Open-sky overlap sweep](open-sky-grid.json) · [Helipad, tower edge and fence overlap sweeps](grid.json)

**Union Pacific plaque, DSCF3689 at +2 EV.** The three stars have aligned color edges and soft tips. The calibrated profile gives a 4.02-pixel transition and a 0.12-pixel RGB midpoint spread, versus 3.12 pixels for circular-pupil. The star plateaus show small undulations without a strong repeated ringing fringe. Circular-pupil and the camera JPEG separate the date and shield lettering more clearly. [Calibrated native plaque](calibrated-plaque.png) · [Star row profiles](calibrated-star-row.png) · [Profile measurements](calibrated-plaque.json)

**Exact photo targets.** Major bark fissures and fur tufts survive, while finer hairs merge. The Almaty rooftop outlines remain clear enough to locate individual domes, but their radial spokes blur. On the Handorf façade, colored grain and uneven mortar lines are visible beside the sharper exact target. The flower and dormer crops below also lose seed texture and roof tiles. In both boards the third column, labeled “Unified GAT,” is this 80k NAFNet EMA. [Bark, fur, Almaty and Handorf](exact-targets.png) · [Two optical triplets and native ROI provenance](triplets.json)

The following native crops use exact integrated synthetic sensor targets. The camera JPEG and independent ISO 100 photographs on the standing boards are qualitative references.

![Native noisy, restored and exact reference](target-1.png)

Source `49532c6d803139b3503ff0e518d20c8362eee177`, detector ROI `[2462, 968, 96, 96]`, RGGB, shot 5.373e-05, read variance 6.026e-09, display +0 EV.

![Native noisy, restored and exact reference](target-2.png)

Source `7d1709a77030a49ab0863ba15346b891041da69f`, detector ROI `[10542, 3586, 96, 96]`, RGGB, shot 8.465e-06, read variance 5.203e-10, display +0 EV.

[DSCF3842 dark speck replay](shadow-specks/cab-specks.json) · [Cab and both JPEGs](cab.png) · [Platform, foliage, fence and sky](platform.png) · [Union Pacific stars](plaque.png) · [Calibrated star profiles](calibrated-plaque.json) · [IFC ISO 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Bark, fur, Almaty and Handorf](exact-targets.png) · [Full crop provenance](fixed-run.json)
