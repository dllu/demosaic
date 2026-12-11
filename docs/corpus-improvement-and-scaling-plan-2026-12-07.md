# Training Corpus Improvement, Cleanup, and Scaling Plan (2026-12-07)

This document diagnoses concrete quality, resolution, and genre skews in the current binned Wikimedia Commons Quality Images (QI) training corpus (`manifest4.jsonl`, `90,778` training photos) and lays out a **zero-downtime plan** to clean up storage on `/mnt/external`, replace noisy/low-res legacy targets with modern high-megapixel and camera-linear RAW targets, and broaden geographic and genre coverage (especially **people/portraits** and **Asian scenes**).

All work in Phases 0–4 is **CPU/network/I/O only** and designed to run concurrently on `/mnt/external` **without interrupting the active `nafnet-warm` GPU training run**.

---

**Implementation completed December 10.** The scoped release admits **117,213 Wikimedia photographs and 277 camera-linear RAW targets**. Of the photographs, 5,959 came from targeted regional categories and 3,689 from US government collections. There are 27,292 originals at ≥36 MP, up from 366 in the historical train split. The 150–200k staged mix in §8 includes additional providers and remains a planning scenario. The cleanup freed 159.2 GiB. The original trainer completed all 80,000 updates, and the separate continuation subsequently loaded the frozen corpus. [Release and exclusions](corpus-v2.md) · [Verified release receipt](results/corpus-v2-20261207/release.json)

## 1. Executive Summary & Audit of the Current Corpus

An audit on `2026-12-07` of `/mnt/external/qi/quality_images.sqlite3` (`460,223` indexed rows) and the active Stage-1 training manifest (`.cache/current-quality-20261023-v1/V124-source-loss-5600-to11200-review-v1/future-cohort-v1/manifest4.jsonl`, `95,336` total rows: `90,778` train / `2,303` val / `2,255` test, all binned `4×4` with `min_binned_side = 512`) revealed **three major flaws**:

1. **Severe smallest-first download skew (98.1% of eligible `≥ 36 MP` QI photos are still undownloaded):**
   Because the archive downloader processed smaller/older files first, `99.5%` of `< 6 MP` files are already downloaded while almost every modern high-resolution file is still `pending`.

   | Status | `< 6 MP` | `6–8 MP` | `8–12 MP` | `12–20 MP` | `20–36 MP` | `≥ 36 MP` | Total |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | `downloaded` | 31,598 | 31,487 | 55,440 | 53,363 | 9,576 | **653** | 182,117 |
   | `pending` | 166 | 2,585 | 26,095 | 123,423 | **88,662** | **34,614** | 275,545 |
   | `excluded` | 1,226 | 104 | 176 | 358 | 206 | 407 | 2,477 |
   | `failed` | 4 | 10 | 34 | 27 | 7 | 2 | 84 |
   | **Total indexed** | **32,994** | **34,186** | **81,745** | **177,171** | **98,451** | **35,676** | **460,223** |

   *(Pending `≥ 20 MP` alone includes **`94,187` photos with upload/revision timestamps in `2018–2026`** — `9,545` from 2026, `15,187` from 2025, `14,363` from 2024, `11,572` from 2023 — plus **`65` pending lossless TIFFs** (`5.9 GiB`). The `1,456` PNGs in the index are already marked `excluded`.)*

2. **Legacy low-MP / dirty ground truth inside active `manifest4.jsonl`:**
   - Original `manifest4.jsonl` training MP distribution (all `4×4` binned):
     - `< 6 MP`: `3,126` (`3.4%`)
     - `6–8 MP`: `17,130` (`18.9%`) → **`20,256` photos (`22.3%`) are `< 8 MP`!**
     - `8–12 MP`: `34,884` (`38.4%`)
     - `12–20 MP`: `30,070` (`33.1%`)
     - `20–36 MP`: `5,202` (`5.7%`)
     - `≥ 36 MP`: **`366` (`0.4%`)**
   - While `min_binned_side = 512` at `4×` barely filters out images like a `2007×1505` (3.0 MP) juvenile gull photo (`1505 // 4 = 376 < 512`), images barely past `2048 px` short edge (`~5.6 MP` early-2000s/2010s digicams and early DSLRs) **do** enter training. Many suffer from visible purple/green chromatic aberration, gritty luminance/chroma noise in flat water/sky, JPEG artifacts, and aggressive sharpening halos.
   - **Restoration hypothesis.** Supervised loss rewards reproducing chromatic fringes, sharpening halos and noise present in a target. The effect on low-ISO or ADC-only PSNR for the 116M-parameter NAFNet requires a matched training experiment on the revised corpus.

3. **Extreme photographer, regional, and genre concentration:**
   - Across `manifest4.jsonl` (`4,479` unique authors), **10 photographers account for `22,891` photos (`25.2%`)**; the top 5 alone (`Diego Delso` 3,657, `mattbuck` 3,237, `Ermell` 3,075, `Jacek Halicki` 2,851, `Bernard Gagnon` 2,727) are **`15,547` (`17.1%`)**.
   - Across all `460,223` indexed QI images (`10,263` unique authors), **the top 10 authors account for `131,955` images (`28.7%`)** (`Diego Delso` 23,619, `Johann Jaritz` 18,683, `Dietmar Rabich` 16,831, `Krzysztof Golik` 15,841, `Jacek Halicki` 15,727, `Ermell` 12,784, `Agnes Monkelbaan` 7,708, `Dominicus Johannes Bergsma` 7,111, `Wolfgang Moroder` 7,103, `H. Zell` 6,548).
   - Architecture, churches, transport and birds are prominent in the reviewed examples. The proposed coverage priorities are people, hair, textiles, East/South/Southeast Asian street scenes, scripts, food, mixed indoor light and fine meshes. The author audit measures photographer concentration. It does not establish regional or demographic prevalence, or the cause of any coverage gaps.
   - Meanwhile, the **real measured camera banks** are tiny (`32` paired scenes, `106` native scenes, `104` PixelShift scenes), and decoded sRGB JPEG channels have a `1.0` ceiling, starving the highlight-boundary objective.

---

## 2. Phase 0: Storage Safety & Live Cleanup on `/mnt/external`

Storage snapshot (`2026-12-07 10:11 PST`):
- Internal NVMe `/`: `3.7T` total, **`731G` free** (`80%` used). *Prefer `/mnt/external` so internal disk stays available for other workloads and avoids excess SSD wear.* Note `.cache/unified-v11` (`26G`) currently lives on `/`.
- External SSD `/mnt/external` (Samsung 990 EVO 4 TB, USB 3.2 20 Gbps): `3.6T` total, **`545G` free** (`86%` used).
  - `/mnt/external/qi`: `784 GiB` (`182,117` downloaded raw files + `1.2G` SQLite DB).
  - `/mnt/external/demosaic`: **`2.3 TiB`**.
- Spinning array `/mnt/dataz`: 4-disk RAIDZ2 ZFS DAS (**Seagate Barracuda** spinning HDDs, `48 TB` raw, **`~27 TB` available**). Holds valuable personal data and spins down after 5 minutes of idle (~20 s wake) — use **only** for rare, large sequential operations per §2.4.

### 2.1 Critical DO-NOT-DELETE paths (actively referenced while `nafnet-warm` trains)

**Do NOT mutate `manifest4.jsonl` or delete any of these folders while `nafnet-warm` is active.** `scripts/train_native_backbone.py` strictly verifies the SHA-256 of `manifest4.jsonl` (`73bb83775dbd586037af779c4acf39319fd95ac5851bd4ef4c3facb1d3c73c63`) against `recipe.json` on every slice resume.

1. **All 9 directories spanned by `manifest4.jsonl`** (`95,336` rows, `~478 GiB` total — **note 4 are named `*-quarantine`!**):
   - `/mnt/external/demosaic/commons-frozen44732-bin4-v1` (`44,511` files, `167G`)
   - `/mnt/external/demosaic/commons-incoming-20261016-v3-quarantine` (`14,381` files, `79G`)
   - `/mnt/external/demosaic/commons-incoming-20261016-v2-quarantine` (`10,546` files, `55G`)
   - `/mnt/external/demosaic/commons-incoming-20261017-v5-quarantine` (`9,217` files, `55G`)
   - `/mnt/external/demosaic/commons-incoming-20261017-v4-quarantine` (`8,856` files, `51G`)
   - `/mnt/external/demosaic/commons-post4557-preparation-20261019-v1` (`2,742` files, `28G`)
   - `/mnt/external/demosaic/commons-post4000-preparation-20261022-v1` (`2,391` files, `24G`)
   - `/mnt/external/demosaic/commons-extension-20261016-bin4-v1` (`1,806` files, `7.2G`)
   - `/mnt/external/demosaic/commons-qi-local-preparation-memory-recovery-20261019-v1` (`886` files, `12G`)
2. **Tooling/runtime symlink target:** `/mnt/external/demosaic/workspace-cache` (all `.cache/{torch,torchinductor,inductor,triton,cuda,tensorrt,huggingface,uv,python,tmp,demosaic}` symlinks point here!).
3. **Referenced config/data roots:** `raw-pixls-expansion-quarantine-v2` (41 config/index refs), `references` (80 refs), `models` (shipping/teacher weights), `commons-v1` (8 refs), and `commons-{source-tail,post4000}-reviewed-*`.
4. **Symlinked historical archive:** `/mnt/external/demosaic/ssd-cleanup-20261202` (`944G`) is **not** unreferenced junk — checkout symlinks under `.cache/<study>/<file>` point directly into `ssd-cleanup-20261202/files/` (see `docs/storage.md` and `/mnt/external/demosaic/ssd-cleanup-20261202/README.md`).

### 2.2 Audited storage reclamation

1. **Write a read-only reference-graph script first** that collects every path under `/mnt/external/demosaic` referenced by:
   - `configs/*.json`, `.cache/unified-v10/data/**`, `.cache/unified-v11/**`, `.cache/fixed-qualitative/**`, canonical `427`/`512` validation indices, `docs/results/**/checkpoint*.json`,
   - every symlink under `.cache/` (resolved targets), and
   - currently open file descriptors (`lsof` / `/proc/*/fd`).
2. **Move cold historical artifacts to `/mnt/dataz/scratch`** (or delete confirmed-obsolete intermediate optimizer `resume.pt` / scratch `.tif` dumps) from:
   - `ssd-cleanup-20261202` (`944G` — preserve checksum manifests and any pinned shipping/val symlinks; cold studies can be migrated to `/mnt/dataz/scratch/demosaic-archive-20261202` if desired, or unreferenced `.pt`/`.tif` intermediates deleted after approval),
   - `evaluation` (`177G`), `runs` (`136G`), `cold-full-frame-20261108-v1` (`94G`), `quality-20261107` (`91G`), `scene-full-epoch-storage.7RnZMoQt` (`29G`), `V112-continuations-quality-20261024-v3` (`25G`), `benchmarks` (`21G`), `quality-20261103` (`16G`).
3. **Optionally retire raw `< 12 MP` JPEGs in `/mnt/external/qi` (`~118k` files)** to `/mnt/dataz/scratch/qi-legacy-raw` (after verifying no validation script reads the original raw JPEG rather than the binned `.npy`). Do **not** touch `quality_images.sqlite3` rows — mark them archived with their new path so hashes and attribution remain intact.
4. **Throttle I/O** on every bulk move or `rm -rf` so `nafnet-warm`'s dataloader stays smooth:
   ```bash
   nice -n 19 ionice -c 3 <command>
   ```
5. **USB enclosure hygiene:** check that USB autosuspend is disabled for `/dev/sda1` (`/sys/bus/usb/devices/.../power/control = on`) before running an 18-day unattended pipeline.

### 2.3 Raw vs. binned storage math (use stream-bin-and-offload!)

Downloading all pending `≥ 20 MP` JPEGs and keeping them raw on `/mnt/external` would overflow the 4 TB SSD:

| Pending subset | Files | Raw JPEG size | Est. binned RGB16 `.npy` size | Est. lossless compressed (uint16 PNG/zstd) |
| --- | ---: | ---: | ---: | ---: |
| `pending ≥ 36 MP` | 34,614 | **846.1 GiB** | `~140–180 GiB` *(at `8×8`)* | `~85–115 GiB` |
| `pending ≥ 20 MP` (`2018+`) | 94,187 | **1,685.5 GiB** | `~350–450 GiB` *(at `6×6` / `8×8`)* | `~210–280 GiB` |
| `pending ≥ 20 MP` (all years) | 123,276 | **2,141.0 GiB** | `~450–580 GiB` *(at `6×6` / `8×8`)* | `~270–360 GiB` |
| `pending image/tiff` | 65 | **5.9 GiB** | `~0.5 GiB` | `~0.3 GiB` |

**Recommended ingestion mode (stream-bin-and-offload):**
- Download into a bounded staging buffer (e.g. `≤ 100 GiB` on `/mnt/external/corpus-v2/staging/`).
- Verify exact `byte_size` and `SHA-1` against Commons metadata.
- Extract & store EXIF metadata (camera, lens, ISO, shutter, aperture, focal length, software, GPS, capture date, ICC profile) and full CC attribution (`author`, `license`, `license_url`, `page_url`, `original_url`, `sha1_hex`) in SQLite.
- Run CPU quality gates (Phase 2).
- Linearly bin passing images into `/mnt/external/corpus-v2/binned/` (uint16 `.npy` or fast zstd-framed `.npy.zst` to keep `/mnt/external` hot cache fast and compact).
- **Offload** verified raw originals **only if worth keeping locally** (default for re-downloadable public web JPEGs: **discard** after SHA-1/SHA-256 verification and linear binning so we avoid unnecessary HDD wear on `/mnt/dataz`; SQLite preserves full attribution, license, EXIF, and original URL for CC BY / CC BY-SA compliance).

### 2.4 `/mnt/dataz` HDD-preservation policy (Seagate Barracuda RAIDZ2)

Because `/mnt/dataz` uses consumer Seagate Barracudas (sensitive to spin-up/head-park cycling, random small-file churn, and high annual TBW — typically rated `~55 TB/yr`) with a **5-minute idle spindown timer**, and **everything on `/mnt/dataz` (not just `/mnt/dataz/pictures`) is valuable personal data**, treat the entire array outside your own newly created files under `/mnt/dataz/scratch` as **strictly read-only** (never modify, move, or delete any pre-existing data anywhere on `/mnt/dataz`, and avoid touching `/mnt/dataz` at all when `/mnt/external` suffices). When `/mnt/dataz` is used, follow strict sequential-only batching:

- **NEVER trickle-write or trickle-read** to `/mnt/dataz` (e.g., downloading directly at `0.5 req/s`, deleting individual files slowly, or running a random-access training dataloader off `/mnt/dataz`). That triggers repeated spin-up/down cycles (`Start_Stop_Count` / `Load_Cycle_Count`), which causes far more mechanical wear than a single contiguous transfer.
- **NEVER put active training data, SQLite WAL files, or `resume.pt` checkpoints on `/mnt/dataz`.** All hot I/O stays on `/mnt/external` (Samsung 990 EVO SSD).
- **Prefer discarding re-downloadable public JPEGs over archiving `2 TiB` of them to `/mnt/dataz`:** Commons/Open Images/DVIDS are already mirrored upstream, and the binned 16-bit linear targets (`~350–600 GiB`) fit easily on `/mnt/external`.
- **When you *do* write to `/mnt/dataz/scratch`, use rare, large sequential `.tar` streams (`≥ 100–250 GiB` per wake):**
  - Good fit: a **one-shot sequential archive** of historical checkpoints (`ssd-cleanup-20261202` or key released weights) if you want cold retention instead of deletion, or archiving hard-to-replace `raw.pixls.us` CC0 RAWs in a single pass.
  - Pack many small files into **uncompressed `.tar` shards** (`tar -cf` — JPEGs/safetensors are already incompressible) so ZFS writes big contiguous stripes with minimal inode/metadata amplification. One wake-up, ~15–20 min sequential write, then let the array stay asleep.
- **When reading personal ISO-100 RAWs from `/mnt/dataz/pictures/raw`:** scan and bin the curated subset in **one contiguous batch pass** straight onto `/mnt/external/corpus-v2/binned/` (1 spin-up total; zero repeated wakes during training).
- **Skip storing `raw` web copies on `/mnt/dataz` unless you specifically want a permanent mirror** (e.g., for fast sequential sharded reading later if you ever scale to a `> 10 TB` multi-million-image corpus). If you *ever* outgrow `/mnt/external` for binned `.npy` shards in the future, store **sequentially read WebDataset-style `.tar` shards** on `/mnt/dataz` and copy 1–2 shards at a time into an SSD ring buffer on `/mnt/external` (waking the array at most once per day).

---

## 3. Phase 1: Unlock Modern High-Resolution Commons QI (Highest ROI)

Before scraping any new website, pull the **`~123k` pending `≥ 20 MP` Commons QI photos already indexed** in `/mnt/external/qi/quality_images.sqlite3` (note `nafnet-warm` does not read this SQLite file during training):

1. **Priority queue ordering (replace smallest-first!):**
   - **Tier 1:** `65` pending lossless TIFFs + `34,614` pending **`≥ 36 MP`** photos (author-stratified round-robin so prolific photographers don't dominate early pulls).
   - **Tier 2:** Remaining pending **`20–36 MP` from `2018–2026`** (`~60k–70k` photos, author-stratified).
   - **Tier 3:** Older `20–36 MP` (`2014–2017`) and selective `12–20 MP` **only** when matching underrepresented genres/regions (Asia, portraits, night, indoor, meshes).
   - **Drop `< 12 MP`** from the new `corpus-v2` training manifest (eliminating the `20,256` legacy `< 8 MP` files and `34,884` `8–12 MP` files — or keep only top-scoring `10–12 MP` files from rare regions/genres).

2. **Strict commercial-safe license filter:**
   The pending `≥ 20 MP` tail contains non-standard licenses (`FAL` 403, `GFDL 1.2` 299, etc.). Strictly enforce `free_license()` from [prepare.py](../src/demosaic/prepare.py):
   - **Admit:** `CC0`, `Public domain`, `CC BY 1.0–4.0`, `CC BY-SA 1.0–4.0` (including ported variants like `CC BY-SA 3.0 de/at` — `> 121k` of the `123k` pending `≥ 20 MP` files qualify!).
   - **Exclude:** `NC`, `ND`, `GFDL`-only, `FAL`, unknown/missing licenses.

3. **Adaptive linear binning by source resolution:**
   Interpret the embedded ICC profile before linear area averaging. Use ImageCms for 8-bit RGB and a 16-bit-capable profile transform for RGB16 TIFFs. Store binned results in linear RGB16.

   | Original resolution | Bin factor | Samples averaged / px | Ideal independent-noise bit gain | Typical binned size (3:2) |
   | --- | :---: | :---: | :---: | --- |
   | `≥ 36 MP` *(e.g. 42–100 MP)* | **`8×8`** *(or `6×6` for 36–42 MP)* | 64 | **+3.0 bits** | `1024 × 683` (`~4.0 MiB`) |
   | `20–36 MP` *(e.g. 24–33 MP)* | **`6×6`** | 36 | **+2.6 bits** | `1000 × 667` (`~3.8 MiB`) |
   | `12–20 MP` *(e.g. 16 MP)* | **`4×4`** | 16 | **+2.0 bits** | `1200 × 800` (`~5.5 MiB`) |

   *Minimum post-binning short side:* keep `≥ 512 px` (so even `320×320` late-stage random crops + rotations/homographies have ample room without border padding or stretching that undoes binning). An `8×8` area average reduces the standard deviation of independent, equal-variance pixel noise by a factor of **8** (about **18 dB**). It can attenuate zippering, fine lateral CA and block boundaries. Correlation reduces the noise benefit, and clipping and wide halos can survive binning.

4. **Polite Wikimedia rate & wall-time estimate:**
   Use the Pupphoto shared pacer at **at most 0.5 starts/s with three workers**. A queue of 91,750 new originals needs at least **51 hours** just to start the requests. Throughput, server backoff, retries, staging space and CPU preparation extend this lower bound. Read separate fetch and preparation counters before estimating completion.

---

## 4. Phase 2: Automated Per-Image Quality & Artifact Gates

Never trust a community "Quality Image" tag alone. Every candidate image (Commons QI, non-QI Commons, Open Images, DVIDS, PD12M) passes **6 deterministic CPU-only checks** recorded as continuous scores in SQLite (allowing threshold tuning without re-downloading):

| # | Gate | Cheap CPU measurement (pre-binning unless noted) | Suggested hard reject (calibrate on 200-image audit) | What it catches |
| :---: | --- | --- | --- | --- |
| 1 | **EXIF & compression** | `ISOSpeedRatings`, `DateTimeOriginal`, `Software`, `byte_size / (w · h)` (`bpp`), JPEG quantization table mean | `ISO > 800` *(or `> 400` on `< 20 MP` / small sensor)*; `bpp < 0.20` for JPEG; `Software` matching `Topaz`, `Gigapixel`, `Photo AI`, `Waifu2x`, `Real-ESRGAN`, `Upscayl`, `Super Resolution`, `Luminar AI` | High-ISO gritty JPEGs, crushed low-QF JPEGs, AI-upscaled/hallucinated textures |
| 2 | **Flat-patch noise floor** | Tile into `64×64` blocks; take lowest-gradient 10% non-clipped blocks; compute diagonal Haar wavelet MAD (`σ_noise`) separately on luma `Y` and chroma `Cb/Cr` (in linear & sRGB) | `σ_Y` or `σ_chroma` above top ~10–15% tail *(e.g. `> 0.012` sRGB pre-binning)* | Gritty overcast water/sky/shadow noise like the `2007×1505` gull |
| 3 | **Lateral & purple-fringe CA** | Detect strong near-achromatic high-contrast step edges (`ΔL > 0.35`); measure (a) median `|x_R - x_G|` and `|x_B - x_G|` sub-pixel midpoint offset, and (b) excess chroma (`max(R,B) - G`) in a `±3 px` band around edges | Median offset `> 0.8–1.0 px` pre-binning (or `> 0.20 px` post-binning), or heavy purple/green fringe area fraction | Purple/green fringes on shells, branches against bright sky, metal rails |
| 4 | **Over-sharpening halos** | Along the same step edges, measure normalized bright/dark overshoot `(peak - plateau) / ΔL` (`±4 px` band) | Median overshoot `> 6–8%` *(or p90 `> 15%`)* | Heavy Lightroom unsharp-mask / Clarity halos that pollute target edge profiles |
| 5 | **Post-binning sharpness floor** | On the **binned** linear image, measure 90th-percentile local Tenengrad / Laplacian energy inside in-focus non-clipped `64×64` patches | Bottom ~5–10% tail (no crisp high-frequency content anywhere) | Missed focus, heavy motion blur, soft bridge-camera lenses, upscaled low-res scans |
| 6 | **Color, clipping & photo check** | Validate ICC profile; reject near-grayscale (`p95(chroma) < ε`), severely clipped (`> 15%` saturated or `> 30%` crushed black), bordered/framed/watermarked scans, and synthetic flat-color vector graphics | Reject monochrome, heavy borders/text frames, flat histograms | Drawings, screenshots, museum documents, heavily clipped snapshots |

**Mandatory human spot-check before freezing `corpus-v2`:** Export contact sheets of **50 accepted, 50 borderline, and 50 rejected** images with their 6 numeric scores and visually inspect at native 100% crop scale to verify thresholds do not silently reject dark night scenes, intentional shallow-DOF portraits (gate #5 uses the *top* 10% sharpest patches for this exact reason!), or textured misty landscapes.

*(Combine hard rejection of the worst tail with **soft quality weights** `q_i ∈ [0.25, 1.0]` in the sampler so ultra-clean ISO-100 `8×8`-binned photos and true RAWs are sampled more often than borderline ISO-400 JPEGs.)*

---

## 5. Phase 3: Rebalancing Photographer, Geographic, and Genre Skew

More images of the *same* 5 European churches don't generalize as well as half as many truly diverse scenes.

### 5.1 Author damping (immediate win, zero downloads needed)
Weight each training image by inverse author count with damping exponent `α ∈ [0.65, 0.75]` and a hard per-author ceiling (e.g. `≤ 0.5%` of total sampling probability):

$$w_{\text{author}}(i) \propto \frac{1}{\max(n_{\text{author}(i)}, 1)^{\alpha}}$$

Effect on `manifest4.jsonl` (`α = 0.7`):
- `Diego Delso` (`3,657` photos) drops from **`4.03%`** share to **`0.176%`**.
- The top 10 authors drop from **`25.2%`** combined share to **`1.503%`**, freeing >20% of every training epoch for the other `4,469` photographers' cameras, lenses, processing pipelines, and regions.

The author-only effective sample size falls from 90,778 to **12,793** at α = 0.7. Measure both coverage and effective sample size again after quality and cluster weighting.

*(Important: apply the same damping during **download prioritization** so every 10k downloaded images maximizes photographer diversity.)*

### 5.2 Semantic & geographic cluster rebalancing
Run a lightweight embedding pass (e.g. `SigLIP` or `OpenCLIP` ViT-B/16 on thumbnails — fast on CPU across 6 cores, or ~10 min on GPU between training checkpoints) plus EXIF GPS coordinates & Commons category keywords:
- Cluster into `K = 256–512` k-means semantic clusters and compute inverse-cluster-density weights `w_cluster(i) ∝ 1 / count(c_i)^0.5` (clipped to `[0.25, 4.0]` so noisy outlier clusters don't dominate).
- Explicit **upweight targets** (genres currently starved in QI):
  - Human portraits, candid people, diverse skin tones, hair strands, eyelashes, textiles/knits
  - East / South / Southeast Asian urban & rural scenes (CJK/Hangul/Devanagari/Thai signage, overhead utility wires, dense balconies, neon/LED night markets, transit)
  - Indoor tungsten / fluorescent / mixed-LED environments
  - Night photography, backlit silhouettes, emissive specular light sources
  - Fine repetitive structures (chain-link fences, window screens, woven fabrics, bridge cables, louvered façades)
  - Food, foliage macro, fur/feathers in shadow
- Explicit **downweight targets:** repetitive European stone façades/churches/interiors, parked cars, isolated birds on plain bokeh backgrounds.

Final per-image sampling probability:
$$P(i) \propto q_i \cdot w_{\text{author}}(i) \cdot w_{\text{cluster}}(i) \cdot w_{\text{source\_tier}}(i)$$
*(Log exact sampling weights and effective sample size `ESS = (Σ P_i)^2 / Σ P_i^2` in the frozen manifest receipt!)*

### 5.3 Targeted non-QI Wikimedia Commons categories
Beyond QI, crawl high-res (`≥ 16–20 MP`, `2016+`, `free_license()`) photos from Commons categories with far better regional and human diversity, feeding them through the exact same Phase-2 quality gates:
- **Featured Pictures** & **Valued Images** (generally high technical quality, broader subjects).
- **Wiki Loves Monuments / Wiki Loves Earth / Wiki Loves Folklore / Wiki Loves Food** specifically in **Japan, South Korea, Taiwan, China, Hong Kong, India, Indonesia, Thailand, Vietnam, Malaysia, Philippines, Singapore, Brazil, Mexico, and African countries**.
- **People & indoor/night lighting:** Commons categories for *Concerts*, *Theatre*, *Sports photography*, *Festival parades*, *Portraits* (public figures / CC-licensed stage & event photography), and *Night photography in Asia*.

---

## 6. Phase 4: Commercially-Free External Photo & True-RAW Sources

Per [PROMPT.md](../PROMPT.md), **every external image must be freely licensed including commercial use**.

### 6.1 Explicit license exclusions (DO NOT ingest)
- **FFHQ** has a noncommercial dataset license and mixed individual Flickr licenses. [Publisher license](https://github.com/NVlabs/ffhq-dataset#licenses)
- **RAISE**, **MIT-Adobe FiveK** and **PPR10K** have research or noncommercial image terms. [RAISE agreement](https://loki.disi.unitn.it/RAISE/data/RAISE_License.pdf) · [FiveK image licenses](https://data.csail.mit.edu/graphics/fivek/) · [PPR10K image agreement](https://github.com/csjliang/PPR10K#agreement)
- **Unsplash / Pexels / Pixabay** (custom platform licenses; forbid compiling competing datasets and restrict bulk automated scraping — not OSI/Creative Commons free licenses).
- **Generic LAION / DataComp web scrapes** (copyrighted).

### 6.2 Candidate sources requiring per-file rights evidence

| Priority | Source | License | Target volume (after gates) | Key corpus gap addressed | Practical ingestion note |
| :---: | --- | --- | ---: | --- | --- |
| **P0** | **Commons QI pending `≥ 20 MP`** *(already indexed)* | `CC0` / `PD` / `CC BY(-SA)` | `60k–90k` | Higher source resolution and stronger linear averaging. Residual noise and CA remain measurable. | Already in `quality_images.sqlite3`; download largest/newest/author-balanced first |
| **P1** | **Open Images V7 → original Flickr URLs** | Mostly `CC BY 2.0` *(verify per-row)* | `30k–60k` | **People, faces, skin tones, hair, clothing, Asian street scenes, CJK text, food, indoor, night, neon, wire fences** | **Fetch original full-res Flickr URLs (`≥ 12–20 MP`), NOT the 1024 px thumbnails.** Filter metadata by underrepresented Open Images class labels before downloading; discard dead/NC-relicensed URLs |
| **P1** | **U.S. Gov Public Domain archives (`DVIDS`, `NASA`, `NIH`, `Smithsonian CC0`, `LoC`)** | Public Domain / `CC0` | `15k–30k` | **Razor-sharp modern `24–45 MP` portraits & candid people** across diverse skin tones, fabrics, indoor/outdoor, and global sites | Especially `DVIDS` (modern Nikon Z9 / Sony a1 / Canon R3 originals). Parse credit/caption fields to skip any contractor/third-party copyright notices |
| **P1** | **`raw.pixls.us`** *(extend existing `raw-pixls-expansion-quarantine-v2`)* | Per-file **CC0** only | candidate estimate `~1,000–1,800` RAWs | **Hundreds of real cameras**, camera-native linear measurements with recorded sensor clipping and white balance | Demosaic-free **`4×4` (or `2×2` superpixel + `2×2` bin) true linear Bayer binning** preserves the camera white level and lowers variance. Keep floating-point values through white balance and color conversion. A saturated photosite has lost scene information. Fit sensor noise tails only on independent calibration frames with known exposure, black level and ISO. |
| **P1** | **Owner's ISO-100 personal RAWs** (`GFX 100S`, `GFX 50R`, `Q2`, `a7R II`) | Owner-granted ([PROMPT.md](../PROMPT.md)) | Curated subset | **Low-ISO camera-linear scenes with measured clipping and noise.** A `102 MP` GFX 100S ISO-100 RAW binned `4×4` = a **6.4 MP camera-linear low-noise estimate** | Read-only from `/mnt/dataz/pictures/raw` & `/home/dllu/pictures/raw`. Prefer landscape/architecture/urban over family portraits per `PROMPT.md`. **Strictly exclude all protected captures & their same-shoot siblings** (see §7) |
| **P2** | **Non-QI Commons categories** *(§5.3)* | `CC0` / `PD` / `CC BY(-SA)` | `15k–30k` | Asian countries (`Wiki Loves *`), concerts/stage portraits, night scenes, Featured Pictures | Require `≥ 16–20 MP`, pass full Phase-2 quality gates |
| **P2** | **`Spawning/PD12M`** (`s3://pd12m` / HF) | `CC0` / `PDM` (`CDLA-Permissive-2.0`) | `10k–25k` | High-res global public-domain photography with synthetic captions (for text-based genre filtering!) | Strictly filter captions & metadata to **modern color photography** — exclude paintings, woodcuts, archival film scans, and drawings |
| **P2** | **Procedural / rendered 16-bit linear HDR** | Self-generated | On-the-fly / `5k` scenes | Sub-pixel angled **wire meshes/fences**, sharp **CJK/Latin micro-text**, `2×–20×` unclipped emissive lights, thin high-contrast strands | Small mixing fraction (`2–5%`) — infinite SNR, exact zero CA, true unbounded float radiance for highlight boundary reconstruction |

### 6.3 Real measured camera & dark-tail upgrades
Even with `200k` binned photos, synthetic Poisson-Gaussian noise misses subtle real-sensor traits:
- **Negative read-noise outlier calibration:** Commit `d1761735` confirmed that `27 of 33` (nominal) and `25 of 25` (station-fit) dark specks on `DSCF3842` cab crops came from a tiny tail of strongly negative raw samples (`41–74` out of `51,200` pixels = **`0.08–0.14%`**). Measure empirical heavy-tail read-noise / cold-pixel rates on independent, exposure- and temperature-characterized dark calibration frames and inject realistic Student-t / mixture impulse tails during training (plus avoid blinding the network to negative values at the input stem).
- **Real paired and PixelShift pools.** Raw NIND publishes attribution/share-alike terms. Any later expansion must retain its scene-level separation from the nine measured camera tests and the five protected PixelShift scenes. [Raw NIND dataset and license](https://doi.org/10.14428/DVN/DEQCIM)

---

## 7. Phase 5: Leakage Prevention & Evaluation Integrity

1. **Protected real captures (NEVER admit into training — include all same-scene / same-burst / same-date-location siblings and JPEGs):**
   - `DSCF3879` / `DSCF3880` (and `DSCF3842` / `DSCF3883` / `DSCF3835`) — Ochanomizu train/platform & fine green cab mesh (`configs/gfx-qualitative-20231231.json`, `configs/gfx-green-mesh-20231231.json`).
   - `DSCF3689` — Union Pacific celebration plaque (`configs/fixed-qualitative.json`).
   - `DSCF5964` — Guangzhou IFC tower & helipad (`configs/fixed-qualitative.json`).
   - All `9` measured camera test scenes (`2pilesofplates`, `7D-1`, `D60-2`, `LucieB_3apples`, `LucieB_Coulicoco`, `LucieB_bedroom_tapestry`, `LucieB_stick_figurine`, `LucieB_top_of_Expedit`, `MuseeL-CopteArch-C500D`) and all `5` PixelShift test scene IDs (`5, 10, 13, 49, 98`).
2. **Exact + perceptual deduplication against validation:**
   - Read the IDs from `full/result.json` and `confirm-snr-plan.json` using the hashes in `docs/results/v11-backbone-gate0/source-splits.json`. The latter contains counts and source bindings.
   - **Cross-source perceptual hash (`pHash` / `dHash`, Hamming distance `≤ 6`)** across every newly ingested photo against the entire `427 + 512` val/test pools (catches Flickr photos cross-uploaded to Wikimedia Commons or re-encoded at a different JPEG quality!).
   - Keep `split_for()` **author-grouped** or **burst-grouped** where feasible for new sources so near-duplicate burst shots cannot straddle train/val.
3. **Never alter the frozen canonical validation sets:**
   Keep the `427`-photo, `512`-photo repeat-SNR, `9`-camera, and `5`-PixelShift benchmarks **bit-identical** so `docs/performance-history.md` comparisons stay apples-to-apples.
4. **Optional *separate* secondary diagnostic panel (`diverse-eval-v1`, ~100–200 held-out high-res photos):**
   Hold out a small stratified benchmark of *only* `8×8`-binned `≥ 36 MP` / true-RAW scenes across **portraits (skin/hair/eyes), Asian urban/CJK text/neon, night HDR lights, fabrics, and fine meshes** — used strictly *alongside* (never replacing) the canonical 427-photo panel to verify the corpus upgrade fixes real-world failure modes!

---

## 8. Phase 6: Seamless Concurrent Execution & Training Hand-Off

### 8.1 Resource rules (while `nafnet-warm` trains on GPU)
- **GPU:** Hands off! Keep `training.lock` 100% free for `nafnet-warm` (`95%` util). Run all download, EXIF parsing, quality gates, pHash dedup, and linear binning on **CPU only**.
- **CPU / I/O / RAM:** Use **`nice -n 19 ionice -c 3`**, cap workers to **4–6 CPU threads** (out of 20 cores; current load `~4.5`), and stream images in row bands (as [prepare.py](../src/demosaic/prepare.py) already does) so resident RAM stays `< 8 GiB`.
- **Isolated output root:** Write all new artifacts strictly under `/mnt/external/corpus-v2/` (never edit `manifest4.jsonl` or any of the 9 active `manifest4` directories!).

### 8.2 Suggested staged target for `corpus-v2` (`~150k–200k` clean, balanced, high-bit-depth sources)

| Pool | Est. count | Binning | Target sample mix inside `photo` batches |
| --- | ---: | :---: | ---: |
| Clean retained `manifest4` (`≥ 12 MP`, passes gates, author-damped) | `~30k` | `4×` | `12%` |
| Newly fetched Commons QI (`≥ 20 MP`, passes gates, author-damped) | `~75k` | `6× / 8×` | `35%` |
| Targeted non-QI Commons (Asia, concerts/portraits, night, FP) | `~20k` | `4×–8×` | `10%` |
| Open Images V7 full-res Flickr originals (`CC BY 2.0`, people/Asia/indoor/night/text/mesh) | `~40k` | `4×–6×` | `20%` |
| U.S. Gov PD portraits (`DVIDS` / `NASA` / `NIH` / `Smithsonian`) | `~20k` | `6×–8×` | `10%` |
| Camera-linear float targets from sensor RAWs (`raw.pixls.us` + owner's non-protected ISO-100 RAWs) | `~3k–8k` | `4×` superpixel | **`10%`** *(proposed, subject to native-bank size and a matched training study)* |
| Procedural linear HDR (meshes, micro-text, `2×–20×` lights) | on-the-fly | native | `3%` |

*Total estimated hot SSD footprint on `/mnt/external/corpus-v2/binned`: **`~450–650 GiB` uncompressed uint16 `.npy`** (or **`~280–400 GiB`** zstd-compressed).*

### 8.3 Clean hand-off to `nafnet-warm` (zero lost steps)
1. Let `nafnet-warm` keep training smoothly on `manifest4.jsonl` while `corpus-v2` builds over the first `2–4` days.
2. Freeze `/mnt/external/corpus-v2/manifest.jsonl` + per-source SHA-256 + attribution CSV + sampling-weight receipt + contact-sheet audit report.
3. Fork a clean Stage-1B continuation (e.g. `nafnet-warm-corpus-v2`) initialized from the latest `nafnet-warm` checkpoint (carrying EMA + optional LR reset/WSD continuation), pointing at `corpus-v2/manifest.jsonl` with:
   - Weighted sampling (`q_i · w_author · w_cluster · w_tier`) logged reproducibly by seed.
   - Optional short matched A/B check (e.g. `4k–10k` updates on `manifest4` vs `corpus-v2` from the exact same parent checkpoint) on **both** the canonical 427-photo panel and `diverse-eval-v1` (plus real Ochanomizu cab/platform, plaque, and IFC +4 EV) to prove cleanly that the new corpus improves real quality without regressing canonical metrics.
4. Keep `manifest4.jsonl` and its 9 directories intact until the final validation receipts and `corpus-v2` promotion check are complete.

### 8.4 Parallel timeline during the 18-day window
- **Day 0 (today):** Run read-only reference audit of `/mnt/external/demosaic`; safely reclaim audited historical payloads (159.2 GiB verified on December 7) under `ionice -c 3`; start `Tier 1` (`≥ 36 MP` + TIFFs) priority QI stream-binning.
- **Days 1–3:** Finish `Tier 1 + Tier 2` (`≥ 20 MP`, `2018+`) Commons QI ingestion with Phase-2 CPU quality gates; calibrate thresholds via 150-image visual review (reviewable over Tailscale SSH).
- **Days 3–6 (planning estimate):** Audit and admit `raw.pixls.us` and non-protected low-ISO personal RAWs, together with regional Commons collections and Commons-hosted DVIDS photographs.
- **Day 6–7:** Run `pHash` val-dedup + author/semantic clustering weights; freeze `corpus-v2/manifest.jsonl`; make the frozen dataset available for a separately scheduled Stage-1B comparison. A change to the sensor-noise model would require independent calibration data.

---

## 9. Quick Do / Do-Not Checklist for Implementation
- [ ] **DO** audit every reference/symlink across `configs/`, `.cache/`, and `lsof` before removing anything from `/mnt/external/demosaic`.
- [ ] **DO** keep all **9** `manifest4.jsonl` folders (including the 4 `*-quarantine` folders), `workspace-cache`, `references`, `models`, and `raw-pixls-expansion-quarantine-v2` untouched during live training.
- [ ] **DO** verify licenses strictly (`CC0`, `PD`, `CC BY`, `CC BY-SA` only) and persist full attribution/URL/SHA-1 records in SQLite even if raw JPEGs are offloaded/pruned after binning.
- [ ] **DO** throttle all background prep with `nice -n 19 ionice -c 3` and `≤ 6` CPU workers, zero GPU usage.
- [ ] **DO** run `pHash` deduplication against all `427 + 512` validation photos and exclude all protected qualitative captures (`DSCF3879/3880`, `DSCF3842/3883/3835`, `DSCF3689`, `DSCF5964`) and siblings.
- [ ] **DO NOT** edit `manifest4.jsonl` in place (breaks `recipe.json` SHA-256 verification on live resume).
- [ ] **DO NOT** blindly `rm -rf /mnt/external/demosaic/ssd-cleanup-20261202` (checkout `.cache/` symlinks point into `files/`).
- [ ] **DO NOT** ingest non-commercial datasets (`FFHQ`, `RAISE`, `FiveK`), or modify/move/delete *any* pre-existing data anywhere on `/mnt/dataz` (everything on `/mnt/dataz` is important, not just `pictures/`) or `/home/dllu/pictures`. Only write new files into `/mnt/dataz/scratch` if `/mnt/external` genuinely needs cold offload.
- [ ] **DO NOT** trickle-write, host SQLite/checkpoints, or run random-access training dataloaders on `/mnt/dataz` — keep `/mnt/dataz` asleep except for rare, large sequential `.tar` offloads or a single contiguous read pass of personal RAWs (§2.4).
