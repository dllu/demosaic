# Storage maintenance

## December 7 continuation headroom

Retiring **471,748,947,968 allocated bytes (439.4 GiB)** of pre-Quality model predictions and redundant display exports left **1.120 TB free** on the external SSD at verification. The filter used original file modification times before midnight November 18 Pacific. The released Quality EMA completed later that morning. Most savings came from the archived experiment trees, November 7 quality studies and the V104/V112 evaluations. The 139 GB Native Corpus 100k run postdates the cutoff. Old checkpoint payloads with dependencies or uncertain roles were retained.

The ledger covers 223,673 distinct payloads, all 299,566 physical paths and 175,876 direct symlinks. Older reports and rendered comparison boards still record the outcomes. Replaying an analysis directly from a retired prediction cache requires regenerating that cache. All 95,336 source paths in the original manifest resolved after deletion, its digest matched, and the canonical input paths and fixed photographic source hashes passed verification. [Retirement receipt](results/nafnet-continuation-storage/receipt.json) · [Per-file SHA256 and alias ledger](results/nafnet-continuation-storage/retired-files.jsonl.gz) · [80k-to-corpus-v2 handoff](nafnet-continuation.md)

## December 7 pre-Quality evaluation cleanup

The corpus-v2 build reclaimed **159.2 GiB** of allocated SSD blocks. The first pass removed 153 redundant display TIFFs (87.2 GiB) and archived 88 linear renders (50.2 GiB) and seven older checkpoint payloads (3.1 GiB), including V84. A second pass moved V101, V104, V112, V119, V121 and V143 (2.9 GiB). Two further SSD copies of retired weights, including V84, matched the archive byte for byte (1.0 GiB). Four named V84/V101/V102/V104 evaluation directories outside the main evaluation tree contained another 26 full-frame TIFFs (14.8 GiB). One shared frame also had links outside these runs and stayed in place. All 319 historical paths for archived payloads resolve to checksum-verified cold copies under `/mnt/dataz/scratch/demosaic-pre-quality-20261207`. V120 is the current Quality parent and stays on the SSD alongside the V43 and V102 reference copies. [Evaluation and early-weight receipt](results/corpus-v2-20261207/storage.json) · [Six named model groups](results/corpus-v2-20261207/storage-models.json) · [Duplicate payloads](results/corpus-v2-20261207/storage-duplicates.json) · [Named evaluation renders](results/corpus-v2-20261207/storage-named-fullframes.json) · [Corpus build](corpus-v2.md)

## December 4 external checkpoint retirement

The external project occupied **2.720 TiB** before pruning. Retiring **466.5 GiB**
of checkpoints reduced it to **2.265 TiB** and increased free space on the
external SSD from **96.5 to 563.0 GiB**. The four released restoration weight
files together occupy 166.6 MiB. The shared DINOv3 encoder adds 188.7 MiB.
Most of this SSD holds data from training and comparisons.

| Allocated space under `/mnt/external/demosaic` | Before (GiB) | After (GiB) |
| --- | ---: | ---: |
| NumPy arrays, archives and compressed native outputs | 1,683.4 | 1,683.4 |
| Checkpoint and model file formats | 571.8 | 105.3 |
| TIFF and DNG images | 450.7 | 450.7 |
| Other photos and renders, including camera RAWs and PNGs | 26.2 | 26.2 |
| Manifests, logs, metrics and databases | 16.6 | 16.6 |
| Compiled inference engines | 7.7 | 7.7 |
| Remaining files and directory metadata, including PFM and RGB images | 29.2 | 29.2 |

The inventory counts allocated filesystem blocks once per inode. The table
groups files by format. For example, the Hugging Face encoder blob has a
hash for its filename and falls in the last row. The small audit directory
is excluded.

- **907.0 GiB of experiment and quality-study arrays** include saved model
  predictions, Bayer observations, feature maps, activations and full parameter
  gradients. Another **259.4 GiB** sits in evaluation, camera and other working
  directories, including archived floating-point full-frame outputs.
- **517.0 GiB of Commons arrays** include **166.3 GiB** for the frozen 44,732-photo
  bin4 bank and **236.6 GiB** across four quarantined intakes. Other prepared
  banks, intake work and image scales account for the balance.
- Of the **450.7 GiB of TIFF/DNG images**, historical evaluation directories
  hold **137.9 GiB**, the Native Corpus 100k run holds **128.7 GiB** of exports
  across settings and checkpoints, and the cold full-frame archive holds
  **49.0 GiB**.

The retirement covers closed training runs and their evaluation copies, CPU
and CUDA qualification runs, and superseded intermediate saves from the paired
50k scene study. Fast, Quality, Direct CA, Spectral CA, the pinned encoder,
both 50k scene endpoints and checkpoints used by active research were retained.
All 14 fixed qualitative inputs were verified at their local paths.

**Historical replay.** The scores and images for 42 entries in the PSNR chart
remain available. Rerunning those exact entries now requires obtaining the
recorded checkpoint SHA256 separately. The receipt lists the affected versions
and the ledger records each retired regular path, symlink, SHA256 and reason.
[Storage receipt and affected chart entries](results/checkpoint-retirement-20261204.json) ·
[Per-file retirement ledger (gzip JSON)](results/checkpoint-retirement-20261204-files.json.gz).

## Workstation cache layout

The December 2 cleanup reduced the checkout's internal SSD allocation from
**1.33 TiB to 58.7 GiB**. After verification, the internal SSD had **1.27 TiB
free** and the external SSD had **96.5 GiB free**. SHA-256 readback and path
checks cover all 331,254 relocated filenames.
[Cleanup receipt and archive inventory hashes](results/storage-maintenance-20261202.json).

On the training workstation, `runs/` and `checkpoints/` write to
`/mnt/external/demosaic/workspace-cache/`. Source `scripts/env.sh` to put
package downloads, Hugging Face models, PyTorch and CUDA compiler caches,
published inference weights, TensorRT plans and temporary files on the same
SSD. The script follows the checkout's `.cache/tool-cache` directory link.
Checkouts without that link use their own `.cache`.

Give new experiments an output under `runs/`. For a controller that requires
a fresh `.cache/experiments/<label>`, create its external directory and link
it **before** generating a plan that records resolved paths. For example,
with `label` set to the new run's name, use these commands from the checkout.

```bash
mkdir "runs/${label:?set a new run label}"
ln -sT "$(realpath "runs/$label")" ".cache/experiments/$label"
```

Retained historical arrays, checkpoints and renders are readable at their original
filenames through links into the workstation owner's archive at
`/mnt/external/demosaic/ssd-cleanup-20261202/files/`.
The tree below `files/` mirrors paths relative to the checkout's `.cache/`.
Mount the external SSD before using those links. Archived payloads are
read-only and identical files may share an inode and modification time. Copy
a payload to a writable run directory before modifying it. Historical checks
that compare resolved physical names can use the relocation inventory to
identify the original location. Both standing fence caches and the fixed
qualitative sources, including the Guangzhou RAF, JPEG and sidecar, stay
on the internal SSD.

## November 2026 cleanups

The follow-up 2026-11-08 cleanup consolidated **133.724 GiB** of byte-identical
archives: **133.589 GiB externally** and **0.135 GiB locally**. All 42,761
original artifact paths survive in 11,829 read-only shared groups. It also
removed seven inactive generated test/compiler directories (170,074,112 bytes)
and the package download cache. The package tool reported 5.3 GiB of logical
files, but most already shared storage with installed packages; that is not
5.3 GiB of additional disk savings. The installed environment still imports.

The cleanup offloaded **93.092 GiB** of old full-resolution NumPy/TIFF render
evidence to `/mnt/external/demosaic/cold-full-frame-20261108-v1/`. These are 126
unique files with 127 original paths, now individual file symlinks. Every file
was checked by full SHA256, and NumPy/TIFF readers were checked through the
original paths. No directory, checkpoint, frozen source, receipt, native crop,
original photo or protected GFX cache was relocated. Existing receipt bytes
remain unchanged. A strict historical check that compares `Path.resolve()`
strings must account for the recorded relocation map; ordinary original-path
reads retain the same bytes, dimensions, data types and sampled pixels.
After verification, free space was **230.424 GiB locally** and
**151.874 GiB externally** (up from 137.299 /
111.377 GiB). Local project allocation is
451.088 GiB.
[Follow-up receipt, relocation map and operation journals](results/storage-maintenance-20261108-v2.json).

The earlier same-day local cleanup reclaimed **114.534 GiB**: **110.233 GiB** of
byte-identical historical artifacts and **4.301 GiB** of inactive generated
test/compiler caches. Project allocation fell from approximately 658 to 542.745 GiB;
local disk availability was 146.821 GiB after verification. `/mnt/external`
remained unchanged at 111.377 GiB available; no offload was needed.
[Verified receipt, original metadata and operation journals](results/storage-maintenance-20261108-v1.json).

The duplicate consolidation retained 30,293 paths in 5,892 groups, replacing 23,438
redundant path allocations. Most savings came from repeated manifests
(53.875 GiB), NumPy arrays/archives (49.426 GiB), and model snapshots (6.194 GiB).
All groups were rehashed after replacement, all aliases were checked again at
completion, and current V187/V193 checkpoint hashes, V193/V195 sealed bindings,
and all 103 neural source hashes still matched. The two protected GFX caches
remain local. The cleanup removed 34 stale generated cache directories containing
37,764 files; recent compiler/test caches were left in place.

Keep unique experiment evidence, active checkpoints and their dependencies,
frozen source, machine receipts and the protected photo caches. Historical artifacts can share storage
when their complete file bytes match. Removing old generated pytest fixtures
and compiler caches is also safe after confirming that no worker uses them.

`scripts/compact_historical_cache.py` plans and applies hard-link consolidation
inside explicitly selected repository `.cache` directories. It excludes symlinks,
files modified within two days, files under 64 KiB, and inodes with aliases
outside the selected inventory. It checks for active Python workers and open
candidate files. Sampled content only filters candidates; full SHA256 hashes
determine equality. Files with different modes or ownership remain separate.

`scripts/compact_project_archives.py` extends that unchanged engine to explicitly
selected project-owned `/mnt/external/demosaic` archives and additional image
and weight suffixes. It excludes the protected local GFX caches and original
photo locations. Its mandatory policy sidecar binds the adapter, original
engine, roots, suffixes and complete hashed plan. Use its `plan` and `apply`
commands with the same arguments shown below when consolidating external
archives; preserve the generated `.policy.json` beside the plan.

```bash
source scripts/env.sh
mkdir -p .cache/storage-review
uv run python scripts/compact_historical_cache.py plan \
  --root .cache/quality-20261102 \
  --root .cache/quality-20261103 \
  --output .cache/storage-review/plan.json.gz
# Inspect the plan and its expected_reclaimed_bytes before applying it.
uv run python scripts/compact_historical_cache.py apply \
  --plan .cache/storage-review/plan.json.gz \
  --journal .cache/storage-review/applied.jsonl \
  --output .cache/storage-review/result.json
```

Application checks identities against the plan, records durable intent, replaces
duplicate paths atomically, and rehashes every resulting group. All original
paths and file bytes survive. Shared files become read-only; aliases acquire
the anchor's modification time and inode, and link counts/ctime change. Original
metadata is retained in the plan. Copy a historical checkpoint or other artifact
to a new writable file before modifying it or resuming training. Do not edit
shared frozen source in place.

For future experiments, reuse immutable datasets, manifests and model snapshots
instead of copying them into every frozen work directory. Keep current training
outputs writable and separate. Budget disk space before recording full arrays;
retain native crops and sufficient scientific evidence without producing a
fresh copy of every historical comparison panel. Use `/mnt/external/demosaic`
for larger new outputs when it has adequate room, and keep the GFX RAF caches
local as required by `AGENTS.md`.

Moving an old directory behind a symlink can change resolved paths in sealed
plans. Prefer consolidation when it provides enough room; any future offload
needs an explicit relocation record and verification of the existing readers.
The full-frame offload above uses individual file links, leaves all directory
paths intact, and records every old/new file mapping. Current V200 publication
files and checkpoint/export hashes were verified unchanged; the selected old
full-frame paths were absent from the current review's plain JSON/Python
sources. Preserve those links when making backups, or follow them explicitly
when a backup must contain the full image payloads.
