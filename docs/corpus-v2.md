# Corpus-v2 build

The live Stage One trainer uses its original 90,778-photo training split, bound to manifest SHA256 `73bb83775dbd586037af779c4acf39319fd95ac5851bd4ef4c3facb1d3c73c63`. Corpus-v2 builds independently under `/mnt/external/corpus-v2`. The numerical and native-image performance of a learner trained on the replacement corpus is unmeasured. [Scaling proposal](corpus-improvement-and-scaling-plan-2026-12-07.md)

## Source selection

| Pool | Measured selection | Handling |
| --- | ---: | --- |
| Retained Commons QI | 35,620 previous training rows at ≥12 MP | Verify original SHA1 and size, rescreen the original. Reuse a bound bin4 target only when its hash and dimensions match. |
| New Commons QI | 91,750 queued originals, about 1.57 TiB before binning | Explicit free license and attribution, 12–120 MP, ≥512 px after a 4×, 6× or 8× linear bin. Prefer TIFFs and ≥36 MP photographs, then ≥20 MP with upload timestamps from 2018 onward. Shuffle authors within each round. |
| Additional Commons collections | Discovery in progress | Country-specific Folklore, Earth and Monuments collections, markets, textiles, night and transit. Several umbrella categories yielded no direct photographs. The crawler follows and records sampled subcategory branches for individual markets, stations and performances, under the same 15,000-candidate cap. DVIDS-backed files on Commons require an explicit public-domain record, a DVIDS credit and US military authorship. |
| Camera-native targets | 93 previously admitted CC0 and 22 previously admitted private RAWs selected for reprocessing | Retain phase-aligned float32 camera RGB, black/white levels, CFA, white balance, color matrix and sensor clipping. Keep private originals and previews local. |
| Additional public RAWs | Fresh catalog has 2,020 entries, including 1,874 explicitly CC0. Select one additional candidate per eligible make/model. | Preserve publisher SHA256 and license. Apply actual ISO, Bayer decode, clipping and visual/content checks. A downloaded RAW does not itself qualify for training. |

The archive's `image_timestamp` is the timestamp of the uploaded file revision. Capture age requires EXIF evidence. The 120 MP ceiling bounds the working set. The catalog also contains TIFFs with 8-bit channels. The preparer uses embedded ICC profiles, averages in linear light and keeps native 16-bit TIFF precision on the Q16 conversion path. Sample count alone cannot establish effective dynamic range.

The 250-source pilot revealed usable night scenes among the ISO-only rejects. In the subsequent 150-image visual audit, three rejected forest photographs retained distinct leaves and branches after binning. Even the flattest sampled regions contained real texture. Production now requires ISO above 800, original flat-patch noise above 0.012, and binned flat-patch noise above 0.006 for this hard exclusion. Both estimates use normalized sRGB. It retains ambiguous edge, sharpness and ISO flags as sampling penalties. All 42 production decisions affected by this revision went back through screening. The frozen source decisions and the four post-bin comparisons are preserved locally. [Visual review](results/corpus-v2-20261207/visual-review.json)

Of 50 technically accepted images in that stratified review, five were paintings, a stamp reproduction or night-vision imagery. The additional live Commons check caught all five and a Tokyo photograph with a pending license review. For every candidate that passes the pixel screen, the publication step checks current file identity, rights, attribution and subject categories. Rights changes and explicit signs of art reproduction, synthetic imagery and night-vision capture are withheld. The reviewed sample also contains legitimate studio product photography and a rotation study of a solid object. Center crops, Commons tags and estimated noise each have limited coverage.

The current **4,208-photo preview** spans 3,333 photographers and contains 3,036 QI files, 811 targeted regional files and 361 government photographs. It already includes 819 originals at ≥36 MP, compared with 366 in the entire historical training split. Its effective sample size is 3,500.5, and its largest photographer share is 0.093%. Every admitted array and the accompanying source-check export were verified. A seeded draw reproduced the same native 320×320 RGB16 patch. This is an interim snapshot while the full queue runs. [Reviewed snapshot receipt](results/corpus-v2-20261207/reviewed-preview-4208.json) · [Original corpus audit](results/corpus-v2-20261207/source-audit.json)

## Holds and sampler

The source-bound 427-photo and 512-photo lists both resolve to validation rows. The pixel screen covers all 4,558 historical validation and test photos plus four matched camera JPEGs. It compares pHash and dHash over eight orientations and withholds distances ≤6. Additional holds cover known title series, author/capture days and standing qualitative scenes. The CPU DINOv3 screen searches 10,287 historical anchors, including 10,092 held-out/reserved Commons records, 150 native sources and 45 protected captures. Finite screens can miss a changed viewpoint, crop or renamed burst. [Split bindings](results/v11-backbone-gate0/source-splits.json)

The freeze step removes near-duplicates within the admitted photo pool, fits spherical clusters to image embeddings, applies quality, photographer, cluster and source weights, then caps photographer probability at 0.5% where feasible. Each snapshot contains `manifest.jsonl`, `attribution.csv`, cluster centers, duplicate-family IDs and a receipt binding the files and effective sample size. On the original training manifest, author-only damping with α = 0.7 changes the combined top-ten share from **25.22% to 1.50%**, and the effective sample size from 90,778 to **12,793**. The final combined probabilities depend on the actual admitted population.

## Operation

From the repository root, the existing environment can read the queue and draw a reproducible patch from a named snapshot.

```bash
PYTHONPATH=src .venv/bin/python scripts/corpus_v2_queue.py status
PYTHONPATH=src .venv/bin/python scripts/corpus_v2_sampling.py /mnt/external/corpus-v2/reviewed-preview-20261207-b --position 0 --size 320
python3 scripts/monitor_corpus_v2.py
```

Pupphoto supplies the content-addressed resumable downloader, size and SHA1 checks, owner User-Agent and shared backoff. The acquisition DB is read-only. The new queue retains metadata, failures and per-image decisions after verified staged files are released. With a cap of 0.5 request starts/s, 91,750 transfers have a **51-hour lower bound**. Production workers share `demosaiccorpus.slice`, limited to 4.5 CPU cores and 8 GiB including filesystem cache. They use idle I/O priority, nice 19 and an empty CUDA device list. The two full-sensor RAW jobs share a decoder lock. Each publishes its own counters. `systemctl --user list-units 'demosaic-corpus-v2-*'` shows the workstation jobs.

The build scope is Wikimedia Commons and RAW, including the regional campaigns and Commons-hosted government photographs. Open Images publishes original URLs, size, MD5 and historical licenses. Its live author-page checks would require separate Flickr access. DVIDS direct search requires an issued key. The proposal's 150–200k total and provider volumes are estimates. Sensor saturation limits the information available in highlights. Measuring the dark-noise tail requires independent dark calibration frames. [Open Images metadata](https://storage.googleapis.com/openimages/web/download_v7.html) · [Flickr crawler rules](https://www.flickr.com/robots.txt) · [DVIDS API](https://api.dvidshub.net/docs/search_api) · [RAW sample criteria](https://raw.pixls.us/)

The durable status and transfer history are in `/mnt/external/corpus-v2/status.json` and `progress.jsonl`. Resume a specific isolated worker with `PYTHONPATH=src:scripts .venv/bin/python scripts/run_corpus_v2.py --only fetch`. The completion worker rechecks failed URLs once against current Wikimedia metadata. It publishes the release after collection searches, all transfers, both content screens and the source-bound visual audit finish. The release receipt binds the attribution table and manifest and records three reproducible native crop reads. Public CC0 and owner-private camera-linear targets have separate manifests and a separate visual review.
