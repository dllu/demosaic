# NAFNet continuation on corpus-v2

The local GB10 queue waits for the completed `nafnet-warm-080000` EMA and the corpus producer's `completion.json`. It checks the parent's recipe, step, embedded metadata and SHA256. It verifies the final release receipt, attribution, manifest, holdout list and sample replays. Both the parent training and corpus download have their own schedules. Quality is the photographic reference at **37.247 dB** across the seven conditions of the fixed 427-photo panel. The continuation's scores and native images are pending. [Quality evaluation](full-corpus-long100k.md) · [Corpus preparation and exclusions](corpus-v2.md)

| Stage | Data, updates and optimizer |
| --- | --- |
| 1B | Initialize every layer and the EMA from the final 80k export. Start a fresh AdamW on 120,000 updates at 256² and 120,000 at 320² for the photo crops, effective batch 32. Warm up for 1,000 steps to 0.0001, hold through 180,000, then decay to 0.000005 at 240,000. This adds 7.68 million examples. |
| 2 | Start from the final 1B EMA. Fit the optical readout in the same NAFNet on 24,000 updates of 16 observations. Each pair shares detector codes, with distinct soft and sharpened targets. Train on Gaussian and circular-pupil PSFs, uncertain radial red/blue offsets and photographed boundaries. The Stage-1B trunk stays frozen to preserve its blind prediction. |

Stage 1B uses the frozen release's weighted photo sampler. The parent's domain mix supplies 75% photo, 15% paired camera, 5% camera-native, 3% PixelShift and 2% exact flat or sloping synthetic exposures. A pooled residual loss on the exact flat targets addresses low-frequency sky artifacts. The measured camera banks retain their original signed detector observations. The optical readout uses local image differences, calibrated blur widths and lens offsets. Its zero-prior path preserves the blind result. [Training configuration](../configs/nafnet-continuation.json)

## DSCF3842 shadow specks

Before the first 1B update the queue renders both fine-green-mesh regions with the 80k parent at nominal ISO 6400 and the station fit. At the registered +4 EV it counts connected dark marks using the earlier 35-code green-channel threshold. It checks the original linear crops, then rerenders copies with unusually negative same-phase samples replaced by their local medians. Quality, both camera JPEGs and the independent ISO 100 view provide comparison. [Earlier native diagnosis and thresholds](comparisons/unified-frame/native-bakeoff-triage.md#ochanomizu-specks-and-mesh-crossings)

If any of the four unmodified parent crops exceeds Quality's speck count for that crop, the queue enables a negative read-noise tail on synthetic dark, noisy detector sites before quantization. The independent paired **training** bank supplied the rate (3.56 per 100,000 eligible sites) and empirical amplitudes. Stage 2 shares the tail draw across its two optical views. The training recipe binds the 80k decision, audit, model and calibration hashes. The protected cab frames and capture siblings stay out of the sampler. [Independent calibration](results/unified-native-sensor-v10/training-tail-calibration.json)

At 1B 20k, 120k and 240k, and at the optical endpoint, the queue repeats the original-versus-edited diagnostic and records the original counts beside the 80k counts. Native review also checks for lost crossings, chroma errors and splotches. The cab can show whether the symptoms improve during continuation. Isolating the augmentation's contribution would require a matched training control.

## Operation and evaluation

The two user services are enabled for logout and reboot recovery. The trainer shares the existing native GPU lock. The parent scheduler releases its queue lock after its own reviews. Each new stage has a separate external run directory, a replaceable optimizer save every 500 steps and persistent EMA snapshots. The first 250 updates at each 1B size provide measured throughput, with 200 timed updates after warmup of the execution kernels. The review thread uses those measurements to update the estimate against the owner's 18-day absence.

```bash
systemctl --user status demosaic-nafnet-{continuation,reviews}.service
cat .cache/unified-v11/continuation/status.json
journalctl --user -u demosaic-nafnet-continuation.service -n 20
```

The trainer runs from a snapshot of the committed source, recorded in `.cache/unified-v11/continuation/source/REVISION`. Its resume file binds raw and EMA weights, AdamW state, step, accumulated training time and recipe. Output for each new learner lives in `/mnt/external/demosaic/workspace-cache/runs/`. If the workstation reboots before the prerequisites arrive, the watcher requests a same-thread check of the upstream jobs.

At each completed endpoint the queue evaluates full427, known and unseen cameras, six-repeat sensor targets, flat nulls and optical targets. It renders the 37 registered native cases, both Ochanomizu fence scenes, the three IFC priors and tile-grid checks, the plaque star profiles and exact photo crops. Sourcewise paired differences against Quality and the actual parent, and all five ordinary-noise conditions, are in the endpoint report. Native viewing, chart registration and recommendation changes are reviewed in the original Codex conversation. The queue also requests that conversation on a failed review, a stalled learner or delayed prerequisites. [Fixed replay protocol](fixed-qualitative.md) · [Performance history](performance-history.md) · [Storage retirement](storage.md#december-7-continuation-headroom)
