# NAFNet continuation on corpus-v2

Both stages finished on the local GB10 on December 19. [Stage 1B](results/native-nafnet-warm-corpus-v2-240000/report.md) overtook Quality on ordinary photos, reaching 37.524 versus 37.445 dB. [Stage 2](results/native-nafnet-corpus-v2-optics-024000/report.md) preserves the blind scores and sharpens the calibrated plaque at the cost of ringing. Both endpoints have all three numerical panels and a native review. [Follow-up training and speed tests](nafnet-detail.md)

| Stage | Data, updates and optimizer |
| --- | --- |
| 1B | Initialize every layer and the EMA from the final 80k export. Start a fresh AdamW on 120,000 updates at 256² and 120,000 at 320² for the photo crops, effective batch 32. Warm up for 1,000 steps to 0.0001, hold through 180,000, then decay to 0.000005 at 240,000. This adds 7.68 million examples. |
| 2 | Start from the final 1B EMA. Fit the optical readout in the same NAFNet on 24,000 updates of 16 observations. Each pair shares detector codes, with distinct soft and sharpened targets. Train on Gaussian and circular-pupil PSFs, uncertain radial red/blue offsets and photographed boundaries. The Stage-1B trunk stays frozen to preserve its blind prediction. |

Stage 1B uses the frozen release's weighted photo sampler. The parent's domain mix supplies 75% photo, 15% paired camera, 5% camera-native, 3% PixelShift and 2% exact flat or sloping synthetic exposures. A pooled residual loss on the exact flat targets addresses low-frequency sky artifacts. The measured camera banks retain their original signed detector observations. The optical readout uses local image differences, calibrated blur widths and lens offsets. Its zero-prior path preserves the blind result. [Training configuration](../configs/nafnet-continuation.json)

## Earlier forecast and measured outcome

The final 0.079 dB lead is measured on 427 photos. The forecasts below used earlier weights.

The 80k EMA averages 36.923 dB against Quality’s 37.445 dB on the five ordinary-noise conditions across 427 photos. The additional 240k updates give the model two doublings to close 0.522 dB, or 0.261 dB per doubling. Fitting PSNR against log₂(total updates) at 2k, 10k and 80k and projecting from the measured 80k score gives 37.618 dB, a 0.173 dB lead. The 427-photo panel has no point between 10k and 80k. [Trend and checkpoint hashes](results/native-nafnet-warm-080000/stage1b-trend.json) · [Forecast chart](results/native-nafnet-warm-080000/stage1b-trend.png)

The 16-photo panel measured the same five conditions every 2k updates. Its whole-run fit projects 0.060 dB above its own Quality reference. Fitting only 40k–80k projects 0.324 dB below it. A forecast made at 40k from the preceding measurements overshot the observed 80k score by 0.244 dB. The corpus and learning-rate restart could change that pace. At Stage 1B +120k (200k total), 37.412 dB on the 16-photo panel would put it on a constant log-linear path from 80k to Quality’s 37.604 dB at the endpoint.

Through 80k, PSNR gains coexisted with a roughly 4.02 px calibrated plaque-star transition, versus 4.13 px for geometrically corrected Quality. Both directions of the fine cab mesh also gained contrast. At nominal ISO 6400 the 80k left crop retained 21% and 26% of the independent ISO 100 reference contrast, versus 6% and 8% for Quality. Many crossings still disappear. The cab replays during continuation and the endpoint star profiles test whether the new training recipe preserves these advantages. [80k native review](results/native-nafnet-warm-080000/report.md#native-comparisons) · [Quality plaque comparison](comparisons/unified-frame/shared-decoder.md#training-the-decoder-on-circular-pupil-images)

## DSCF3842 shadow specks

The handoff replayed both fine-green-mesh regions with the 80k parent at nominal ISO 6400 and the station fit. At the registered +4 EV it counted connected dark marks using the earlier 35-code green-channel threshold. It verified the original linear crops, then rerendered copies with unusually negative same-phase samples replaced by their local medians. Quality, both camera JPEGs and the independent ISO 100 view provide comparison. [Earlier native diagnosis and thresholds](comparisons/unified-frame/native-bakeoff-triage.md#ochanomizu-specks-and-mesh-crossings)

All four unmodified parent crops exceeded Quality’s zero specks. The 80k EMA had 10 left and 15 right at nominal ISO and 11 left and 14 right with the station fit. All four diagnostic copies scored zero. [Originals and diagnostic copies](results/native-nafnet-warm-080000/shadow-specks/cab-specks.png) · [Decision receipt](results/native-nafnet-warm-080000/shadow-specks/training-decision.json)

A separate matched test on synthetic dark flats found a median local green drop of 90.9 DN16 around the injected sites with NAFNet and 4.8 DN16 with Quality. [80k dark-flat baseline](results/native-nafnet-warm-080000/report.md#sensitivity-to-negative-sensor-samples)

The [weight and activation trace](results/nafnet-speck-paths/report.md) explains why extreme negatives survive. At measured green sites the signed observation goes directly into the output. Below Quality’s square-root endpoint, the learned correction cancels 64% of the direct drop at 80k and 75% at +20k on the nominal cab patches. Crossing the two checkpoints’ features and output filters places the improvement upstream of the last convolution. The input changes tested there are diagnostics only.

The continuation enabled a negative read-noise tail on synthetic dark, noisy detector sites before quantization. The independent paired **training** bank supplied the rate (3.56 per 100,000 eligible sites) and empirical amplitudes. Stage 2 shares the tail draw across its two optical views. The training recipe binds the 80k decision, audit, model and calibration hashes. The protected cab frames and capture siblings stay out of the sampler. [Independent calibration](results/unified-native-sensor-v10/training-tail-calibration.json)

At 1B 20k, 120k and 240k, and at the optical endpoint, the queue repeated the original-versus-edited diagnostic and recorded the original counts beside the 80k counts. Native review also checked for lost crossings, chroma errors and splotches. The cab can show whether the symptoms improve during continuation. Isolating the augmentation's contribution would require a matched training control.

The measured nominal and station-profile speck counts fell from 25 / 25 at 80k to 17 / 23 at +20k, [2 / 9 at +120k](results/native-nafnet-warm-corpus-v2-120000/shadow-specks/vs-80k.json), 1 / 6 at +240k and 1 / 4 after the optical stage. In the [120k board](results/native-nafnet-warm-corpus-v2-120000/shadow-specks/cab-specks.png), the isolated black points are less obvious than at [20k](results/native-nafnet-warm-corpus-v2-020000/shadow-specks/cab-specks.png) and [80k before continuation](results/native-nafnet-warm-080000/shadow-specks/cab-specks.png). Both station-fit regions still have colored points. The right diagonal remains easier to follow than the left, and the openings are much less distinct than in the independent ISO 100 capture.

## Original operation and evaluation

The continuation and review services completed their work. [Detail training](nafnet-detail.md#operation) uses a separate queue. The original snapshot revision is in `.cache/unified-v11/continuation/source/REVISION`. Optimizer saves covered the raw and EMA weights, AdamW state, update, accumulated training time and recipe.

Both endpoint reports contain the 427-photo, known-camera and unseen-camera panels, optical and repeat-noise controls, flat fields and native reviews. [Stage 1B](results/native-nafnet-warm-corpus-v2-240000/report.md) · [Stage 2](results/native-nafnet-corpus-v2-optics-024000/report.md) · [Six-model gallery](comparisons/unified-stage2/README.md) · [Fixed replay protocol](fixed-qualitative.md) · [Performance history](performance-history.md) · [Storage retirement](storage.md#december-7-continuation-headroom)
