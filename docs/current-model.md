# Current model choices

Reviewed November 29, 2026. **Use Corpus 100k EMA for general inference and quality development.**
The [Corpus 100k EMA](full-corpus-long100k.md#broader-evaluation) scores
37.24747 dB on the fixed photo benchmark, +0.20739 dB over V120.
For highlight editing, use `--linear-headroom auto`.
It gains 0.65 dB over V120 on two-stop exposure recovery, improving 415/427
photos. V120 retains a better gradient on the dahlia and scores 0.03046 dB
higher on unseen measured CFA. [Native comparison](v120-linear-headroom.md#choosing-a-model-for-highlight-editing)

For a noisy frame with faint fence wires or mottled flat shading, add `--scene-detail` to Corpus 100k. On the real cab it strengthens both right-hand diagonals. Platform sky detrended green RMS falls from 3.96 to 0.80 DN16. On 32 new synthetic meshes weak contrast rises from 0.56% to 27.04%, with 2.17 DN16 of residual wire amplitude error inside the planted gaps. On 32 underexposed photographs the mean moves −0.0012 dB. The full 102 MP cab takes 43.87 s including the optional stage. [Native captures, exact targets and timing](scene-detail.md)

For the ten-second 102 MP budget, native nine-block Corpus restores the full Bayer grid. At 50k it gains 2.391 dB over the binned export and trails full Corpus with scene detail by 1.111 dB on the 32 photographic windows. Fixed-photo and known/unseen measured-CFA scores are 36.398 and 54.113/53.828 dB. The plain 5k checkpoint took 8.98–9.37 s on eight fresh GFX100S exports. Flat shading reduces sky mottle and a tapered overlap suppresses tile boundaries. At 50k, residual grain suppression reduced faint-texture variance by 53% with a 1.06-point loss of signed contrast. The corrected 102 MP sheet reached 30.881 dB. Fine cab crossings remain weak. For repeating wires, the opt-in fit recovers 25.6% of signed weak contrast on 24 independent meshes, with more error in true gaps. [Wire recovery](native-corpus-mesh.md) · [50k scores, native crops and running-time coverage](native-corpus-100k.md#update-50000) · [Grain and faint detail](native-corpus-grain.md) · [Output precision and clipped inputs](native-output-precision.md)

Three packed-Bayer students process every sensor sample. The wider student reaches 30.704 dB on the same 427 photos and retains more noise and fewer cab crossings than Corpus. The strongest measured improvement to Corpus scene detail comes from CUDA screening. The optional two-step learned refiner worsens both true wire recovery and false continuation in gaps. [Training, measured exports and native boards](packed-unfolded-review.md)

For known ADC-only mosaics, Corpus 100k with `--adc-detail --shot 0 --read 0` leads these two models at 38.574 dB on the fixed ADC condition. V120 reaches 38.151 dB. Both gain on two independent 96-photo tests and recover more faint contrast. Mean photo chroma error increases slightly. [ADC results and native crops](adc-detail.md)

On heavily clipped tiles, omitting DINO can improve edited highlights.
With automatic TIFF headroom, the Corpus 100k dahlia improves from 27.70
to 29.06 dB. V120 reaches 29.59 dB. The optional rule accounts for the
camera's white balance. On 192 new photos, recovery gains 0.072 dB for V120
and 0.014 dB for Corpus, with both intervals spanning zero. The
fused CUDA inverse saves 2.03% of V120 forward time with identical RGB
on the standing frame. [Clipped-tile and camera-transfer review](clipped-context.md)

The [mean-redraw EMA](local-redraw-average.md#fixed-photo-comparison-with-corpus-100k)
is within 0.003 dB overall. It gains 0.01779 dB at ISO12800 and loses
0.08045 dB in highlights compared with Corpus 100k.
The [completed64-source scene review](whole-scene-context-development64.md)
finds small quiet-region gains and mixed detail/color costs; fine crossings
remain missing. The [completed camera panels](whole-scene-context-camera-review.md)
find a partial unseen-camera repair over local-only, still below V120.
Full427 photo evaluation is running.
The [completed full-corpus20k control](full-corpus-control20k-review.md) has
actually visited all90,778 photos. Faint mean recovers0.59370 dB from10k,
remaining0.02061 dB below V120; ordinary/shadow gains are small and three faint
materials have higher fine-band error. Both real fence families were viewed
without convincing new crossings. The original 100k trajectory's
[matched 20k review](full-corpus-long20k-native.md) improves faint
fine-band error on bark, fur, and wood while losing mean faint sRGB PSNR
against the short schedule.
The 20k control's [full427 benchmark](full-corpus-control20k-primary.md) is complete. The
[completed camera panels](full-corpus-control20k-camera-review.md) gain0.03285 dB
known and lose0.04067 unseen versus V120, with mostly channel-mean unseen costs.
The [complete ADC-color panel](full-corpus-control20k-color-review.md) exposes
worst raw mean bias765.7 DN16 versus V12055.5; physical corrections repair most
of it. These costs keep the completed control experimental.
[Research status](experiments.md).

The experimental binned preset `--fast-scene-detail` with cached TensorRT takes 8.23–8.53 s median from launch on three 102 MP GFX100S RAWs. Nine of twelve runs finished under ten seconds. Native cab diagonals are visible, but the rail can disappear and strong edges can show crosshatching. On 32 exact photo crops in one 102 MP frame it loses 3.50 dB against full scene detail. [Timings and native comparisons](fast-scene-102.md) · [Native-resolution retraining](native-corpus-100k.md)

For native-resolution neural throughput on the GB10, use cached FP16 TensorRT, 1152-pixel tiles, overlap 64, batch one, `--trt-fp16-encoder`, `--fused-vst` and `--trt-adaptive-preview`. With bounded tile staging the 102 MP platform restore takes 10.02 s warm for V120 and 10.06 s for Corpus. Fresh CLI restores take 10.88 and 10.96 s respectively. [Full-frame timing and pixel checks](gb10-tile-readback.md) It retains native context on broadly clipped batches. On the fixed panel both models lost about 0.011 dB overall and matched native-preview two-stop recovery. Some individual camera regions and fine material texture fare worse. Keep the 512-pixel standard encoder and native DINO for general detail. [Speed, gains and losses](gb10-adaptive-preview.md) · [Native-preview timings](gb10-malvar.md#full-frame-speed) · [Encoder precision](gb10-encoder-precision.md)

Keep all 28 DRUNet residual blocks. Removing the leading encoder candidate saved 0.23 s over 102 MP but moved two-stop highlight recovery in opposite directions on the fixed and varied-camera panels. [V120 depth study](v120-residual-depth.md)

For repeated V120 restores on the GB10, add `--tensorrt-cache .cache/tensorrt`
to the 512/64 FP16 command. The first compiled path saved 28.75% of the
eager FP16 tile loop. The [faster FP32 measurement projection](v120-tensorrt.md#faster-fp32-measurement-projection)
saved another 2.49%. The [fused FP32 input and output convolutions](drunet-output-speed.md) save a further 9.82% on the paired loop with identical RGB16 output. With fused Malvar interpolation the 512-pixel restore takes 16.33 s on DSCF3879. The fixed photo mean is 0.00010 dB below eager FP16 and all eight
standing native views are within one displayed code of eager.
[Setup, full-frame timing and quality](v120-tensorrt.md)

Including RAW input, checkpoint setup and both the linear and sRGB16 TIFFs, 1152-pixel exports took 18.18 s for V120 and 18.54 s for Corpus (medians of three). The shared writer preserved every stored channel in both TIFFs and the decoded linear DNG. [Measured export costs](gb10-export.md)

With standard encoder precision, the larger tiles took 13.96 s for V120 and 14.33 s for Corpus on the 102 MP platform frame. Use `--tile 1152 --overlap 64 --batch-size 1` with the compiled path for either checkpoint. The larger field of view improves two-stop recovery on two separate photo sets but costs some ISO100 detail. Sky remains smooth on the platform scene and several fine fence wires soften. The shared blend now needs 22.78 MiB of normalization memory at tile 512 or 51.25 MiB at tile 1152 on the 102 MP frame. [Timings, measured cameras and comparison crops](gb10-tile-geometry.md)

For V120 on the GB10, the [full-frame precision comparison](v120-guarded-precision.md)
measures 28.27 s with plain FP16 and 56.33 s with the optional highlight
guard versus 129.13 s for autotuned FP32. The guard cuts near-saturation
RGB16 RMS difference from 2.551 to 0.053 codes on the platform scene.
The fixed photo mean moves +0.00003 dB with plain FP16 and the unseen-camera
mean moves −0.00057 dB. The native dahlia comparison uses the bounded reference-white target.

For linear TIFFs that will be edited, V120's [highlight headroom option](v120-linear-headroom.md)
preserves camera predictions above 1. On the 427 overexposed photos, auto
raises two-stop exposure-recovery PSNR from 21.38 to 25.13 dB. Ordinary
ISO12800 loses 0.00026 dB on the FP16 replay. The reader must apply the
stored scale. Petal and fabric color improve while fine texture remains soft.
The DNG exporter supports the same scale and carries it into darktable edits.
[Exposure edits and native DNG comparisons](dng-headroom.md)

At 512 pixels Corpus 100k takes 16.30 s on the platform frame with fused Malvar interpolation and cached FP16 engines. [Matched timing](gb10-malvar.md#full-frame-speed)
Across 520 tiles, the [fused input and output convolutions](drunet-output-speed.md) cut the paired loop from 17.85 to 16.09 s. At two stops down the fixed highlight score is 25.77506 dB
with the compiled path and 25.77566 dB with eager FP16. Weak cab crossings
and soft petal texture persist. Choose 512-pixel tiles, 64-pixel overlap and
batch four for general detail. [512-pixel Corpus timing and native comparisons](v120-tensorrt.md#corpus-100k)

For a cast in a flat low-noise highlight, `--partial-clipping` estimates each partly clipped channel from the Bayer samples. In 128 additional ISO100 photos the mean gain was 0.164 dB for V120 and 0.134 dB for Corpus. A radio backdrop lost its cyan cast, but a camera backdrop turned slightly pink. Keep this edit optional. [Photo extremes, cameras and full-frame cost](partial-clipping.md)

For white subjects with a colored cast after pulling exposure down, add `--neutral-highlights --linear-headroom auto`. Corpus scores 26.54 dB on fixed two-stop recovery, V120 25.96 dB. The optional edit desaturates some blue skies. [Native comparisons, varied cameras and full-frame cost](neutral-highlights.md)

Earlier Corpus studies found that reducing overlap to 32 saved another 8.9%
in a paired tile loop, with larger seam and bright-light errors. The 102 MP
RMS difference rose to 11.50 DN16 against the matched 512/64 export.
Selective FP8 added chroma variation in quiet fields, and full-frame GPU
transport roughly doubled peak CUDA allocation for similar restore time.
[Overlap](corpus100k-overlap.md) · [Batch size](corpus100k-fp16-batch.md) ·
[Precision](corpus100k-fp16-throughput.md) · [CUDA transport](corpus100k-device-tiles.md)

A [crop study of weak-wire amplitude](detail-phase-pooling.md) on Local 50k finds a small paired-error advantage from pooling along the wire. Fine real cab crossings remain incomplete.

[Trained exterior scene gates](scene-detail-selector.md) recover
0.189 fine-response points above Local 50k on 32 held photos and
add 0.019 DN16 of exact-flat fine RMS. The earlier Bayer gate is
quieter at equal response, and replacing exterior scene features
with another photo changes little. Sharing the local encoder
cuts median three-setting crop forward time from 524 to 495 ms
with identical RGB in the audit.

The bounded blend trained with a direct detail objective gains 0.526
fine-response points over Local 50k on 40 faint recaptures with +0.030 DN16
exact-flat RMS. At equal response it lowers paired increment error by 0.131
DN16 versus the earlier whole-photo gate on those crops. The locked arm
exceeds its calibration increment limit on transfer. Native GFX sky pixels
are identical to Local 50k and the fine cab mesh still has incomplete
crossings. The trained blend is experimental.
[Direct weak-detail response training](direct-detail-response.md).

Training the same gate on faint contrast and two independent redraws
gains 0.986 fine-response points on 48 new ISO6400 photos and lowers
exact-flat RMS by 0.161 DN16. At equal response the stability loss
reduces paired error by 0.113 DN16 versus the matched direct control.
The direct control recovers more contrast on the faintest half and
on planted wires. Fine cab crossings remain incomplete.
[Independent-redraw gate training](detail-redraw-gate.md).

Separate Bayer routing for sharpening and smoothing gains 0.379 faint
response points and removes 0.116 DN16 exact-flat RMS on a new confirmation
panel. A buffered strength passes the mean error budgets in both contrast
regimes. The faintest half and planted wires lose some response, and real
cab crossing changes are subtle. The mixture remains experimental.
[Bayer routing across contrast levels](detail-regime-router.md).

An exact-target test finds more intact-wire headroom in the Local 50k
conditioning proposals than the observed gates can use. Adding a
directional RAW residual lowers the exact-fit error by a further
1.31 DN16 at two additional contrast points. Practical proposals add
little contrast and raise intact error on the off-grid replay. The
parent-phase proposal adds 0.081 faint natural points with 0.005 DN16
more exact-flat RMS over the Bayer blend.
[Weak-wire proposal headroom](detail-directional-proposal.md).

Learning wire gains with exact gap and flat controls chooses zero
correction on calibration at both signed-response weights. The larger
weight substantially increases use of the directional proposal. It
offsets most of the contrast lost to smoothing and still raises
continuing-strand error. On these new optical wires the same proposal
makes a two-point gain feasible on 40/40 targets in the exact fit.
[Weak-wire gain training](detail-wire-gate.md).

A continuing-strand loss makes both retrained weak-wire heads select
nonzero strengths on calibration. On new optical wires the shared-target
head gains 0.145 contrast points with +0.008 DN16 intact paired error and
−0.018 DN16 weak-gap error. At equal recovery the direct head better
preserves the stronger strand. Both lose some natural faint contrast and
the native fine cab crossings remain incomplete.
[Shared-target and continuing-wire gains](detail-shared-oracle.md).

A separate Bayer phase check cuts continuing-strand error by 0.452 DN16
on 16 fresh gaps and leaves the real sky at Local 50k. Weak-wire contrast
gains 0.042 points with an interval spanning zero. The exterior search
finds the weak frequency in only 7 of 324 intact stations, and the native
cab crossings remain incomplete.
[Reserved Bayer phase for weak-wire routing](detail-phase-routing.md).

A wider exterior Bayer search on 256-pixel queries recovers 0.456 weak
contrast points and reduces continuing-strand error by 1.027 DN16 on fresh
wire fixtures. The harmonic-aware search gains 0.362 points with a smaller
flat penalty and loses most of that gain with wrong-photo nominations.
Both locks add some weak-gap residue, and the real cab crossings remain
incomplete. [Wider Bayer frequency nomination](detail-wide-phase.md).

Validating wide frequencies on reserved Bayer blocks gains 1.752 points
of weak contrast with 0.409 DN16 lower intact paired error on fresh
optical fixtures. At equal response it reduces exact-flat error by
0.029 DN16 from unchecked folds. The standing sky matches Local 50k
and the fine cab crossings remain incomplete. Added weak-gap residue
exceeds the calibration limit. [Validated wide Bayer nominations](detail-crossfit-phase.md).

A three-candidate Bayer search increases nominal right-cab coverage
of the second measured diagonal from 4 to 20 of 25 stations. Fine
crossings remain incomplete. The guarded shortlist adds 0.562 contrast
points with 0.012 DN16 weak residue in true gaps. The single nomination
recovers more contrast and has lower gap residue on those same sources.
[Multiple wide Bayer nominations](detail-phase-shortlist.md).

Using both local Bayer greens to bound an amplitude increase adds 0.078
weak contrast points over the fixed cap on fresh fixtures. At equal
recovery the measured allowance cuts intact paired error 0.381 DN16
against a blanket cap increase. The second nominal right-cab diagonal
gets no additional supported amplitude, and fine crossings remain
incomplete. [Measured weak-wire amplitude](detail-phase-amplitude.md).

A [conditioning sweep on Local 50k](context-conditioned-detail.md)
finds that supplying 65% of the physical variance adds visible texture to
quiet regions. A bounded three-forward blend retains about 0.65 points of
natural fine contrast at similar flat error and higher independent
increment error. Whole-image Bayer context contributes 0.016 points over
local support. Use the physical noise profile for normal inference.

## Full-model choices

| Model | Useful result | Limits and intended use |
| --- | --- | --- |
| [V120 Small](v120-v121-primary.md) | 37.04008 dB on 427 photos; known/unseen measured-CFA means 54.31272/54.00872 dB; verified 102MP RGB16 export | V120 alternative for unseen-camera fidelity. Fine mesh, foliage, neon and dark-field mottle remain weak; the 10-second target is unmet |
| [V131 continuation](v131-broad-primary.md) | 37.08008 dB on the same photo panel; 400/427 source means improve; targeted faint ADC +0.14555 dB over V120 | Experimental photo/detail option. Unseen-camera −0.04381 dB; worst ADC mean-color error 1,816 DN16 versus V120's 55.5; no new full-frame validation |
| [V131 ADC Malvar](v131-adc-projection.md) | Same learned weights; ADC-only photo +0.15074 dB over V131 and worst ADC color error reduced to 19.98 DN16 | Opt-in repair for zero shot/read conditioning. Weakest ADC band error +1.43%; positive-noise V131 output and camera costs remain unchanged |
| [V132 RAW attention](v132-endpoint-quality.md) | Completed 20k ablation with every training input hash matched to V131 | Faint ADC −0.40978 dB versus V131, ordinary material quality essentially tied; no broad-panel or full-frame validation. Retained for reproduction |
| [Scene-context2k arms](whole-scene-context-camera-review.md) | Scene/tile API, 64-source quiet-coarse gains. Spatial unseen-camera +0.01739 dB versus matched local-only. [Distant context changes foliage and coarse-fence output](scene-context-extent.md) | Unseen −0.05477 dB versus V120, known nearly ties local-only. Fine crossings remain incomplete. Full427 photos running |
| [Corpus control20k](full-corpus-control20k-primary.md) | 37.09079 dB on the fixed photo panel, +0.05071 dB versus V120, with 420/427 source means improved. Weakest ADC band error falls 1.79% across its contributing sources | Known/unseen +0.03285/−0.04067 dB. Fine-band error rises on three of four retained materials. Worst ADC mean error 765.7 versus 55.5 DN16 and missing fine crossings in both GFX families. [Native endpoint review](full-corpus-control20k-review.md) |
| [Long schedule at 20k](full-corpus-long20k-native.md) | Fine-band RMS improves for bark, fur, and wood against both V120 and short 20k; faint camera-RGB PSNR is +0.15853 dB over short | Rendered faint PSNR is −0.19124 dB versus short. Grass, flat spot checks, and fine cab crossings remain weak. This checkpoint has a scoped native review |
| [Long schedule at 50k](full-corpus-long50k-native.md) | Retained ordinary and shadow sRGB are +0.020/+0.044 dB over V120 | Faint fine-band RMS rises on all four materials versus V120. Bright orange ADC mean error reaches 1,490 DN16 in a BGGR spot check, with visible unevenness. Fine cab crossings still incomplete |
| **[Full-corpus 100k](full-corpus-long100k.md)** | 37.24747 dB on the fixed 427-photo panel, +0.20739 dB versus V120 and +0.15668 versus Corpus 20k. Known CFA +0.02436 dB versus V120. [Weakest fine-band response](full-corpus-long100k-weak-band.md) improves from 78.57% to 79.47% at ISO100 | General choice. Unseen CFA −0.03046 dB versus V120. ISO12800 weakest response stays near 36.5%. Clipped highlights, orange bias, fine grass and incomplete fine cab crossings remain weaknesses |
| [Mean-redraw +512](local-redraw-average.md#fixed-photo-comparison-with-corpus-100k) | 37.25003 dB on the fixed photos, with a paired overall difference of +0.00255 dB versus Corpus 100k. Gains 0.01779–0.02548 dB on the three ISO priors, legacy noise and shadows | Highlights −0.08045 dB and known CFA −0.18693 dB versus Corpus 100k. Higher draw variance and missing fine cab crossings in the scoped comparisons |
| [Expanded scene local-only 12k](expanded-scene-local12k.md) | +0.093/+0.088 dB over its 100k parent on the two development conditions. Both standing GFX reviews complete | Known/unseen CFA −0.02934/+0.00040 dB versus parent. Thin suspension lines and fine cab crossings remain incomplete. Full427 photos collecting. [Fixed camera comparison](expanded-scene-12000-cameras.md) |
| [Expanded scene spatial 12k](expanded-scene-spatial12k.md) | +0.0165/+0.0044 dB over local-only at the two development conditions. The aligned guide raises ISO400 weak response by 0.081 percentage points versus the neutral scene | Known/unseen CFA −0.04909/−0.00341 dB versus parent. ISO6400 quiet error rises with the aligned guide. Fine GFX crossings remain incomplete. Full427 photos collecting. [Fixed camera comparison](expanded-scene-12000-cameras.md) |
| [Localized contrast 2,400](scene-local-contrast-2400.md#completed-64-photo-comparison) | Four EMAs reviewed on 64 photos and both GFX families. Plain local reduces ISO6400 coupled fine-increment RMS from 102.99 to 102.66 DN16 versus Corpus 100k | Adding aligned scene features raises flat-core variation slightly in both recipes. Corpus 100k retains the lowest flat RMS and higher fine response. Fine cab crossings remain incomplete and fixed broad panels are collecting |
| [Matched near-ADC continuation](near-adc-bridge-training.md) | At the smallest positive prior, 0.027 dB faint-photo gain versus control. Fixed RAW corrections reduce weakest-band error from 2.941 to 2.350 DN16 | Raw reserved magenta bias rises from 28,798 to 34,629 DN16 versus control. The fixed repair reduces it to 141 DN16, above the repaired V120's 75. Fine GFX crossings stay incomplete. Known/unseen CFA +0.00279/−0.00402 dB versus matched control. Full427 collecting. [Fixed camera audit](near-adc-bridge-cameras.md) |

The [calibrated ADC follow-up](full-corpus-long50k-native.md#calibrated-adc-follow-up)
reduces the 50k worst spot-check bias to 11.16 DN16 and improves faint
sRGB. Compared with V120 using the same projection, 50k still has
higher mean fine-band RMS and higher flat bias.

The [64-photo noise follow-up](full-corpus-faint-noise.md) finds 100k
reduces faint ISO6400 weak-band RMS by 0.76 DN16 versus V120,
with almost the same signed detail. Lower variation accounts for
95% of the MSE reduction. The fixed bounded lift helps at tiny
noise across all five checkpoints.

The [86k ADC follow-up](full-corpus-long86k-adc.md) gains 0.518 dB in
rendered PSNR on 64 faint photos, with worse weakest-band RMS in raw
86k. Bin Malvar brings that band to 2.208 DN16 versus projected V120 at
2.269. The full flat-color grid exposes a worst raw bias of 1,429.92 DN16,
which bin Malvar reduces to 12.87. The four-material noise sweep gains
detail at very small positive noise and stays near V120 at the ISO100
and ISO6400 priors.
The [near-ADC follow-up](noisy-cfa-residual.md) finds that an opt-in
bounded residual lowers 86k's weakest-band error from 2.744 to 2.360
DN16 on the prospective subset and reduces the reserved palette's
worst bias from 19,449 to 105 DN16. It applies only up to eight
ADC codes RMS at full signal. The separate
[coarse color correction](coarse-adc-color.md) reduces the worst
intermediate-noise palette bias from 6,703 to 810 DN16.

The broad PSNR means, the four-source faint-detail means, and ADC-only photo means
are different measurements. The [PSNR history](performance-history.md) includes
only comparable completed broad panels. A higher mean score alone does not
establish better weak-detail recovery or cleaner flat regions.

Earlier measured alternatives remain documented: [V114/V115](v114-v115-quality.md)
and [V117/V118](v117-v118-quality.md). Their individual strengths do not make the
largest experiment number the recommended model.

## Loading and inference

Use the [README command](../README.md#setup-and-inference) for full-frame inference.
`demosaic-experiment models` lists available presets;
`demosaic.models.registry.load_model("corpus-100k")` verifies its declared checkpoint.
The `v131`, `v131-adc-malvar` and `v132` presets preserve the reviewed variants.
Checkpoint hashes, configuration, source/ROI and noise/display provenance are
in each linked report. [Package interfaces](architecture.md).

## Experimental detail components

[Completed regional weak-wire supervision](local-regional-wire-1024.md)
lowers continuing-strand RMS by 3.100 DN16 on off-grid gaps versus
whole-core supervision and recovers 0.733 points less of the weak strand.
Natural fine-increment error falls 0.218 DN16 with similar response.
Wire exact-flat RMS is 2.065 DN16 higher than Local 50k. The transferred
right cab shows a stronger first diagonal and incomplete crossings.
Regional gains 0.01553 dB unseen and loses 0.00689 dB known versus
Local 50k and loses 0.03686 dB on 427 photos. The whole-core
arm loses 0.03723 dB on those photos. Both use the Local 50k
inference path.

The [mixed-optics endpoint](local-optical-mixture-1024.md) lowers
fixed natural fine-flat RMS by 0.085 DN16 and raises fine-increment
RMS by 0.251 DN16 versus sharp regional. Fixed wire response and gap
errors are close to sharp regional. The continuing strand is more
accurate than with Local 50k, with weaker crossing response and more
flat error. At matched weak response the mixed blend adds 0.296 DN16
of exact-flat RMS on 24 fresh sources. It loses 0.02032 dB on the
unseen camera panel versus sharp regional. Both cab ROIs still have
incomplete fine crossings. Mixed optics loses 0.00982 dB against
sharp regional and 0.04669 dB versus Local 50k on 427 photos.

Two [learned Bayer gain heads](local-bayer-gain.md) retain the fixed
proposal and vary its strength. Learned broad gains 2.787
weak-response points over the combined check at nominal
strength. At comparable recovery it increases continuing-strand
RMS by 6.252 DN16. The learned arms give nearly equal wire
scores and add regularity on the fine cab without completing
crossings.

The [spatially varying carrier replay](local-carrier-envelope.md)
gains 0.183 weak-response points over the fixed combined check
on warped exact targets. At comparable recovery continuing-strand
RMS rises by 1.509 DN16. Supplying the synthetic phase shift
adds 0.920 points in a separate weak-only diagnostic. The real
fine cab shows small changes with incomplete crossings.

[Pooling only the weaker carrier phase](local-pooled-carrier.md)
gains 0.307 and 0.108 weak-response points versus fixed combined
on separate warped and straight panels. Holding the stronger
correction fixed preserves continuing-strand, false-gap and flat
accuracy at those gains. The left cab ranking is ambiguous and
the right changes slightly, with incomplete crossings. The experimental
crop API reproduces the replay and accepts a 16-pixel halo of restored RGB.
[Usage](usage.md#repeating-mesh-crops) ·
[Parity and CPU timing](local-pooled-carrier.md#packaged-crop-fit).

The [ring phase prior](local-bayer-presence.md) is an opt-in 160-pixel
crop fit. It gains 0.506 ISO6400 weak-response points on 24 fresh
photos, with an interval spanning zero and 0.026 DN16 more false
projection in true gaps. At similar weak response, continuing-strand
error rises 4.353 DN16 versus the combined check. The real right cab
has a more pronounced diagonal and incomplete crossings.

The [weak-only posterior](local-conditional-posterior.md) keeps the
combined check's stronger correction and gains 1.807 ISO6400 points
on 24 new photos, with 0.084 DN16 more false weak projection in gaps.
Continuing-strand error differs by 0.001 DN16. The 160-pixel crop
option takes 28.58 ms after the parent forward and gives a subtly
clearer weak diagonal on the right cab.

[Local support tests](local-weak-support.md) reproduce the weak posterior's
gain on another 24 photos (+2.135 ISO6400 points, −1.576 DN16 intact weak RMS).
Held green and held red/blue tapers add at least as much gap texture as a
uniform reduction at equal response. Supplying exact support lowers added
gap luma RMS from 0.289 to 0.008 DN16 at equal recovery in a diagnostic.

The opt-in [weak phase guard](local-phase-extent.md) fixes phase from
exterior RAW and checks it in 16-pixel stations. At equal recovery it reduces
added gap luma RMS by 0.122 DN16 on 32 new ISO6400 photos, with most of the
gain from one source. Both right cab profiles fall back to a uniform blend
because exterior phase is inconsistent.

The opt-in [weak phase contrast](local-weak-contrast.md) keeps the fixed
guard and uses the full fitted amplitude on its existing weak windows. It
gains 0.921 weak-response points on 48 new ISO6400 photos, or 0.401 at equal
added gap luma. The stricter fixed guard has lower gap luma at its original
strength. Fine cab crossings remain incomplete.

The opt-in [nearby phase fallback](local-near-phase.md) pools a 32-pixel
RAW collar when distant phase fails. With shifted distant phase on 32 new
photos it gains 0.719 response points over weak phase contrast, with 0.025
DN16 lower mean added gap luma and an interval spanning zero. It changes
both right cab views. Fine crossings remain incomplete.

The opt-in [replicated phase fit](local-replicated-phase.md) checks both
directions when the green lattices disagree. Its station cap gains 1.084
second-direction points on 24 new near-balanced fixtures and lowers added
missing-direction luma from 0.090 to 0.034 DN16 at equal recovery. Its
fallback takes about 52 ms when it changes the crop. The fine left cab
barely changes and crossings remain incomplete. The [earlier independent
check](local-unranked-phase.md) had a larger flat-core ripple.

The opt-in [masked internal phase fit](local-internal-phase.md) excludes
each tested station and nearby stations from the 32-pixel donor tiles.
It gains 0.413 contrast points on 24 new sources with 0.081 DN16 mean
missing-direction addition. The left real diagonals are slightly clearer
and crossings remain incomplete. Median CPU cost is about 35 ms per crop.

The opt-in [junction phase fit](local-junction-support.md) adds a
difference-frequency term where both wires have local support. On 24 new
exact targets it gains 2.768 points of interaction contrast and lowers
junction error by 1.121 DN16. At equal interaction recovery its gap
addition is 0.136 versus 0.248 DN16 for crop-wide delivery. Right cab
changes are subtle. A batched station projection preserves the tested outputs
and takes about 99 ms when the crop reaches the station fit on one CPU
thread, down from 125 ms on a paired run. The [red and blue follow-up](cfa-junction-phase.md)
adds 0.118 interaction points at its locked dose. The real change is
small, and a continuing red strand raises peak green-gap error at full dose.

The opt-in [regional junction refit](junction-regional-refit.md) adds
0.724 interaction points on 24 new photos over the checked sideband.
It lowers junction error by 0.216 DN16 and adds 0.015 DN16 of mean gap
luma. The screened low-noise neural forward contributes little at equal
contrast. The RAW refit adds about 20 ms CPU time on crops it changes,
with subtle right-cab gains and incomplete crossings.

[Spatial junction phase](spatial-junction-phase.md) gains 0.215
interaction points on warped photos with 0.049 DN16 added gap luma.
The simpler affine candidate has more held evidence on the right
cab. The native change is subtle, and pooling contrast across the
crop raises gap residue. This remains a research fit.

[Independent phase selection](adaptive-junction-phase.md) preserves
most of the fixed curve’s contrast gain and reduces peak added gap
luma from 0.328 to 0.145 DN16 on new fixtures. The equal-gap
response difference is uncertain. Preferring affine when curvature
has little evidence changes the right cab subtly, with incomplete
crossings. The station gate gives less response than scaling the
whole-region pool at equal measured gap luma.

[Connected gap support](junction-occlusion.md) checks whether a wire
weakens across an oval or strip before refitting pooled contrast.
It gains 0.100 points and lowers junction error 0.053 DN16 at equal
gap luma on displaced-gap fixtures, with similar results over
Local 50k and Corpus 100k. The locked strength exceeds the gap
limit, some stationary controls change and fine cab crossings
remain incomplete.

[Color evidence for connected gaps](cfa-gap-support.md) helps some
shared gaps. On the 24-photo conflict panel it loses 0.315 points
at equal gap luma relative to green. Replacing a continuing red
strand with a matching break restores a missed taper. Both real
right-cab profiles give the same affine output with green or color.

[Curved phase transport](local-curved-phase-transport.md) predicts the
known weak phase much more accurately on 24 new curved fixtures when both
phase estimates are available. Its taper adds 0.102 response points over
the fixed guard, with an interval spanning zero. Both real right-cab profiles
still lack repeatable support across the donor patches.

[Regional Bayer color pooling](cfa-regional-phase.md) adds 0.504
weak-response points over green-only on 24 fresh warped backgrounds with
equal flat RMS. Nearby checks reduce errors from local color reversals.
Neutral RGB delivery still distorts color in those controls. The opt-in
crop fit takes 39 ms on the right cab and leaves fine crossings incomplete.

[Held red/blue channel checks](cfa-signed-color-delivery.md) reduce
local signed-photo RGB RMS by 0.471 DN16 over regional color pooling.
The photos show gains from suppressing unsupported neutral color.
Weak-increment error and fine real cab crossings remain unresolved.
[Directional pooling](cfa-directional-chroma.md) leaves this fit's
outputs equal. Fitting red and blue phase independently recovers two
red windows at ISO1600, with incomplete real cab crossings.

[Spatially varying color phase](cfa-relative-phase.md) improves
signed response by 1.117 points with equal gap error on a fresh
stronger ISO1600 panel. The ISO6400 gain depends on one photo.
The larger candidate comparison changes the coarse fence slightly
and leaves both fine cab ROIs as before.

[Noise-weighted Bayer validation](cfa-predictive-covariance.md) helps a
controlled fit with a large dark-to-bright variance difference. On fresh
ISO1600 photos it gains 0.073 signed-response points over the matched affine
fit, with an interval spanning zero. The fresh ISO6400 colors and both GFX
families reproduce the earlier output.

The [ring-guided Local 50k correction](local-exterior-phase-transfer.md)
uses separate RAW pixels for phase estimation and validation. At comparable
weak response it lowers continuing-strand RMS by 2.361 DN16 versus
a same-width local fit on the 24 optical cases. The nominal 64-pixel
local fit recovers more weak signal, with clearer but more regular
right-cab crossings. The ring correction leaves the sky, building and
foliage pixels equal to Local 50k.

[Central validation of broad Bayer fits](local-center-guard.md)
loses most of the weak-response gain at the original cutoff.
A cutoff of three gives 1.927 points over the parent and no
activations on 56 reused exact-flat crops. At comparable response
it reduces continuing-strand RMS by 2.650 DN16 versus scaled broad
validation. The fine real cab crossings remain incomplete.

The [fresh combined support study](local-nested-support.md)
uses two independent noise draws per source and stricter
separation from the donors. At comparable response it lowers
continuing-strand RMS by 4.203 DN16 versus broad verification
and 1.931 DN16 versus Center 3. It admits no edge-only or wholly
uniform recipient in the 64 crops per role and two flat-core
recipients. The combined check retains more nominal right-cab
continuity than Center 3, with persistent incomplete crossings.

The [paired luminance head](paired-luminance-detail.md) adds 0.47
percentage points of target-aligned ISO6400 fine response on the
64-photo panel above Corpus 100k. Fine-increment RMS drops 1.09 DN16
with coupled noise and rises 0.31 DN16 with independent noise. Two
green support windows reduce excess flat texture against a
strength-matched wider guard. Fine cab crossings remain incomplete.
[Eight-orientation replay](paired-head-symmetry.md) finds little
change in independent-draw error at matched correction strength.
[Three same-law redraws](paired-repeat-stability.md#starting-model-on-64-photos-with-three-redraws)
show the paired head's independent-draw variance increase
offsetting its reduction in shared increment error.
[Completed standard repeat training](paired-repeat-stability.md#final-1200-update-evaluation)
reduces ISO6400 independent error with the stronger weight
while losing 0.58 percentage points of response versus Corpus 100k.
[Bayer innovation smoothing](paired-feedback-paths.md) slightly
reduces error versus a response-matched paired head. The standing
fine mesh and the tradeoff versus Corpus 100k remain.
[Quiet-region smoothing plus the fine lift](paired-flat-companion.md)
reduces exact-flat RMS by 0.164 DN16 with a small positive
fine response. High-noise increment error remains mixed.
[Weak-edge training and a measured-step gate](weak-edge-distill.md)
find smaller near-step errors from local attenuation.
The independent-exposure teacher reduces near-step error versus
the same-draw teacher while increasing whole-core error.
Both variants leave the fine cab crossings incomplete.
[Surrounding RAW strength](context-strength.md) varies across sky and fence,
with negligible fine-reconstruction effects at matched response. Per-block
exact-target scaling also gives little gain with the fixed proposal.
[Native-green innovation smoothing](green-phase-innovation.md)
reduces near-step error and increases whole-core error at similar
response, with fine real crossings still incomplete.
[Native green alias separation](quincunx-green.md) extracts a small
additional aligned component in planted aliases. Exterior RAW reduces
added flat variation, with little weak-detail gain at matched strength.
[Shared Bayer gap checking](query-shared-gap.md) lowers added texture
and total gap error on the additional ISO6400 ellipse and strip panel.
Nearby intact recovery falls, one continuous dip is cut, and the older
ISO6400 replay changes little. Both standing GFX families reproduce
the per-direction output, including the smooth overcast sky.
[Neighboring Bayer gap localization](query-gap-shoulders.md) confirms
the shared check's tradeoff on additional photos. Off-grid search yields
similar intact response at equal leakage. Adding red and blue confirms
two known footprints on the new panel, with mixed score-only results
when the footprint must be found automatically.
[Reserved Bayer wire colour](query-signed-colour.md) adds signed chroma
on supported photographic fixtures at fixed luminance. The gain comes
with small leakage inside true gaps. Neutral replay and both GFX families
reproduce the preceding fit.
[Matched scene training at 20k](scene-full-epoch-20k.md) lowers independent
ISO6400 fine-increment error over Corpus 100k by 0.76 DN16 and loses
0.75 response points across 64 photos. The local arm is nearly tied.
With scene features active the exact flats are cleaner than with masking.
Matching the distant view changes fine error little, and the two 20k
GFX views retain soft, incomplete fine cab crossings.
[Matched scene training at 25k](scene-full-epoch-25k.md) lowers
independent ISO6400 flat RMS by about 0.10 DN16 versus 20k in
both arms, with 0.20–0.25 fewer fine-response points. Matching
and mismatched distant views remain nearly tied. Exact photo
and both standing GFX reviews are complete. The sky stays smooth and
fine cab crossings remain incomplete.
[Matched scene training at 30k](scene-full-epoch-30k.md) recovers 0.121
fine-response points in the local arm versus 25k with 0.037 DN16 higher
fine-flat RMS. Aligned and mismatched distant views give similar ISO6400
fine response and flat error in the spatial arm.
[Matched scene training at 35k](scene-full-epoch-35k.md) lowers
independent ISO6400 increment and flat-region error in both arms
versus 30k. Fine response still trails Corpus 100k. Correct distant
context gives little change versus the wrong distant view. Both fine
cab ROIs still lack complete crossings.
[Matched scene training at 40k](scene-full-epoch-40k.md) lowers
independent ISO6400 fine-flat RMS by 0.022 DN16 and loses 0.119 fine
response points in the spatial arm versus 35k. The local change is
small. Correct and wrong distant views stay close and the viewed fine
cab crossings remain incomplete.
[Directional gap supervision](directional-gap-training.md) gains 0.44
wire response points at similar total gap correction and adds 0.066
DN16 of weak-band gap error. Nominal right cab diagonals strengthen
without resolving the missing fine intersections.
[Competing-wave validation](competing-wave-validation.md) lowers exact-flat
RMS slightly and loses 0.31 ISO6400 wire-response points versus directional
training. Removing a strong wave in each donor reduces valid ISO400
weak-phase matches. Fine real crossings remain incomplete.
[Wider Bayer neighborhoods](wide-bayer-neighborhood.md) improve planted
phase accuracy and lower intact weak-band error. At similar correction
strength, the eight-donor head adds 0.344 DN16 of absolute gap error.
Native right cab diagonals strengthen slightly and fine junctions
remain incomplete.
[Adaptive Bayer blending](bayer-phase-shrinkage.md) matches a simpler
constant mixture on planted wires after matching gap correction. Fine
natural response rises slightly. The separate adaptive correction
takes about twice the CPU time of eight donors on a fixed 256-pixel query.
[Disjoint exterior Bayer phase](bayer-phase-quadrature.md) reduces ISO6400
planted-wire and true-gap errors. Transferring the same calibration to
natural photos weakens response and raises flat RMS. The fine cab junctions
remain incomplete.
[Distant Bayer phase gating](bayer-distant-phase-gate.md) retains the earlier
planted-wire improvement while cutting its ISO6400 natural flat penalty from
0.894 to 0.145 DN16. Fine natural response still falls 0.061 points compared
with ring8. Both fine cab crossings remain incomplete.
[64-pixel Bayer carrier fitting](bayer-carrier-scale.md) visibly brings out
both cab wire directions and some intersections. It gains 12.26 planted
ISO6400 response points over the distant gate with 2.56 DN16 lower
intact increment error. The fit stays inactive on the natural holdout and
adds some weak-family signal in true gaps. The lattice can look overly regular.
The [crop API](usage.md#repeating-mesh-crops) reproduces the original fit.
A [local amplitude check](bayer-amplitude-envelope.md) lowers ISO400
weak-family gap error by 1.18 DN16 and produces little change at ISO6400.
[Shared phase geometry](bayer-shared-phase.md) shows a small benefit from
the true bend on constructed wires. Estimating it from the center Bayer
windows weakens planted ISO6400 response and leaves the fine cab crossings
incomplete. [Exterior Bayer bend estimation](bayer-exterior-bend.md)
gains 1.55 weak-response points with exact spacing. Noisy nomination
admits three of twenty bent captures and the joint fit gains 0.387
points across that panel. The real fine mesh retains the fixed 64-pixel
result at display precision.
[Bend-aligned donor spectra](bayer-warped-spacing.md) find more bent
candidates on development fields. Neither independent bent candidate
passes the local check. The standing crops reproduce the preceding path.
[Cross-green carrier agreement](bayer-cross-evidence.md) recovers two
additional eligible bent captures versus the calibrated residual gate on
24 held-out backgrounds. Applying only the less-supported direction
gains 0.10 response points and lowers fine-increment RMS 0.09 DN16,
with higher absolute gap RMS and no new standing fine crossings.
[Closer disjoint donors](bayer-near-donors.md) gain 3.62 response points
on the eight-photo bent subset and raise coherent gap response by
0.95 DN16. The gain disappears on the later 24-photo panel.
A small coarse-fence refit passes while fine-cab changes fail the crop check.
[Local Bayer deficit checks](bayer-local-deficit.md) lower known-gap
projection by 0.107 DN16 over matched attenuation on 24 bent fields
with a phase veto. The veto also prevents cuts of a continuing
quarter-cycle-shifted wire. Native fine-cab changes stay below
0.19 DN16 RGB RMS and crossings remain incomplete.
[Local Bayer phase rotation](bayer-local-phase-transfer.md) adds 0.93
ISO6400 response points and lowers shifted-center absolute RMS 1.29 DN16
on 24 planted-shift photos using noisy-only donor proposals. The
rotation changes 10 shifted queries. Gains are near zero on smoothly
varying carriers. The two standing fences show no new crossings.
[Rotating toward the missing signal](bayer-phase-residual.md) produces
nearly the same errors as the simpler rotation. The one-direction
donor audit admits six additional planted weak frequencies and one
unmatched frequency in the later held-out replay, before delivery.
[Delivering one supported direction](bayer-single-direction.md) adds
1.42 ISO6400 response points and lowers increment RMS 0.66 DN16 on
24 bent fields. Local attenuation lowers coherent gap residue by
0.04 DN16 versus the same fallback. Its residual still exceeds the
prior pair route. The checked fallback abstains on 64 unplanted
photo sources and reproduces the standing crops.
[Exterior texture covariance](scene-raw-covariance.md) gives only
0.010 ISO6400 response points at a matched quiet budget and increases
fine-increment RMS over Corpus 100k. At full strength it adds
0.655 points and 1.673 DN16 of error. Swapping corrections between
two independent captures removes 0.596 DN16 of excess error at the
same correction energy. Fine cab crossings stay incomplete.
[Complementary Bayer checks](split-bayer-neural.md) suppress false detail
from checking a half-input proposal on its own samples. At matched quiet
strength the opposite-half correction above full-input Corpus 100k adds
0.003 response points with a small increase in fine-increment and flat
error. Fine cab crossings remain incomplete.
[The regional endpoint mixture](scene-gated-mixture.md) combines Corpus
100k with spatial 40k. It lowers fine-flat RMS by 0.209 DN16 at nearly
parent-level fine response. Upper-band error rises and fine cab crossings
remain incomplete. The additional registered exterior descriptors yield
little benefit over local gate features. The [band-limited refit](scene-mixture-upper-band.md)
lowers fine-flat RMS by 0.421 DN16 on the fixed independent ISO6400 test
and 0.186 DN16 on a separate cohort, with near-parent fine response.
Upper-band RMS improves in both tests. Both neural forwards are required
and the fine cab crossings remain incomplete.
[Bayer-gated damping](scene-mixture-wire-gaps.md) above the refit
reduces independent ISO6400 fine-increment RMS on 48 fixed and 24
additional photos by 0.188 and 0.155 DN16. On planted wires it improves
increment error by 0.370 DN16, loses 0.109 response points and raises
continuing strong-wire error inside true gaps. The real fine cab
crossings remain incomplete.
[The matched 47.5k review](green-covariance-refit.md) finds that
local-only 47.5k lowers fine-increment RMS by 1.734 DN16 and fine-flat
RMS by 1.243 on 24 new ISO6400 photos versus Corpus 100k. On a
separate 24-wire panel it lowers total error inside true gaps by 1.499
DN16, with mixed intact-wire changes. The aligned spatial arm has
weaker natural response than its local match. A phase-aligned green
recovery fit selects zero positive correction at the retained error
budgets. Both standing GFX comparisons are complete. The 50k broad
photo and camera panels are queued.
[The local-band blend](local-band-mixture.md) lowers intact-wire
error by 0.571 DN16 versus local 47.5k using a low-frequency
correction. Wire-flat luma rises 0.457 DN16 and fine-band response
is almost the same. [Local-only 50k](local-50000-scoped.md) has
finished training. On the same 24 natural photos it keeps the
1.11 DN16 fine-increment gain over Corpus 100k and the 0.33 DN16
upper-band flat cost. Both GFX reviews are complete at that EMA.
The [matched spatial 50k arm](scene-50000-native.md) gains 0.015 dB on
shadow development queries and 0.020 dB at ISO12800 over local-only.
In both standing GFX scenes it keeps a smooth sky and coarse crossings.
Fine cab intersections remain incomplete. Local 50k gains 0.03205 dB
over Corpus 100k on the fixed 427-photo panel, with nearly the same
mean as Spatial 50k. Spatial's camera scores are −0.12252 dB known
and +0.00638 dB unseen versus Corpus 100k.
[Fixed photo and camera panels](scene-50000-cameras.md).
The [64-photo distant-context test](scene-50000-controlled.md) finds
0.378 points more ISO6400 fine response for matching versus swapped
context in the faintest third. Spatial response remains 0.106 points
below local-only across all 64 independent ISO6400 cases.
Applying the [aligned-context difference](aligned-context-delta.md) over
Local 50k at the relaxed fit changes held-out natural response by
+0.013 points and lowers planted-wire response by 0.131 points.
The strict flat budget selects zero correction.
[Local 50k FP16](local-50000-scoped.md#fp16-inference-at-fixed-geometry)
cuts a resident 512-pixel batch-four forward from 2,018 to 326 ms.
The measured weak responses and standing crops remain similar.
The most affected clipped batch moves by 38.26 DN16 RGB RMS.
[A full-frame saturation guard](local50000-guarded-precision.md)
routes 131 of 520 tiles to FP32 and keeps all near-saturation RGB16
codes within one of IEEE FP32. It takes 182.25 s versus 89.76 s for
eager FP16 and 561.10 s for IEEE FP32 in single runs on the shared GB10.
[Paired fine-detail supervision on local 50k](local-paired-continuation.md)
reduces natural fine-increment error by 0.70 DN16 versus the absolute
control under independent noise. It raises exact-flat fine RMS by
0.16 DN16. Intact planted-wire error falls 12.30 DN16 and weak response
falls 5.98 points. Both GFX scenes were reviewed and the fine cab
crossings remain incomplete. On the fixed camera panels it gains
0.04198 dB known and 0.07490 dB unseen over its matched control.
The paired arm loses 0.00852 dB versus its matched control on the
fixed 427-photo panel. Its largest loss versus Local 50k is 0.08497 dB
in highlights. [Fixed photo and camera scores](scene-50000-cameras.md).
[Mean redraw loss](local-redraw-average.md) raises natural and wire
response by 3.07 and 3.31 points over its matched individual-loss
control. Under independent noise it reduces error shared by repeated
draws and raises draw-to-draw error. The fixed native gap test finds
0.357 DN16 more error in the absent weak direction. The fine real
cab crossings remain incomplete, and the known/unseen camera scores
fall 0.03235/0.04143 dB versus the individual-loss control.
[Repeat and gap losses](local-redraw-stability.md) lower natural
fine-increment error by 2.83 DN16 for repeat versus its matched mean
control. The repeat arm also lowers natural exact-flat fine RMS by
0.28 DN16 at matched response to a mixture of the earlier endpoints,
with 3.36 points less weak-wire response than the new mean control.
The gap arm recovers 0.66 wire points versus repeat and raises exact-flat
wire RMS by 0.79 DN16. The fine cab crossings remain incomplete in both
profiles. Repeat gains 0.02439 dB unseen over its parent and finishes
0.00473 dB above V120 unseen. Its known mean trails V120 by 0.11404 dB.
On the fixed photos it scores 37.23465 dB, 0.00675 dB below matched mean.
[Signed wire supervision](local-wire-response.md) restores 1.26 weak-wire
response points over its matched repeat control on separate redraws with
nearly unchanged flat and weak-direction gap error. Variance rises 2.9%
over the control. Against the starting checkpoint, the aligned arm has
16.9% less draw variance and 1.88 points less weak-wire response. It gains
0.04456 dB known CFA and loses 0.00865 dB unseen. Error in the continuing
strong wire accounts for most of the total gap regression. Its fixed
photo score of 37.22113 dB is 0.00122 dB above matched repeat and
0.01353 dB below the starting EMA. Fine real cab crossings remain incomplete.
[Continuing-wire supervision](local-continuing-wire.md) restores 16.86
points of strong response inside exact weak gaps and raises weak response
3.16 points over its aligned control. The separate double-gap test gains
8.04 points of true continuation with little change in false strong-line
RMS. Exact-flat and intact-wire error rise. Unseen measured-CFA PSNR falls
0.12905 dB against the aligned control. The standing cab scenes show
stronger traces with incomplete crossings.
[Factored luminance correction](local-factored-wire.md) tests a frozen
aligned-control parent with a separate band-filtered detail head. Both
original gates nearly close. A 0.25 gain floor adds 0.49 weak-wire
response points and raises exact-flat wire RMS by 0.35 DN16. Only 5.47%
of delivered lift energy in the gaps aligns with the true continuing
wire. The coarse GFX fence stays coherent, with incomplete fine cab crossings.
[Separate phase and support](local-wire-gate-support.md) uses paired true
continuations and double gaps. The support-only head matches the gain
floor's weak response to within 0.024 points and reduces exact-flat
wire RMS by 0.17 DN16. A dense signed proposal target suppresses its
amplitude. Fine cab crossings remain incomplete across both arms.
[Exterior wire verification](wire-exterior-verification.md) adapts an
affine and same-color RAW contrast on exterior texture. At ISO6400 the
bounded lift adds 13.53 signed response points, with 1.44 DN16 more false
strong-line RMS. It requires a proposed frequency and aperture. The
right cab shows a clearer local grid that is too regular beside the reference.
[Held-out frequency refinement](wire-frequency-refinement.md) lowers median
ISO6400 rounded-guide error from 0.395 to 0.341 bins in the stronger
direction. The same 42 true and six false calls remain. Bounded delivery
adds 0.42 response points with 0.37 DN16 higher continuing-gap RMS
versus the fixed guide. Both left-cab directions have exterior support
with the archived donor pair, and local verification still leaves
connected crossings missing.
[Directional windows for weak-wire breaks](wire-segment-support.md)
lower ISO400 false-line projection by 0.108 DN16 versus equal-RMS
uniform delivery. At ISO6400, response falls 0.323 points and false
projection rises 0.178 DN16. Both left-cab profiles receive small
corrections without visible connected crossings. A known-break
diagnostic adds just 0.55 ISO6400 response points at this lift strength.
[Estimating contrast along the wire](wire-regional-amplitude.md) lowers
preserved ISO6400 luma error by 0.033 DN16 at matched correction strength.
The weak response rises 0.23 points with an interval spanning zero. A wider
cap recovers 0.98 more points and strengthens the regular right cab patch.
Fine cab crossings remain incomplete.
[Full-sampling opposite-view checks](full-sampling-detail-check.md) avoid
checkerboard interpolation. An opposite-view correction adds 0.018 ISO6400
response points above Corpus 100k with more increment and flat error.
The response-calibrated confined-band mix trades 0.11 DN16 lower flat
RMS for 0.65 DN16 higher fine-increment error, with incomplete cab crossings.
[Bayer-gated phase on local 20k](quiet-parent-phase.md) gains 7.74
ISO6400 planted-wire response points and lowers absolute gap error
by 3.64 DN16. Intact error rises 3.37 DN16. The refit recovers the
natural-photo response loss against Corpus 100k with more exact-flat
error. Some right cab diagonals strengthen, with incomplete crossings.
[Local RAW activity gates](phase-activity.md) improve the
fine-response/flat-error tradeoff of the Bayer refit on independent
ISO6400 photos. The strict gate adds 0.33 response points at
parent-level flat RMS and removes most of the nominal fine-cab lift.
Moderate gating retains more response and raises flat error.
[Reserved Bayer waveform checks with a local edge](phase-edge-validation.md)
reduce false correction in constructed gaps versus the same affine
fit. The photo-calibrated version retains some nominal right-cab
diagonals and delivers less natural-photo response than the local
power gate at similar flat RMS. Fine junctions remain incomplete.
[Conditional mixtures of the frozen phase gates](phase-correction-mixture.md)
improve over fixed local power on held-out ISO6400 wire response
and absolute gap error. They add more texture in the true gaps,
and fixed local power recovers slightly more fine signal on natural
photos at similar flat RMS. Fine cab crossings remain incomplete.
[Directional attribution in the weak-wire gaps](local-phase-envelope.md)
finds that most conditional correction energy there belongs to the
continuing strong wire. Within-window modulation brings little benefit
at matched strength, and the fine cab crossings remain incomplete.
[Indexed Bayer phase extraction](compact-spectral-witness.md) reproduces
the earlier transported head and reduces median feature time from 52.6
to 30.7 ms on a fine-cab query. The added neighbor-pair head lowers
absolute planted gap error slightly at comparable texture. Fine cab
crossings remain incomplete.
[Refined weak-wire phase](subbin-spectral-witness.md) gains 0.50 ISO6400
intact-response points and lowers absolute gap RMS by 1.30 DN16 versus
the integer-bin head at similar added gap texture. The trained head
leaves real cab crossings incomplete and retains higher intact-increment
error than Corpus 100k.
[Weak-wire gap supervision](learned-spectral-gaps.md) lowers paired error
inside exact breaks and attenuates genuine weak wires. Checking estimated
phases against separate Bayer samples lowers absolute gap error slightly
at similar added texture, with incomplete real cab crossings.
[Learned spectral corrections](learned-spectral-detail.md) use surrounding
frequency and direction to raise ISO6400 planted-wire response 0.95 points
over a matched total-power head. Over Corpus 100k, the wider head gains
3.85 response points and increases intact-increment and known-gap error.
The real sky remains visually smooth and the fine cab crossings incomplete.
[Surrounding RAW spectral priors](scene-spectrum-detail.md) offer a small
additional weak response when both greens support the retained parent phase.
Present error rises slightly and some texture enters attenuated controls.
Both fine GFX meshes stay close to the preceding result.
[Whole-photo patch covariance](scene-patch-covariance.md) adds 0.180 fine
response points over Corpus 100k with two-green confirmation on 24
independent ISO6400 photos. It raises fine-increment and flat error.
The simpler diagonal reaches higher response. Fine cab crossings
remain incomplete.
[Separate Bayer donors](scene-patch-crossfit.md) improve the retained
wire tradeoff. At matched flat error, donor and query checking adds
0.109 weak-response points and lowers continuing-wire gap error by
0.162 DN16 versus the earlier confirmed diagonal. Fine and flat errors
rise on new natural photos. The fine cab crossings remain incomplete.
[Wider Bayer windows](scene-patch-width.md) lower continuing short-wire
error in planted true gaps by 3.85 DN16 versus the 16-pixel window
at nearly equal flat error. The separate low band gains 0.51 long
response points over Corpus 100k. Natural-photo error rises and
the real fine cab crossings remain incomplete.
[Dense nearby Bayer donors](scene-dense-atlas.md) add signed
support at both nominal left cab peaks with only 0.287 DN16 RGB
RMS correction. Stronger proximity on a tight uniform atlas gains
0.242 response points on retained short wires. Natural fine and
flat RMS still exceed Corpus 100k at the wire-calibrated strength.
[Phase-paired donor power](scene-phase-power.md) raises the
nominal left cab correction to 0.463 DN16 RGB RMS and gains on both
measured peaks even at equal added correction energy. It lowers
planted short-wire false projection at matched response while raising
flat error. Fine cab crossings remain incomplete.
[Query phase consensus](scene-query-consensus.md) preserves more of
the continuing wire with similar flat and false-gap errors on fresh
off-grid fields. Dense cosine restores more intact detail. The
nominal left cab remains mottled with incomplete crossings.
[Shifted Fourier grids](scene-staggered-phase.md) improve clean
off-grid spectral coverage and reduce the earlier radial filter's
flat cost on two 24-photo panels. Fresh intact response stays close
to earlier radial. Both measured right cab peaks gain at equal
correction energy, with many fine crossings still missing.
[Joint Fourier support](scene-coherent-fourier.md) uses donor
cross-power across nearby frequencies to gate each query pair.
The gate gives similar continuing-wire error to dense cosine
with lower false gap projection on 32 new backgrounds. Dense
cosine restores more intact weak detail. Joint gating raises the
natural-photo fine error, and its cab projections fall versus
four-grid averaging at equal RGB correction energy.
[Neighboring RAW phase](scene-phase-neighbors.md) checks the
center phase on disjoint nearby windows. At a natural-increment
calibration the across-wire check lowers continuing-wire error in
three off-grid replays with little change in weak response.
Natural error still favors the frozen parent, and the cab
crossings remain incomplete.
[Pooled center and neighboring phase](scene-pooled-phase.md)
adds little intact response at the matched natural limits and
worsens continuing-wire error across three replays. The
below-threshold supplement stays close to the across-wire gate
and brings no visible gain on the real cab crossings.
[Exterior-frequency wire colour](query-exterior-colour.md) recovers some
weak-wire colour where a green-only fit abstains. Reserved Bayer samples
confirm colour on five fresh high-noise fixtures. Small colour enters true
gaps and three lower-noise flat cores. All eight GFX crops reproduce the
previous result.
[Per-direction wire shape](query-shape-routing.md) uses automatically
measured frequencies. It suppresses a spurious weak-wire harmonic
when the stronger wire alone supports a narrow shape. True narrow wires
lose some high-band response. The two GFX left-cab outputs use the softer
restricted fit.
[Checked donor wire shape](query-donor-bandlimit.md) reduces error on
soft patterned ISO6400 controls at equal response and weakens actual
narrow wires. In both real left-cab profiles the limited version softens
the lattice. Reserved second harmonics distinguish most narrow profiles
in the separate test with supplied frequencies.
[Exterior donor fallback with checked bands](query-donor-composition.md)
adds a faint left-cab lattice under both profiles and preserves the
earlier right-cab result. The extra harmonic makes little visual
difference above the donor fit. Matching exteriors help three controlled
draws. Rotated exteriors and exact-flat queries stay at the local output.
[Checked Bayer harmonics](query-checked-junctions.md) use two measured
directions to nominate junction detail and require evidence in two reserved
green groups. Some right-cab crossings are clearer under both noise profiles.
The sky remains smooth, the left cab is unchanged and small false responses
remain in synthetic gap and pure-fundamental controls.
[Three-quarter weak amplitude](query-local-gap.md) reduces added texture
in unrelated gaps at matched intact correction strength. Wide support
retains more of the intact signal than the compact alternatives. The
standing GFX outputs match the exterior fallback.
[Exterior bent-phase witness](query-exterior-witness.md) adds 10.45 points of
weak response on occluded ISO6400 fields while lowering signed-increment
error. A disjoint 36-photo validation confirms a 9.55-point occluded
gain and finds greater leakage in unrelated gaps. The adjacent-frequency check
rejects a pooled building proposal and leaves both standing families at the
wide fit, with incomplete fine cab crossings.
[Scene-contour Bayer aggregation](query-contour-support.md) gives a small
near-edge gain on continuous patterns and increases leakage in independent
gaps. A one-sided reserved search admits no new pairs. Standing GFX crops
look like the wide fit, with soft fine crossings.
[Local weak-carrier support](query-phase-support.md) loses real weak detail
with a compact aperture at ISO6400. The local deficit check matches the
false-gap response of uniform attenuation at matched correction strength.
The standing sky stays smooth and right-cab intersections remain uneven.
[Checked Bayer curvature](query-phase-curvature.md) gives a small
gain on planted bent patterns at similar gap projection. Its wider
backup recovers more with larger false gap response. On the standing
cab only small center-frequency changes pass, and fine intersections
remain soft.
[Sensor-anchored Bayer fits](query-frequency-consensus.md) retain the
right-cab correction across nearby crop placements and leave the
standing sky and left crop smooth. The pooled fit recovers roughly
the same weak signal as a single query on fresh exact fields and
still leaves incomplete intersections.
[Reserved Bayer query search](query-bayer-reserve.md) finds two fine
directions automatically on the right cab and preserves the sky and
standing left pair. The right lattice is more visible, with soft and
uneven intersections. Fresh exact-target tests show less gap leakage
and a small average loss of weak response versus exterior selection.
[Narrow peaks in exterior RAW](donor-peak-prominence.md) find planted
frequencies more often and retain a weak-detail gain with a joint
calibration limit on flat texture and gap changes. Both standing GFX
families were viewed. The fine cab crossings remain incomplete.
[Local support with exterior phase](green-gap-validation.md) recovers more
of a planted weak carrier than a local free-phase fit while cutting
added flat variation. Coherent gap leakage rises. The automatic GFX
frequency search misses the fine mesh. Supplying prior noisy-RAW peaks
makes more of the right cab lattice visible, with irregular coverage and
overly regular spacing in places.
[Full-epoch scene training at update 12,000](scene-full-epoch.md#matched-quality-comparison-at-12000-updates)
covers 24,000 distinct photos per arm. Aligned context lowers ISO6400
lower-band flat variation relative to masking and gives nearly the same
fine response as local-only. Coupled fine-increment error remains above
Corpus 100k. In both standing GFX reviews the sky is smooth, the coarse
fence survives, and the fine cab crossings remain incomplete.
[Dense regional context](scene-regional-context.md) above the 12k EMA
improves quiet regions when the whole preview is sampled at GFX density.
The result holds on 48 additional development fields relative to coarse,
resampled and flipped context. Fine recovery stays close to coarse context
and the real cab crossings remain incomplete.
[Projected repeat training](paired-shape-stability.md#final-performance-on-the-96-photo-panel)
recovers some of the response lost by standard repeat training,
with higher independent-draw error than the ordinary control
at matched response. Both standing GFX scenes remain soft in
the finest structures.

The [isolated RAW line fit](isolated-raw-line.md) recovers about 81%
of the weak increment through interrupted synthetic ISO400 wires.
Its short support check lowers added gap RMS from 8.70 to 2.40 DN16
versus 64-pixel fits. It still attenuates some true wire ends and
returns the local parent on both standing GFX families.

The [multi-line RAW pilot](multiple-raw-line-guides.md) extends that fit to
competing exterior ridges. It recovers much more of the ISO400 continuous wire
and some of the interrupted wire. Confirming both RAW shoulders of each
ridge removes the measured false correction beside a step on the fresh
panel. Most ISO6400 query output stays near the parent even with accurate
exterior geometry. Both GFX scenes still have missing fine detail.

[Longer local pooling](weak-line-pooled-evidence.md) raises the ISO6400
continuous parallel-wire response from 6.3% to 36.6% with noisy exterior
guides. Interrupted wires still have limited evidence at ISO6400, and
ISO400 gap selection trades lower wire error for some false extension.
The [joint crossing fit](joint-mesh-phase.md) reduces that separate
additive model's ISO400 junction error with known geometry. It can
still extend periodic support across missing sections. Both GFX scenes
return their local parents because the exterior phase checks reject
the tested pairs.

The [local donor mesh trial](local-donor-mesh.md) admits two directions
in the left fine cab crop under both priors. Their predictions improve
held-out RAW error, and the native fit shows a faint lattice. The right
crop and non-fence controls return their parents after the extra check.
ISO6400 recovery on the retained synthetic panel stays weak.

The [overlapping, sensor-anchored mesh fit](local-mesh-stability.md) keeps
the left-cab lattice across crop shifts and returns the five control
views to their parent. The correction also transfers to V120 and Corpus
100k on the same camera observations. On a fresh ISO400 occluded-wire panel it
recovers 76.32% of the target weak contrast against 31.02% for the trunk.
Every synthetic ISO6400 case keeps the parent. The opt-in crop API still
has limited support for broken or changing wire geometry.

The [donor-perspective trial](local-mesh-projective.md) uses shorter
query support to reduce added texture inside known ISO400 mesh gaps
from 3.34 to 0.16 DN16 RMS at near-equal weak response. It also reduces
response on the continuous synthetic mesh and fades the real cab lattice.
The [crossed gap option](local-mesh-gap-support.md) preserves all eight
archived GFX outputs and reduces spill in two of six fresh ISO400 round
gaps. It misses the six rotated strip gaps. Enable it with
`suppress_gaps=True` in the experimental planar crop helper.
The [distributed Bayer audit](local-mesh-distributed-audit.md) reduces
added strip-gap texture from 9.76 to 5.42 DN16 RMS in a fresh ISO400
panel. It weakens one continuous wire beside an intensity step, and
both GFX scenes reproduce the column audit exactly. The distributed
assignment remains a research variant.

The [adjacent donor fallback](donor-phase-transport.md) uses a nearby
tile to propose both directions missed by the usual donor search. The
right cab shows new crossings under both priors with positive local
RAW prediction gains. Some crossings are soft and the lattice is more
regular than parts of the ISO100 reference. Use `adjacent_donors=True`
in the experimental crop helper. The exterior phase fit helps
continuous synthetic ISO6400 wires and can extend texture into gaps.

The [smooth RAW support study](smooth-mesh-support.md) localizes some
ISO400 gaps and fades continuous wires alongside steps. A retrospective
fit with a shared step restores the continuous cases and lowers added
gap texture. The largest ISO6400 gap persists even with known support
and phase in the audit. The new masks remain research variants.

The [contrast-step study](mesh-step-continuity.md) tests true gaps and
continuous wires that change contrast across an edge. Fitting both
wire amplitudes on each side changes one of six continuous ISO400
outputs, compared with five for the earlier step mask. The new mask
preserves all four cab crops and misses the largest high-noise gap.
Direct rear attenuation improves wire error on the studied ISO400
cases and both independent ISO400 repeats.

The [refined foreground-edge check](mesh-refined-edge.md) reduces a
false-wire error component in two fresh ISO400 controls. It slightly
raises their total RGB error, misses the ISO6400 gaps and fades a real
ISO6400 rear wire. All eight standing GFX crops reproduce the packaged
adjacent-donor outputs. The refined check remains experimental.

The [finite footprint check](mesh-shrunk-footprint.md) lowers added
texture in all six fresh ISO400 synthetic gaps and leaves the twelve
continuous two-wire outputs alone. It helps one ISO6400 gap slightly.
The nominal left cab lattice fades locally. Both right views keep the
recovered crossings. Finite support remains experimental.

The [pooled gap audit](mesh-pooled-gap-evidence.md) finds enough RAW
evidence to detect six earlier synthetic ISO6400 gaps when the hypotheses
are fully specified. A larger elliptical search reduces spill in one
prior case. On fresh gaps it trails the earlier finite-support check
and slightly softens both right GFX cab views.

[Averaged gap proposals](mesh-averaged-gap.md) raise conditional
high-noise admissions from 21/32 to 27/32 and improve placement at
matched correction strength. They leave more gap error at the fixed
ISO6400 strength. Refitting strength reduces that error with more
attenuation outside the gap. The nominal right cab keeps its crossings.

The [tapered strength refit](mesh-tapered-strength.md) reduces
attenuation outside the true gap on independent high-noise draws,
with a small increase in residual rear signal. Separate strengths
give a small improvement on fresh ISO6400 gaps. Both retain the
nominal right cab while the fitted gap angle can still drift.

[Refining the nominated geometry](mesh-refined-footprint.md) reduces
ISO400 gap error and exterior attenuation at matched strength. It
adds no fresh ISO6400 admissions and cuts some genuinely continuous
wires at ISO400. Fine cab crossings remain soft.

A [curved foreground and smoothly varying rear model](mesh-gap-information.md)
prevents six false cuts on continuous ISO400 wires and preserves
the control’s gap outputs when used only in the audit. Joint
nomination and audit increase error in the independent ISO6400 repeats.

[Soft sharing of signed color from nearby RAW](mesh-donor-tint.md)
adds two conditional ISO6400 admissions over the curved-affine
local audit, with more exterior attenuation. All fresh matched
crops and the standing GFX crops retain the local-audit pixels.

The disjoint RAW direction-guide probe improves lower-noise synthetic
far-wire response with a small reduction in increment error. The real cab
tradeoff and near-edge costs keep it experimental. A phase-bin fit sharpens
some lower-noise synthetic wires compared with the sinusoid and lowers their
paired increment error. Discovery-only shrinkage reduces excess quiet error
at the permissive ISO6400 setting while attenuating wire response too.
ISO6400 weak recovery at conservative settings and real cab crossings
remain open. [Direction-guide review](scene-wave-guides.md) ·
[Phase-profile results](guided-phase-profiles.md) · [Shrinkage results](guided-phase-fit-shrinkage.md).

Pooling positive evidence from both RAW folds raises held-out ISO400 far
weak response from 14.19% to 16.89% at nearly equal mean quiet error.
ISO6400 gains are smaller and have mixed increment errors. Both standing
families retain the same remaining fine-detail limitations.
[Pooled support and native crops](fold-support-pooling.md).

A phase-agreement weight further reduces the small building correction
from 0.421 to 0.166 DN16 RMS. It lowers weak response in all four
noise and edge cells at the tightest quiet budget. The ISO6400 far
weak fits show similar agreement when the wire is present or absent.
[Agreement results](phase-profile-agreement.md).

The [donor subharmonic check](donor-subharmonics.md) repairs two doubled
frequencies. At the same quiet error, it raises held-out ISO400 far weak
response from 16.89% to 17.54%. The tighter ISO6400 gate still recovers
little weak detail, and real cab crossings remain unresolved.

The [oriented-support comparison](oriented-raw-support.md) favors the
square validation window at the tight quiet budget. Both tested
rectangles lose low-noise recovery. At ISO6400 far they slightly reduce
increment error and also reduce weak response.

The [joint Bayer phase-profile test](joint-phase-profile-support.md)
finds smaller far-edge weak response when sharing evidence across
colors at the tight quiet budget. The near-edge ISO400 response
improves slightly with higher increment error. The sky matches V120
and the fine cab crossings remain unresolved.

The [donor waveform comparison](donor-phase-support.md) retains more
weak response with the full eight-knot basis at all three calibrated
budgets. Selecting higher harmonics with an external RAW region keeps
most of that response and slightly lowers ISO6400 increment error at the
tight budget. A fundamental-only fit loses much more signal.

The [weighted RAW refit](phase-refit-delivery.md) improves ISO400
far-edge weak response from 17.54% to 21.07% at the tight calibration
budget, with lower increment error and slightly higher quiet RMS.
It reaches 19.16% at equal measured quiet RMS in a separate
diagnostic. Uniform refitting changes little, and the weighted
ISO6400 near and real cab results remain limited.

The [fresh refit panel](fresh-phase-refit.md) confirms the ISO400 far
gain on eight new geometries with accurately measured guides. Frozen
settings give 20.94% fold-average and 23.66% weighted response at
virtually the same quiet RMS. Both exceed the intended absolute quiet
budget. The ISO6400 gain is limited and the camera comparison uses
the same reviewed refits.

The [bounded guide search](phase-guide-recenter.md) recovers 22.33%
of the ISO400 far weak increment after a one-bin radial error,
compared with 1.36% from the shifted guide alone. It lowers recovery
with the nominal near-edge guides and offers little repair at
ISO6400. The fine cab crossings remain unresolved.

An [8-pixel edge exclusion](phase-guide-edge-guard.md) raises ISO400
near-edge weak response from 6.47% to 12.16% with nominal
guides while preserving the far-edge radial repair. The guard changes
frequency selection only, with a small measured quiet-error increase
on the near-edge fields.

The [shared waveform fit](shared-phase-shape.md) slightly lowers
far-edge chroma error but weakens near-edge recovery. At the same
measured quiet RMS, ISO400 near gives 12.00% weak response with
independent waveforms and 7.65% with one shared shape.

A [disjoint-donor waveform](donor-waveform.md) gives a small
far-edge increment and chroma error reduction. Near-edge ISO400
response at matched quiet RMS falls from 12.16% to 7.54%.
The real fine cab crossings remain incomplete.

[Same-side validation](phase-edge-side.md) improves ISO400
dark-side weak recovery from 8.19% to 11.84% at equal measured
quiet RMS. Bright-side recovery falls from 6.87% to 5.22%.
Separate profiles lose more overall response, and the real
fine cab views retain the guarded fit.

On [new wire geometries](asymmetric-phase-evidence.md), cross-edge
evidence lowers the ISO400 near-edge response compared with same-side
validation at matched quiet RMS. Holding the accurate donor frequencies
fixed raises recovery from 3.94% to 6.12% with lower increment error.
That fixed-guide replay covers ISO400 near scenes.

The [RAW frequency cross-check](phase-guide-crosscheck.md) tests proposed guide
moves on two disjoint discovery subsets before separate confirmation. At matched
quiet error, ISO400 near-edge recovery rises from 3.94% to 4.35% with nominal
guides. Far-edge recovery falls from 22.33% to 19.92% with shifted guides.
The real cab mesh remains incomplete.

The [RAW phase-drift search](phase-drift.md) lowers ISO400 far weak response
at the same quiet error and leaves both real fences unchanged. Exact
geometry helps a smaller lower-noise far-edge diagnostic, pointing to
geometry estimation on stronger measurements as a possible next step.
The [measured donor test](donor-phase-geometry.md) gives a small gain
on the lower-noise far curved subset with the same fixed planar
center frequencies. All reviewed GFX queries use the guarded fallback.
The [opposing-donor comparison](bracket-phase-geometry.md) gives stronger
ISO400 far weak response with matched quiet error. The ISO6400 far
weak-increment error rises slightly, and the visible cab crossings
remain incomplete.

[Searching surrounding RAW](search-donor-geometry.md) improves straight-wire
response at ISO400 far and loses most of the fixed donor result on curved
wires. It preserves the sky and reduces added cab banding toward V120.
The selected cab donors support coarse structure, and fine crossings
remain incomplete.

[Whole-frame context for donor ranking](screened-scene-donors.md)
produces the same synthetic outputs as near-context ranking. The
two left cab brackets shift toward more visible mesh on one side, with
the train body on the other side and fine crossings still missing.
The synthetic affinity ranks suggest a stronger role for context
in pair selection before query-local RAW validation.

[Appearance-first ranking](affinity-first-donors.md) modestly improves
matched-quiet recovery on fresh ISO400 fields with distinct paints.
The same-paint cases show negligible recovery. A wider second-family
search helps a retained curved subset and leaves the real outputs exact.
The cab has more plausible donor choices with missing fine crossings,
and a fallback can reintroduce banding.

[Localized donor validation](localized-donor-validation.md) uses a
two-boundary background fit that reduces rail-only false guide acceptance
from 23/24 to 2/24 while preserving the refined fit's synthetic wire
response. V120 fallback removes diagonal cab banding when donor
validation fails. The fine crossings remain incomplete and ISO6400
faint-wire response is below 1% on the occlusion replay.

[Whole-frame ranking of localized RAW windows](scene-window-donors.md)
recovers 4.80% of the faint ISO400 wire increment within the declared
quiet allowance, versus 0.89% for spectral ranking and 9.02% with
fixed brackets. At V143's quiet RMS, near and full-frame ranking
both recover less than 1%. Full-frame ranking avoids visible building
bands introduced by the wider spectral search. The cab crossings
remain soft.

[Whole-frame graph routes](scene-geodesic-donors.md) change donor
selection when an intervening obstruction moves. The graph recovers
0.89% of the faint ISO400 increment against 4.80% for whole-frame
endpoint appearance within the same quiet allowance. Both graph
variants retain the smooth sky and coarse crossings. Fine cab
crossings remain incomplete.

[Two-boundary query validation](query-rail-background.md) lowers
rail-only correction RMS from 7.29 to 0.79 DN16 with forced guides
and retains about 4.80% ISO400 weak response with full-frame guides
at the same quiet limit. It suppresses the building's color bands
when the spectral guide is held fixed. The finer cab mesh still
falls back to V120, and removing the held-out amplitude penalty
weakens recovery at matched quiet error.

[Surface-constrained phase averaging](surface-phase-aggregation.md)
uses the existing wave gate and a per-color energy cap. ISO400 weak
response rises from 4.80% to 5.03% on the main panel and from 6.44%
to 6.98% on separate geometries, with lower quiet RMS in both.
Increment error changes only slightly. Forced-guide rail peaks rise
despite similar RMS, and the fine cab mesh remains unresolved.

[Local bounds on phase averaging](local-phase-bounds.md) remove
the large peaks from whole-query energy scaling. The signed peak
bound retains most of the small ISO400 response gain on both
geometry sets, with greater RMS on the fresh rail controls.
Bounding local energy lowers rail RMS and peaks with weaker
wire recovery. Both variants return the fine cab crops to V120.

[Flexible query boundaries](flexible-query-edges.md) reduce forced-guide
complex rail RMS from 5.16 to 0.97 DN16 with up to four boundaries.
They slightly weaken response on the main ISO400 wire panel,
increase errors on the straight controls and recover little of
the faint signal deliberately added beside rails. The fine cab
crossings remain incomplete.

[Nested RAW background screening](screened-query-edges.md) retains
the curved fit's reduction on the new complex rail controls, from
5.61 to 1.31 DN16 RMS over parallel steps. It retains the parallel
refit's predictions on the archived positive panels and cuts the
unscreened straight-edge error. Fine crossing recovery beside rails
remains negligible.

[Cross-color RAW validation](cross-colour-refit.md) gives small ISO400
gains on ordinary wires when another color corroborates the direction.
The bounded gate increases complex-rail false correction, recovers
essentially the same faint signal beside rails and leaves the fine cab
mesh at V120. The screened per-color gate remains the experimental baseline.

[Finite wire support](wire-envelopes.md) with a known ellipse and a
fundamental fit improves ISO400 synthetic weak and strong response beside
rails. A centered broader footprint retains most of the gain, while
misregistration loses it. ISO6400 increment error rises. On GFX, the
uniform fundamental fit produces a smaller spectral building correction
and preserves the coarse lattice. The fine cab crops stay at V120.

[Reserved RAW footprint selection](reserved-wire-footprint.md) gives
better ISO400 weak response and lower increment error when the stronger
direction locates a footprint for the other. Confining both directions
raises increment error. Partner-only false rail RMS is close to uniform,
and the confirmed real crop variants recover no new fine crossings.
The ISO6400 offset panel has essentially no weak response.

[Whole-image footprint replay](scene-wire-footprint.md) finds that
the sinusoid gains do not carry over to finite narrow wires. The
eight-knot basis preserves more weak response than the fundamental,
and the untapered fit has lower ISO400 increment error. Requiring
the partner's own reserve gains largely restores the uniform result,
with one admitted two-direction capture per ISO400 panel.

[Wider donor frequency banks](donor-frequency-bank.md) increase
candidate coverage on the main ISO6400 panel. Independent query
reservation rejects those replacements, and picking the closest
donor-confirmed frequency using the synthetic target raises
weak response only from 0.66% to 0.92%. Donor-only replacement
loses ISO400 detail on both panels.

[Shared perspective](shared-projective-phase.md) raises weak response from
0.38% to 1.15% on constructed ISO400 wires on one plane when only the
companion uses the estimated curvature. Applying the curvature to both
directions raises increment error. The ISO6400 cases gain no recovery and
the fine cab crops still match V120 exactly.

[Narrow wire profiles](finite-wire-profiles.md) recover more of the companion
on two constructed ISO400 wires when confined to a measured footprint. On
the common-plane group, recovery rises from 1.15% to 6.86% with lower
increment RMS. The same rule erases the improvement from footprint-only
fitting on two planar cases. The real fine cab mesh remains unresolved.

[Localized frequency search](localized-guide-frequency.md) cannot recover
the exact weak frequency from a one-bin shift on the measured reserve.
On the main real crop, a spectral fallback strengthens a building
correction without visible new detail. Both cab ROIs stay at V120.

The opt-in [ADC-bin helper](adc-bin-consistency.md) improves selected zero-noise
scores with material-specific costs. In the [427-photo faint comparison](full427-faint-adc.md),
it lowers Corpus20k's weakest-band RMS from 2.594 to 1.901 DN16, effectively
matching projected V120 at 1.900 DN16. Both standing positive-noise GFX sets
bypass the helper exactly. The [588-color review](full-corpus-control20k-color-review.md)
still shows slightly worse Corpus20k worst-case bias and RMS than exact Malvar.

| Component family | What worked | What remains unresolved |
| --- | --- | --- |
| [V187/V195/V198/V200 wave heads](scale-supported-cfa-wave-comparison.md) | V198 EMA reaches 11.158% of constructed-GT mesh amplitude; V200 slightly reduces quiet/flat error at 11.102% response; V187 is quieter and V195 avoids the new building fringes | Incomplete crossings, false texture and green/magenta building fringes. Amplitude response is not overall accuracy |
| [Local support and neural nuisance](neural-nuisance-full-panel.md) | Lower added quiet/increment error than analytic local waves and smaller building bands | Much weak detail remains absent; errors still slightly above the parent |
| [A-only innovation validation](parent-innovation-validation.md) | Weaker false color in the fixed building crop, with analytic correction RMS from V120 down from 30.10 to 17.46 DN16 | Higher ISO1600 weak-increment error on colored wires and soft cab crossings |
| [Scene spectral gain](scene-spectral-detail.md) | Slightly lower longer-band error on 64 positive-noise development sources | Fine weak-band and quiet errors rise. Aligned context has negligible effect, and fine cab crossings remain incomplete |
| [Retuned scene spectral gains](scene-spectral-gain-headroom.md) | Keeping the longer component alone gives a small longer-band gain with near-parent quiet errors | Source-disjoint retuning worsens fine and quiet errors. Even target-assisted gains have little leverage over fine detail |
| [Guided phase, full panel](neural-guided-phase-full-panel.md) | At the clearest far-edge condition, weak response 2.299%→9.300% versus the 256-context neural control; lower full RGB error | Quiet/increment error +0.258%/+0.606%; the two-source pilot's increment gain did not persist |
| [Fine-band joint color support](joint-fine-colour-support.md) | More visible cab lattice with reduced purple/green tint versus independent support | Building bands remain; the [fresh colored-wire test](coloured-fine-wire-benchmark.md) finds essentially no signed-color weak gain and higher increment/color errors |
| [Supported-amplitude inference stage](supported-wave-amplitude.md) | More mesh contrast within measured reciprocal support | Higher blank-region RMS, seams and spill; opt-in only, with cost separate from the base model |

V187/V195/V198/V200 component loaders require base RGB and physical RAW inputs;
the component exports alone are not full-frame parent models. Other composed
stages have their own teacher/context requirements. Read the report and
[architecture interfaces](architecture.md) before selecting one.

## Version numbers and evidence coverage

V-numbers are experiment identifiers assigned when work is started. Separate
branches can finish out of order: V131/V132 are full-model continuations from
V120; later-numbered wave heads train small components over frozen parents.
They do not form one release sequence or one continuous training run.

The [real-camera overview](real-camera-quality.md) distinguishes scored panels
from unscored galleries. V120 and Corpus retain finer-looking GFX50R concrete than both RawNIND variants. Q2 dark rocks and Sony window edges stay soft with all four current joint checkpoints. The [three-camera gallery](cross-camera-qualitative.md) includes V131 and V132 in matched CPU contexts and full-frame export comparisons for V120 and Corpus.

[Active research and grouped results](experiments.md) ·
[Detailed choices before this cleanup](history/before-2026-11-17-cleanup/current-model.md) ·
[Earlier V200-era catalogue](history/current-model-through-v200.md).
