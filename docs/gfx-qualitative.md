# GFX100S qualitative comparisons

The completed Stage 1B and Stage 2 EMAs retain the platform diamonds with rough edges. Small building braces and leaf tips merge, and the sky looks mostly smooth. These GFX100S comparisons leave the separate Q2, Sony and GFX50R gallery unchanged. [Stage 1B board](results/native-nafnet-warm-corpus-v2-240000/platform.png) · [Review](results/native-nafnet-warm-corpus-v2-240000/report.md) · [Stage 2 board](results/native-nafnet-corpus-v2-optics-024000/platform.png) · [Review](results/native-nafnet-corpus-v2-optics-024000/report.md)

The Stage 1B +20k and 80k CPU FP32 replays both preserve the large platform diamonds with rough openings. Building braces and leaf tips still merge. Overcast-sky high-pass RMS measures 7.54 and 7.46 DN16 respectively. [Both checkpoints and the independent ISO 100 reference](results/native-nafnet-warm-corpus-v2-020000/platform-cpu/platform.png) · [Interim review](results/native-nafnet-warm-corpus-v2-020000/review.md)

At 80k, warm NAFNet retains the large platform fence diamonds. Their openings look rougher than Quality, and colored specks remain in the overcast sky. Sky high-pass RMS is 7.49 DN16 versus 0.33 for Quality. [DSCF3879/3880 board](results/native-nafnet-warm-080000/platform.png) · [80k review](results/native-nafnet-warm-080000/report.md)

Warm NAFNet at 2k preserves more platform wire crossings and has a smoother overcast sky than the two-block hybrid at the same update. The matched board includes the 10k warm hybrid, independent ISO 100 capture, both camera JPEGs, foliage and the building. [Native platform](results/native-bakeoff-triage/fixed/platform.png) · [Photo, cab and IFC review](comparisons/unified-frame/native-bakeoff-triage.md)

Overcast-sky high-pass RMS for the one-block warm NAF-X falls from 145.2 DN16 at 500 updates to 87.6 at 2,000. Color grain persists in the sky and the small building braces remain soft. [Matched native platform](results/native-nafx-warm-002000/ochanomizu/platform.png) · [2,000-update native review](comparisons/unified-frame/native-nafx-2000.md)

At 500 updates the warm NAFNet and NAF-X have 14.6 and 145.2 DN16 of high-pass variation in the overcast sky, compared with 2.2 for circular-pupil. NAFNet softens the small braces and leaf tips. NAF-X retains visible color grain. [Matched native platform](results/v11-backbone-gate0/ochanomizu-warm-000500/platform.png) · [Exact-target and IFC review](comparisons/unified-frame/native-optimizer.md#matched-500-update-checkpoints)

At 500 updates the asinh NAFNet sky measures 13.9 DN16 and the two-block NAF-X sky measures 141.5 DN16. NAFNet smooths away brace openings while the hybrid retains color grain across the wall. [Tanh and asinh](results/v11-backbone-gate0/ochanomizu-naf-range-000500/platform.png) · [One and two hybrid blocks](results/v11-backbone-gate0/ochanomizu-hybrid-depth-000500/platform.png)

At 150 updates, the warm-start NAFNet reduces platform sky high-pass RMS to 65 DN16, versus 267 for warm NAF-X and 2.2 for circular-pupil. On the same sky, changing the NAFNet tail to asinh gives 87 DN16 and adding a second shallow NAF-X block gives 265 DN16. Each board includes the building, foliage and chain-link fence. [Warm starts](comparisons/unified-frame/native-optimizer.md#nafnet-and-naf-x-at-150-updates) · [Tanh and asinh](results/v11-backbone-gate0/ochanomizu-naf-range-000150/platform.png) · [One and two blocks](results/v11-backbone-gate0/ochanomizu-hybrid-depth-000150/platform.png)

At 150 updates, the three local native backbones show colored noise in the platform sky, fence and foliage. Circular-pupil produces the cleaner standing comparison. [Native station board and training progress](comparisons/unified-frame/native-backbones.md#ochanomizu-at-150-updates)

The 6,000-update crossed Bayer decoder keeps the overcast sky smooth and leaves dark points inside the platform fence. Distilling narrower channels sharpens the plaque but introduces chroma mottling on the exact Handorf façade. The fixed rank-four transfer retains a smooth sky and dark points inside the station fence. The two local conditioning fits make only small changes to the station and sky. [Native station, plaque, other cameras and exact targets](comparisons/unified-frame/single-decoder-comparison.md) · [Exposure and green conditioning](comparisons/unified-frame/local-green-conditioning.md)

The 32k PSF continuation preserves the smooth overcast station sky. Fine foliage and thin braces remain soft, and dark points persist inside chain-link openings. [Registered station, both cab profiles and exact photographic targets](comparisons/unified-frame/optical-teacher-controls.md#psf-initialization-32k)

The photographic and covariance fits retain a visually smooth sky in DSCF3879. Dark depressions at the chain-link crossings persist. The independent flat and strand-ending tests distinguish these models even where this sky looks similar. [Photograph-trained models, both station scenes and quantitative controls](comparisons/unified-frame/photographic-transfer.md) · [24k camera and optical-teacher comparisons](comparisons/unified-frame/optical-teacher-controls.md)

The three-window spectral test retained identical overcast-sky display values. The platform fence still has dark dimpled openings. [Native platform and exact-target comparisons](comparisons/unified-frame/material-partition.md#three-spectral-windows-on-the-same-raw-exposure)

Both internal-threshold fits retain smooth overcast sky and the existing dark pits in the chain-link fence. Fine leaves remain softer than the ISO 100 capture. [Both profiles, native images and independent references](comparisons/unified-frame/cfa-and-photographic-readouts.md#can-internal-activation-thresholds-separate-noise-from-detail)

The photograph-trained model, woven 16k and physical-camera 20k retain smooth station sky and dark dimpled fence openings. The distant structural braces remain soft. [Photographic fit](comparisons/unified-frame/cfa-and-photographic-readouts.md) · [Woven and physical-camera continuations](comparisons/unified-frame/optical-teacher-controls.md)

The circular-aperture fit, independent-teacher 12k and differential-photo 16k retain smooth overcast sky. Dark dimpled openings remain visible in the larger platform fence. [Optical fit](comparisons/unified-frame/shared-decoder.md#training-the-decoder-on-circular-pupil-images) · [Independent-read endpoints](comparisons/unified-frame/optical-teacher-controls.md)

The layerwise mixture and the 2,500-update full continuation keep the overcast platform sky smooth. Both leave dark spots in the larger chain-link openings and merge fine foliage tips. [Shared decoder study and fixed native targets](comparisons/unified-frame/shared-decoder.md)

Both 384-update output fits keep the overcast sky smooth. Dark diamonds remain inside the chain-link fence. The new 12k radiance-mean model and the 16k repeat-fitted convolution also preserve the structural edge and soften narrow foliage tips. [Two-arm station, sky and actual wire comparisons](comparisons/unified-frame/material-partition.md) · [Radiance and repeat controls](comparisons/unified-frame/optical-teacher-controls.md)

The calibrated 16.8k decoder's two TensorRT Fourier implementations give the same displayed overcast sky. I checked both native cab and station crops, the IFC sky and its bright lettering at all three conditioning levels. The largest display difference is at an ISO 700 helipad stroke. [Fixed-set numerical and visual comparison](comparisons/unified-frame/optical-response.md#fourier-synthesis-on-the-registered-102-mp-export)

The transported read origin, increased decoder rate at 12k, differential-photo supervision at 12k and longer camera training at 28k preserve a smooth station sky. The foliage lacks the fine edge separation of the ISO 100 exposure. Each model still puts dark shapes in open fence diamonds. [Registered observations and endpoint comparisons](comparisons/unified-frame/optical-teacher-controls.md#native-detail-and-noise)

The 12k joint optical model was reviewed on both standing GFX pairs and each fixed IFC prior. It preserves more of the right cab lattice than Quality, loses the weak left diagonal below the bar and leaves dark patches inside the broader station fence. The V7-teacher and orientation-teacher 12k controls also leave dark interiors in the station fence. [V7 teacher](results/frame-teacher-12000/platform.png) · [Orientation teacher](results/orientation-teacher-12000/platform.png) [Camera teacher endpoints](comparisons/unified-frame/optical-teacher-controls.md) · [Native 102 MP grid comparison](comparisons/unified-frame/optical-response.md#end-to-end-runtime-of-the-joint-12k-checkpoint)

The full-sensor CA study replays the packaged unified and paired-lens 2k models with per-exposure radial calibration. [Captures and conditioning](comparisons/unified-frame/full-sensor-registration.md#captures-negative-controls-and-runtime) The paired 2k signed-interpolation control also covers both fences, both cab profiles, the IFC lamp and open sky. [Native review](comparisons/unified-frame/signed-interpolation.md#highlights-and-fine-structures)

[Current Fast and Quality native crops](comparisons/smooth-sky/platform.png) · [Fixed-set review and settings](comparisons/smooth-sky/README.md#detail-checks) · [0.2.2 replay](comparisons/clipped-lights/README.md#fixed-set-replay)

**Review map updated December 6, 2026.** This page retains checkpoint-specific
historical boards. Use these reports for the current completed comparisons:

- The [four-checkpoint average, continuous 16k, teacher-projection 12k, PSF initialization 12k and measured optical kernel](comparisons/unified-frame/optical-teacher-controls.md#native-detail-and-noise) keep an even overcast sky and soften fine leaf tips. Dark diamonds appear inside several fence cells. [Continuous 16k](results/continuous-long-16000/platform.png) · [Projected teacher](results/projected-teacher-12000/platform.png)
- [Camera-source 16k, paired sharp targets 12k and calibrated lens presence 12k](comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) retain a smooth overcast sky. Dark diamonds persist in the larger fence, and individual foliage tips soften. [16k station crop](results/source-radiance-16000/platform.png) · [12k paired targets](results/identifiable-psf-12000/platform.png) · [Calibrated lens presence](results/blind-presence-12000/platform.png)
- [Continuous 12k, block-color 10k, independent readouts 4k and blind optics 12k](comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) retain the larger fence outlines with false dark shapes in several cells. [12k platform](results/continuous-long-12000/platform.png) · [Packed 7.5k platform with visible color speckling](results/packed-camera-anchor-7500/platform.png)
- [Continuous sensor noise, optical teaching and edge-profile training](comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) show dark shapes inside several fence cells and soft leaf tips. The overcast sky stays even. [10k platform](results/continuous-long-10000/platform.png) · [8.8k profile fit](results/profile-psf-8800/platform.png)
- [Repeat exposures, subpixel translations and fitted optics](comparisons/unified-frame/photo-variance-phase.md#native-detail-and-false-texture) preserve an even overcast sky. Dark shapes recur in open cells of the larger fence and the finest leaf edges soften. [Variance 4k](results/repeat-variance-4000/platform.png) · [Translation 6k](results/phase-exposures-6000/platform.png) · [Optical fit 8.8k](results/psf-channel-8800/platform.png)
- [Camera sampling and photographic materials](comparisons/unified-frame/source-sampling.md) preserve an even overcast sky. The [6k camera model](results/source-radiance-6000/platform.png), [8k camera model](results/source-radiance-8000/platform.png), [photographic surfaces](results/photographic-surfaces-6000/platform.png) and [noise-floor control](results/local-risk-floor-4000/platform.png) darken some open fence cells and merge individual leaves.
- At 8k the paired-optics sky stays even. Read likelihood and optical conditioning also preserve the sky, but all three darken some open fence cells. [Paired optics](results/paired-lens-8000/platform.png) · [Read likelihood](results/read-likelihood-2000/platform.png) · [Optical encoder](results/optical-encoder-4000/platform.png) · [Native review](comparisons/unified-frame/camera-trajectory.md)
- Occlusion and balanced training retain an even overcast sky and add dark diamonds inside the larger fence. The packed proximal model adds grain on the façade and foliage. [Occluded](results/occluded-transfer-2000/platform.png) · [Balanced](results/balanced-tasks-2000/platform.png) · [Green-reference](results/green-spectrum-8000/platform.png) · [Packed](results/packed-prox-7500/platform.png) · [Review](comparisons/unified-frame/training-controls.md)
- The paired 2k and color 2.5k decoders retain building brackets and an even sky, but darken interiors of the platform fence. Packed 15k adds surface grain. [Paired](results/paired-lens-2000/platform.png) · [Color](results/color-risk-2500/platform.png) · [Packed](results/packed-sensor-15000/platform.png) · [Scores and inspection](comparisons/unified-frame/paired-optics.md)

- The coupled 2,500-update attention model retains the station fence and smooth sky. The IFC rim fades under stronger conditioning. [Platform](results/native-frame-coupled-host-2500/platform.png) · [Native review](comparisons/unified-frame/native-attention.md#matched-camera-noise-training)
- The packed 7,500-update control leaves dark specks in the sky, grain on the fence and soft leaf interiors. [Station crops](results/packed-parent-7500/platform.png) · [Evaluation](comparisons/unified-frame/native-sensor.md#complete-panels-for-the-matched-packed-control)
- The 2,500-update native attention warm start retains the main platform fence and smooth overcast sky. Small truss openings and leaf interiors stay soft. [Platform comparison](results/native-frame-warm-2500/platform.png) · [Full native review](comparisons/unified-frame/native-attention.md)

- The 64k green-spectrum model preserves the platform fence diamonds, building outlines and smooth overcast sky. Faint cab crossings remain incomplete. [Native platform](results/unified-frame-spectrum-v9/platform.png) · [Matched attention and spectrum ablation](comparisons/unified-frame/spectrum.md)

- The 64,000-update attention model retains the platform fence and support outlines. The cab has stronger right-hand diagonals, with few crossings on the darker left surface. [Native platform](results/unified-frame-v7/platform.png) · [Sensor-frame report](comparisons/unified-frame/README.md#completed-a100-run)

- The 13,000-update material branch retains the larger fence diamonds against a smooth overcast sky. Its foliage is softer than the separate f/5.6 ISO 100 exposure. [Matched training experiment](comparisons/unified-frame/factorial.md#registered-native-crops) · [Native platform crops](results/unified-frame-factorial-v8/platform.png)

- **Camera calibration and input likelihood.** The 7k projection retains the larger diamonds, building brackets and an even sky. The 1.5k wide carrier restores fine cab wires but produces extra dark texture inside the larger fence cells. [Native 7k platform](results/calibrated-camera-7000/platform.png) · [Full review](comparisons/unified-frame/read-likelihood.md)
- **Wide spectral input and learned proximal update.** Both recover the coarse fence. The 500-update spectral model keeps the overcast sky even and the truss visible, with some dark fence cells. The proximal model is visibly grainy on all four crops. The [2.5k camera projection](results/camera-stem-2500/platform.png) preserves the larger diamonds and a generally smooth sky, with softer foliage. [Spectral platform](results/linear-spectrum-500/platform.png) · [Proximal platform](results/prox-only-7500/platform.png) · [Review](comparisons/unified-frame/carrier-and-proximal.md)

- **Standalone signed-GAT restoration.** The ordinary training and physical-material control differ visibly on smooth sky and the surface behind the platform fence. [DRUNet-scale review](comparisons/unified-physics/README.md#registered-comparisons)

- **Single-pass optical readout and joint decoder.** Across the registered overcast sky both differ from Quality by less than 0.03 display code RMS at +2 EV. Both preserve coarse fence diagonals and leaf outlines. Fine bracket openings are softer than the independent ISO 100 frame. [Optical readout](results/ca-optical-inverse-v1/platform.png) · [Joint decoder](results/ca-optical-joint-v1/platform.png) · [Matched interventions and settings](comparisons/ca-optical-inverse/README.md)

- **Boundary-aware Spectral CA** keeps the overcast sky within 0.0275 display code RMS of Quality. It reduces alternating dark holes in the coarse fence compared with the released spectral model. The smallest building braces remain soft. [Native platform comparison](results/spectral-ca-boundary-v1/platform.png) · [Full optical and artifact review](comparisons/spectral-boundary/README.md)

- **Four Spectral CA support models.** The overcast sky stays even across the four retrains. Spatial support darkens some coarse fence cells. Directional support reduces these dark openings. Chromatic support produces colored variation in the mesh. Leaf shading and the bracket openings stay close to Quality. [Chromatic and directional platform comparison](results/spectral-ca-chromatic-v5/platform.png) · [Local and spatial comparison](results/spectral-ca-context-v3/platform.png) · [Matched artifact controls](comparisons/spectral-support/README.md)

- **Spectral CA** recovers more coarse-fence contrast, although some of its openings alternate in darkness. On the released endpoint the overcast sky differs from Quality by 0.040 display code RMS. The comparison includes the building brackets, leaves and independent ISO 100 frame. [Released model, parent and platform references](results/spectral-ca-measured-v1/platform.png) · [Results and training](comparisons/spectral-ca/README.md)

- **Direct CA** preserves coarse diamonds but leaves more broken wires, colored clouding in the overcast sky and mottling at the building brackets and leaves. Quality is cleaner at these settings. [Standalone endpoint and settings](comparisons/direct-ca/README.md#general-denoising-and-standing-scenes) · [Native platform board](results/direct-ca-v1/platform.png)

- [Calibrated Quality on the platform](comparisons/celebration/README.md#standing-scene-review) preserves the coarse diamonds, smooth overcast sky and leaf shading. The fine bracket openings remain softer than in the ISO 100 reference. [Native board](results/ca-corpus-v1/platform.png)

- [Platform and cab fences at the same station](comparisons/fence-replay.md) compares the released modes with darktable, RawNIND, V37 and V112 at the original platform coordinates.

- [Native 100k, mixed 1472/16 export](native-corpus-budget.md#real-camera-review) has an even sky and connected coarse diamonds. Several bracket openings survive. The fence background and foliage remain coarser than full Corpus.

- [Completed native Corpus 100k EMA](native-corpus-100k.md#completed-100000-update-retrain) preserves connected coarse diamonds, foliage outlines and several building-bracket openings. Mottling persists behind the fence and the plain sky retains a faint cast.

- [Native Corpus 50k EMA](native-corpus-100k.md#update-50000) keeps the coarse fence diamonds and improves the building-bracket openings. The foliage and background remain mottled. A faint cast remains in the plain sky. [Flat shading and residual grain suppression](native-corpus-grain.md#update-50000) produce a smoother sky. [Bounded wire fitting](native-corpus-mesh.md#real-captures-and-runtime) preserved all four displayed panels.

- [Native Corpus 18k EMA](native-corpus-100k.md#update-18000) retains the coarse diamonds and several building-bracket openings. Foliage edges separate against a grainy background and the sky retains a faint cast. [A residual grain comparison](native-corpus-grain.md#faint-texture-and-false-crossings) covers these same four ROIs with both deployment corrections.

- [Native Corpus 5k EMA](native-corpus-100k.md#update-5000) shows coarse wire diamonds and foliage against a mottled background. Fine building bracket openings remain weak. The [taper and shading correction](native-corpus-deployment.md#tile-seams-and-flat-shading) reduces sky green RMS from 15.43 to 2.82 DN16.

- The [native Corpus 1k training checkpoint](native-corpus-100k.md#real-captures-at-update-1000) preserves coarse fence directions. The building and foliage show more mottling than full Corpus, and the sky has faint color patches. [Flat shading](native-corpus-100k.md#correcting-flat-shading-within-the-export-budget) lowers sky green RMS to 3.85 DN16. The other three display crops match the uncorrected checkpoint.

- [Packed, FP8, multiscale and flow](packed-unfolded-review.md#native-capture-review) compare all four platform regions against Corpus. Building wires weaken, leaves pick up colored noise and the multiscale sky retains low-frequency variation.
- [Fast Corpus 100k TIFF export](fast-scene-102.md#standing-gfx100s-review) keeps the sky smooth and the coarse diamonds legible. Foliage and fine building wires soften.

- [Corpus 100k with scene detail](scene-detail.md#standing-gfx100s-review) reduces detrended green RMS in the overcast sky from 3.96 to 0.80 DN16. The building wires and coarse fence diamonds remain visible. Leaf interiors are still soft.

- [Full-frame tile readback on V120 and Corpus](gb10-tile-readback.md#standing-gfx-comparisons) reproduced the displayed sky, building, foliage and chain-link pixels at 512/native and 1152/adaptive.
- [Adaptive DINO previews on V120 and Corpus 100k](gb10-adaptive-preview.md#standing-gfx-comparisons) retain smooth sky and coarse fence diamonds at 512 and 1152 pixels. Leaf clusters remain softer than the independent ISO100 exposure.

- [Fused Malvar interpolation on V120 and Corpus 100k](gb10-malvar.md#standing-gfx-checks) reproduces all four native platform views at both tile sizes, including softened foliage and the coarse fence diamonds.

- [Native region export on V120 and Corpus](sensor-roi.md#standing-gfx-checks) reproduces all four platform TIFF crops at both tile sizes and the partly clipped lamp with the correction enabled.

- [Compact Bayer inputs on V120 and Corpus 100k](gb10-bayer-inputs.md#standing-gfx-comparisons) reproduce every platform TIFF sample at 512 and 1152 pixels. The coarse diamonds remain visible and fine foliage stays soft.

- [Partial clipping on V120 and Corpus](partial-clipping.md#standing-gfx-comparisons) preserves all four established display crops. The largest-change window on the platform contains a pale violet lamp.

- [FP16 encoder on V120 and Corpus 100k](gb10-encoder-precision.md#standing-gfx-comparisons) compares both 512 and 1152-pixel full-frame TIFFs. Sky, foliage and coarse fence look similar. Larger camera-linear differences occur near bright lights.

- [GB10 export on V120 and Corpus 100k](gb10-export.md#standing-gfx-comparisons) reproduces every channel in both 1152-pixel TIFFs and previews. The four native platform views match their published display pixels.

- [512 and 1152-pixel tiles on V120 and Corpus 100k](gb10-tile-geometry.md#standing-gfx-comparisons) preserve smooth sky and the main fence pattern. Larger tiles change leaf outlines and soften some thin crossings.

- [Neutral highlights on V120 and Corpus 100k](neutral-highlights.md#standing-gfx-comparisons) makes bright sign lettering paler at −2 EV. The four fixed main crops look similar after auto-headroom TIFF quantization.

- [ADC-only detail on V120 and Corpus 100k](adc-detail.md#standing-gfx-comparisons) reproduced every stored RGB16 code of each nominal ISO6400 DSCF3879 frame.

- [V120 residual block removal](v120-residual-depth.md#102-mp-speed-and-standing-gfx-comparisons) keeps coarse fence crossings but shifts foliage color.

- [V120](v120-tensorrt.md#standing-gfx-scenes) and [Corpus 100k TensorRT FP16](v120-tensorrt.md#corpus-100k) change the four DSCF3879 native views by at most one displayed code. The largest linear differences occur on bright signage for V120 and a platform lamp for Corpus 100k. The [specialized FP32 projection](v120-tensorrt.md#faster-fp32-measurement-projection) and the [fused RGB input and output](drunet-output-speed.md#standing-gfx-comparisons) reproduce both compiled TIFFs exactly.

- [Corpus 100k and V120 clipped-tile inference](clipped-context.md#standing-gfx-scenes) preserves the four ordinary standing views. No DSCF3879 tile qualifies for the bypass.

- [V120 linear TIFF headroom](v120-linear-headroom.md#full-frame-and-standing-gfx-checks) preserves bright sign gradients on the two-stop exposure pullback. The four standing ×4 crops look similar across export scales. [Decoded DNGs](dng-headroom.md#full-frame-gfx100s-and-cab-mesh) reproduce the auto TIFF crops exactly.

- [V120 FP16 and highlight guard](v120-guarded-precision.md#standing-gfx-comparisons) covers the four native full-frame ROIs and the largest precision differences at the neon sign and rail.

- [Along-wire pooling on Local 50k](detail-phase-pooling.md#standing-gfx100s-comparisons) keeps the sky identical to the parent and coarse fence crossings connected.

- [Measured weak-wire amplitude](detail-phase-amplitude.md#standing-gfx100s-comparisons) reproduces the Local 50k sky at both strengths. At the lock the measured allowance matches the existing coarse-fence correction, with connected crossings.

- [Multiple wide Bayer nominations](detail-phase-shortlist.md#standing-gfx100s-comparisons) produces the nominal sky exactly at both strengths. The calibrated continuation check changes the coarse fence by 1.840 DN16 RGB RMS and keeps its crossings connected.

- [Validated wide Bayer nominations](detail-crossfit-phase.md#standing-gfx100s-comparisons) produces the Local 50k sky exactly at both strengths and changes the coarse fence by 4.770 DN16 RGB RMS at the calibrated strength. Crossings stay connected.

- [Wider Bayer frequency nomination](detail-wide-phase.md#standing-gfx100s-comparisons) changes sky by 0.223 DN16 and the coarse fence by 1.118 DN16 RGB RMS at the harmonic-aware lock. The sky remains visually smooth and the coarse crossings stay connected.

- [Reserved Bayer phase for weak-wire routing](detail-phase-routing.md#standing-gfx100s-comparisons) returns the nominal sky exactly at both doses. The calibrated local check changes the coarse fence by 1.163 DN16 RGB RMS and keeps its crossings connected.

- [Shared-target and continuing-wire gains](detail-shared-oracle.md#standing-gfx100s-comparisons) changes sky by 0.038 DN16 and coarse fence by 0.139 DN16 RGB RMS at the shared lock. Sky stays smooth, coarse crossings stay connected and building and foliage look nearly identical to Local 50k.

- [Weak-wire gain training](detail-wire-gate.md#standing-gfx100s-comparisons) returns Local 50k at the calibration locks. At full diagnostic strength the higher-weight head changes sky by 0.379 DN16 and the coarse fence by 2.828 DN16 RGB RMS. Sky stays smooth and coarse crossings stay connected.

- [Weak-wire proposal headroom](detail-directional-proposal.md#standing-gfx100s-comparisons) changes sky by 0.014 DN16 and coarse fence by 0.483 DN16 RGB RMS above the earlier Bayer blend. Sky remains smooth and coarse crossings stay connected.

- [Bayer routing across contrast levels](detail-regime-router.md#standing-gfx100s-comparisons) changes sky by 0.153 DN16 and the coarse fence by 1.735 DN16 RGB RMS above Local 50k. Native sky stays smooth and coarse crossings are connected.

- [Weak-detail training across redraws](detail-redraw-gate.md#standing-gfx100s-comparisons) changes the sky by 0.260 DN16 RGB RMS above Local 50k. The sky still looks smooth, foliage gains subtle definition and the coarse crossings remain connected.

- [Direct weak-detail response](direct-detail-response.md#standing-gfx100s-comparisons) leaves the sky pixel-identical to Local 50k. Foliage and coarse fence change by 5.989 and 7.605 DN16 RGB RMS, with subtle sharpening and continuous coarse crossings.

- [Trained exterior scene gate](scene-detail-selector.md#standing-gfx100s-comparisons) changes sky by 0.010 DN16 RGB RMS and coarse fence by 2.783 DN16 above Local 50k. Building and foliage change subtly and the coarse crossings stay connected.

- [Color evidence for connected gaps](cfa-gap-support.md#standing-gfx100s-comparisons) returns the regional refit on sky, building and foliage. The locked color fit changes the coarse fence by 1.432 DN16 RGB RMS and retains connected crossings.

- [Connected gap support](junction-occlusion.md#standing-gfx100s-comparisons) returns the regional refit on sky, building and foliage above Local 50k and Corpus 100k. On the coarse fence the connected affine change is 2.373 and 2.471 DN16 RGB RMS respectively, with continuous crossings.

- [Independent phase selection](adaptive-junction-phase.md#standing-gfx100s-comparisons) returns the regional refit on sky, building and foliage. The selected affine phase changes the coarse fence by 0.775 DN16 RGB RMS and keeps connected crossings.

- [Spatial junction phase](spatial-junction-phase.md#standing-gfx100s-comparisons) reproduces the regional refit on sky, building and foliage. The curved test changes the coarse fence by 0.80 DN16 RGB RMS and preserves its intersections.

- [Regional junction refit](junction-regional-refit.md#standing-gfx100s-comparisons) reproduces the checked sideband on sky, building and foliage. The coarse fence retains its connected crossings.

- [Context-conditioned detail retention](context-conditioned-detail.md#standing-gfx100s-comparisons) keeps the sky smooth and coarse crossings connected with the bounded gate. The low-variance branch leaves visible sky grain and building texture.

- [Red and blue evidence for junctions](cfa-junction-phase.md#standing-gfx100s-comparisons) reproduces the green-only sky, building and foliage. The coarse fence retains its connected crossings.

- [Local wire check for a junction sideband](local-junction-support.md#standing-gfx100s-comparisons) leaves sky, building and foliage at masked internal phase. The coarse fence keeps connected crossings and gains a small change in modulation.

- [Masked internal phase](local-internal-phase.md#standing-gfx100s-comparisons) retains smooth sky and reproduces station-capped phase on the building, foliage and connected coarse fence.

- [Station-capped phase](local-replicated-phase.md#standing-gfx100s-comparisons) retains the smooth sky, building, foliage and connected coarse fence of nearby phase.

- [Independent phase with ambiguous rank](local-unranked-phase.md#standing-gfx100s-comparisons) reproduces the smooth sky, building, foliage and connected coarse fence of nearby phase.

- [Nearby RAW phase fallback](local-near-phase.md#standing-gfx100s-comparisons) returns Local 50k for sky, building and foliage. The eligible distant fit on the coarse fence keeps its connected crossings.
- [Weak phase contrast](local-weak-contrast.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The coarse fence keeps connected crossings and changes by 4.601 DN16 RGB RMS from the combined check, versus 4.596 for the fixed phase guard.
- [Curved phase transport](local-curved-phase-transport.md#standing-gfx100s-comparisons) returns Local 50k for sky, building and foliage. The coarse fence changes by 4.70 DN16 RGB RMS versus combined and keeps its crossings.
- [Exterior phase guard](local-phase-extent.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The eligible coarse fence changes by 4.60 DN16 RGB RMS from the combined check and keeps its crossings.
- [Local support for the weak correction](local-weak-support.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The donor color check changes the coarse fence by 4.22 DN16 RGB RMS versus the combined check and retains connected crossings.
- [Separate fit for the weaker direction](local-conditional-posterior.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The coarse fence changes 4.74 DN16 RGB RMS versus the combined check and retains connected crossings.
- [Ring phase prior](local-bayer-presence.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The coarse fence changes 6.82 DN16 RGB RMS versus the combined check and retains connected crossings.
- [Noise-weighted Bayer validation](cfa-predictive-covariance.md#standing-gfx100s-comparisons) reproduces the local conditional output on all four main crops, with smooth sky and the same coarse crossings.
- [Whole-frame graph routes](scene-geodesic-donors.md#native-gfx100s-review) reproduce V120 in the sky, building and foliage, and reproduce endpoint ranking on the coarse fence. The cost-matched straight route introduces visible building bands.
- [Spatial color phase from Bayer samples](cfa-relative-phase.md#standing-gfx100s-comparisons) preserves sky, building and foliage. The wider held color comparison changes the coarse fence by 2.28 DN16 RGB RMS and retains visible intersections.
- [Directional signed Bayer color](cfa-directional-chroma.md#standing-gfx100s-comparisons) reproduces the local conditional fit across sky, building, foliage and coarse fence.
- [Held red/blue channel checks](cfa-signed-color-delivery.md#standing-gfx100s-comparisons) reproduce the regional color fit in all four main regions, retaining coarse fence intersections and smooth sky.
- [Regional Bayer color phase](cfa-regional-phase.md#standing-gfx100s-comparisons) preserves the coarse fence intersections. Sky, foliage and building are pixel-identical to the green-only pooled fit.
- [Bayer phase across colors](cfa-phase-sharing.md#standing-gfx100s-comparisons) keeps the sky, building and foliage pixel-identical to the green-only fit. The coarse fence keeps connected intersections.
- [Pooling Bayer phase for the weaker direction](local-pooled-carrier.md#standing-gfx100s-comparisons) keeps the coarse crossings and changes that crop by 0.54 DN16 RGB RMS versus fixed combined.
- [Spatially varying carrier phase](local-carrier-envelope.md#standing-gfx100s-comparisons) keeps the coarse intersections and the Local 50k sky, building and foliage pixels.
- [Learned gains on Bayer-supported carriers](local-bayer-gain.md#standing-gfx100s-comparisons) retain the coarse intersections. Sky, foliage and building match Local 50k.
- [Combined broad and central support](local-nested-support.md#standing-gfx100s-comparisons)
  retains the coarse intersections and keeps the Local 50k sky, building and foliage pixels.
- [Broad fit with a central support check](local-center-guard.md#standing-gfx100s-comparisons)
  keeps the coarse crossings and the Local 50k sky, building and foliage pixels.
- [Exterior phase transfer and ring-guided correction](local-exterior-phase-transfer.md#standing-gfx100s-comparisons)
  reproduces Local 50k on sky, building and foliage. The ring changes
  the coarse fence by 15.31 DN16 camera-RGB RMS, with connected crossings.
- [Mixed-optics endpoint](local-optical-mixture-1024.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings connected. The mixed arm
  changes sky by 1.73 DN16 camera-RGB RMS and the coarse fence by 7.41
  versus sharp regional. Thin building cables and leaf details remain soft.
- [Completed regional weak-wire training](local-regional-wire-1024.md#standing-gfx100s-comparisons)
  keeps the overcast sky smooth and coarse crossings connected. The
  regional arm changes the sky by 3.90 DN16 RGB RMS and the fence by
  19.03 versus Local 50k. Fine building and foliage detail stay soft.
- [Regional weak-wire training at 512 updates](local-regional-wire-512.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings connected. The regional
  arm changes the sky by 2.70 DN16 RGB RMS and the chain-link
  fence by 12.57 versus Local 50k. Fine building and foliage detail stay soft.
- [Regional weak-wire training at 128 updates](local-regional-wire-128.md#standing-gfx100s-comparisons)
  keeps the sky smooth and the coarse chain-link crossings coherent in
  both arms. The regional crop changes by 0.55 DN16 RGB RMS in the sky
  and 2.44 DN16 on the fence versus Local 50k. Fine cables and leaves
  remain soft.
- [Exterior wire verification](wire-exterior-verification.md#standing-gfx100s-comparisons)
  reproduces the parent sky and foliage with empty proposal banks. The
  coarse fence keeps coherent crossings. The tested building aperture
  has subtle added horizontal contrast and the fine cables stay soft.
- [Held-out frequency refinement](wire-frequency-refinement.md#standing-gfx100s-comparisons)
  preserves the sky and foliage with empty banks. The innovation fit
  reduces the existing building correction from 3.98 to 2.01 DN16 RGB
  RMS. Coarse fence crossings stay coherent and fine cables stay soft.
- [Directional support windows](wire-segment-support.md#standing-gfx100s-comparisons)
  reduce the building aperture's previous hard-gate correction from
  3.98 to 1.61 DN16 RGB RMS. The sky stays smooth and the coarse fence
  keeps its crossings.
- [Regional wire contrast](wire-regional-amplitude.md#standing-gfx100s-comparisons)
  reduces the building correction from 1.61 to 0.74 DN16 camera-RGB
  RMS. The sky and foliage reproduce the parent. The coarse fence
  retains its crossings, with slightly less contrast in the aperture.
- [Whole-photo patch covariance](scene-patch-covariance.md#standing-gfx100s-comparisons)
  changes the sky by 0.190 DN16 RGB RMS with two-green confirmation.
  The diagonal control has zero sky correction. The coarse fence
  retains its crossings, with soft building wires and leaf details.
- [Covariance checked on separate donors](scene-patch-crossfit.md#standing-gfx100s-comparisons)
  changes the sky by 0.027 DN16 RGB RMS at the natural matched-flat
  strength. The sky stays smooth and the existing coarse crossings
  stay coherent. Thin wires, bracing and leaf subdivisions stay soft.
- [Wider Bayer windows](scene-patch-width.md#standing-gfx100s-comparisons)
  change sky by 0.009 DN16 RGB RMS and coarse fence by 1.477.
  Sky stays smooth and the coarse crossing pattern stays coherent.
  Fine building and foliage details remain soft.
- [Dense nearby Bayer donors](scene-dense-atlas.md#standing-gfx100s-comparisons)
  change sky by 0.016 DN16 RGB RMS and coarse fence by 2.108.
  Coarse crossings stay connected, with soft building and leaves.
- [Phase-paired donor power](scene-phase-power.md#standing-gfx100s-comparisons)
  changes sky by 0.012 DN16 RGB RMS and coarse fence by 1.798.
  The sky stays smooth and existing fence crossings stay connected.
- [Query phase consensus](scene-query-consensus.md#standing-gfx100s-comparisons)
  changes sky by 0.012 DN16 RGB RMS and coarse fence by 1.781.
  The coarse links stay connected and fine building and leaf detail stay soft.
- [Shifted Fourier grids](scene-staggered-phase.md#standing-gfx100s-comparisons)
  change sky by 0.006 DN16 RGB RMS and coarse fence by 1.238 with
  four-grid averaging. The sky stays smooth, the coarse crossings stay
  connected, and fine building and leaf detail stay soft.
- [Joint Fourier support](scene-coherent-fourier.md#standing-gfx100s-comparisons)
  changes sky by 0.012 DN16 RGB RMS and coarse fence by 2.404 with
  joint gating. Sky stays smooth and coarse links remain connected.
  Thin cables and leaf subdivisions remain soft.
- [Neighboring RAW phase](scene-phase-neighbors.md#standing-gfx100s-comparisons)
  changes sky by 0.010 DN16 RGB RMS and coarse fence by 2.312 with
  the across-wire check. The sky stays smooth, coarse crossings
  stay connected, and fine cables and leaf subdivisions remain soft.
- [Pooled center and neighboring phase](scene-pooled-phase.md#standing-gfx100s-comparisons)
  changes sky by 0.009 DN16 RGB RMS and coarse fence by 2.194 with
  the threshold supplement. The sky stays smooth, coarse links
  stay connected and fine foliage stays soft.
- [Separate phase and support](local-wire-gate-support.md#standing-gfx100s-comparisons)
  keeps the main sky smooth and coarse crossings coherent. The support-only
  lift is largest in foliage, where small leaf subdivisions remain soft.
- [Factored luminance correction](local-factored-wire.md#standing-gfx100s-comparisons)
  keeps the overcast sky smooth and coarse crossings coherent. The minimum-gain
  head delivers 0.92 DN16 luminance RMS in the sky and 2.37 in the fence.
  Thin cables, bracing and leaf subdivisions stay soft.
- [Continuing-wire supervision](local-continuing-wire.md#standing-gfx100s-comparisons)
  keeps the overcast sky smooth and the coarse crossings coherent. Thin
  building features and leaf subdivisions remain soft.
- [Signed wire supervision](local-wire-response.md#standing-gfx100s-comparisons)
  preserves the smooth sky and coherent coarse crossings. The full-band control
  softens small leaves and fine transitions. Building bracing and cables remain soft.
- [Repeat and gap losses](local-redraw-stability.md#standing-gfx100s-comparisons)
  leave the overcast sky smooth and the coarse crossings coherent. Fine
  bracing, cables and leaf edges remain soft across the three continuations.
- [Mean and individual redraw losses](local-redraw-average.md#standing-gfx100s-comparisons)
  keep the sky smooth and coarse crossings coherent. Main 160-pixel
  crop changes span 2.54–16.29 DN16 RGB RMS for mean loss versus Local 50k.
- [Aligned-context difference](aligned-context-delta.md#standing-gfx100s-comparisons)
  changes the sky by 0.30 DN16 RMS versus Local 50k. Existing coarse
  crossings stay coherent, with soft cables and foliage.
- [Local 50k guarded precision](local50000-guarded-precision.md#native-crops)
  compares three full-frame precision policies. The guard holds all
  near-saturation RGB16 differences within one DN16 of IEEE FP32.
- [Matched local and spatial 50k EMA](scene-50000-native.md#standing-gfx100s-comparisons)
  retain a smooth sky and clear coarse fence crossings. The sky changes
  by 0.832 DN16 camera RGB RMS between arms.
- [Paired fine-detail continuation](local-paired-continuation.md#standing-gfx100s-comparisons)
  keeps a smooth sky and coherent coarse fence intersections. Building
  wires and foliage remain soft.
- [Local-only 50k EMA](local-50000-scoped.md#standing-gfx100s-comparisons)
  changes the four main crops by 0.050–0.182 DN16 RGB RMS versus
  47.5k. Sky stays smooth and coarse crossings remain coherent.
- [Registered Corpus/local band blend](local-band-mixture.md#standing-gfx100s-comparisons)
  changes the four main crops by 0.792–2.568 DN16 RGB RMS versus
  local 47.5k. The sky is smooth and fine building wires stay soft.
- [Local and spatial 47.5k with frozen blends](green-covariance-refit.md#standing-gfx100s-comparisons)
  keep a smooth sky and coherent coarse crossings. Updating the blend's
  spatial checkpoint changes the four crops by 0.310–1.103 DN16 RGB RMS.
- [Bayer-gated regional damping](scene-mixture-wire-gaps.md#standing-gfx100s-comparisons)
  reproduces the band-limited sky crop. Foliage and coarse fence change
  by 2.300 and 2.789 DN16 camera-RGB RMS. Coarse crossings stay coherent.
- [Corpus 100k with compiled DINO](corpus100k-trt-dino.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings coherent. The four native
  crops differ from IEEE FP32 by 0.186–0.301 DN16 RGB RMS.
- [Corpus 100k FP16 batch replay](corpus100k-fp16-batch.md#standing-gfx100s-comparisons)
  keeps all tile origins fixed. The sky remains smooth and coarse
  crossings stay connected. Building wires and leaf subdivisions stay soft.
- [Corpus 100k overlap sweep](corpus100k-overlap.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings coherent. Overlap 32 changes
  the four native crops by 4.16–9.89 DN16 RGB RMS versus compiled 64,
  with larger changes around lights elsewhere in the full frame.
- [Corpus 100k TensorRT kernel selection](corpus100k-trt-tactics.md#standing-gfx100s-comparisons)
  keeps a smooth sky and coherent coarse crossings. The four native crops
  change by 0.201–0.305 DN16 RGB RMS versus eager FP16.
- [Corpus 100k FP16 cuDNN tuning](corpus100k-cudnn-fp16.md#standing-gfx100s-comparisons)
  keeps a smooth sky and coherent coarse crossings. All four native crops
  differ by at most 0.110 DN16 RGB RMS from ordinary FP16.
- [Corpus 100k FP16 tile transport](corpus100k-device-tiles.md#standing-gfx100s-comparisons)
  reproduces the ordinary FP16 values in all four viewed crops. The sky is
  smooth, coarse crossings are coherent and fine wires and leaves are soft.
- [Band-limited regional refit](scene-mixture-upper-band.md#standing-gfx100s-comparisons)
  changes the sky by 1.41 DN16 camera-RGB RMS and the coarse fence by 6.57
  versus Corpus 100k. Sky stays smooth and coarse crossings stay coherent.
- [Regional endpoint mixture](scene-gated-mixture.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings coherent. The sky and fence
  change by 0.78 and 3.46 DN16 camera-RGB RMS versus Corpus 100k.
- [Full-sampling opposite-view checks](full-sampling-detail-check.md#standing-gfx100s-comparisons)
  keep a smooth sky and coherent coarse crossings in the confined-band mix.
  The unconfined boost visibly adds outlines around leaves and coarse mesh.
- [Complementary Bayer checks](split-bayer-neural.md#standing-gfx100s-comparisons)
  keep the full-input sky smooth and coarse crossings coherent. Quincunx
  half-input guides add visible sky mottle and coarse-fence moiré.
- [Exterior texture covariance](scene-raw-covariance.md#standing-gfx100s-comparisons)
  changes the sky by 0.024 DN16 RGB RMS in the whole-pattern arm. The
  unscaled coefficient lift changes some fence and foliage contrast.
  Coarse crossings are already coherent.
- [Single-direction Bayer fallback](bayer-single-direction.md#standing-gfx100s-comparisons)
  changes foliage by 0.927 DN16 RMS before its spatial check. The checked
  version matches all four prior crops.
- [Missing-signal Bayer phase](bayer-phase-residual.md#standing-gfx100s-comparisons)
  changes the coarse fence by 0.620 DN16 RMS versus the prior rotation.
  Both coarse directions remain coherent and the other three crops match.
- [Local Bayer phase rotation](bayer-local-phase-transfer.md#standing-gfx100s-comparisons)
  changes the coarse fence by 0.209 DN16 RMS with no new crossings. The
  other three main crops reproduce the phase-veto output.
- [Local Bayer deficit checks](bayer-local-deficit.md#standing-gfx100s-comparisons)
  reproduce sky, building and foliage and change the coarse fence by
  0.191 DN16 RMS with the phase veto. Coarse crossings remain coherent.
- [Closer disjoint Bayer donors](bayer-near-donors.md#standing-gfx100s-comparisons)
  change the coarse fence by at most one display code. Sky stays
  smooth and the fine building cables and foliage stay soft.
- [Cross-green carrier agreement](bayer-cross-evidence.md#standing-gfx100s-comparisons)
  finds no eligible exterior proposal in the four main crops. The
  viewed prior fit keeps a smooth sky and coherent coarse crossings.
- [Corpus 100k FP16 tile settings](corpus100k-fp16-throughput.md#standing-gfx100s-comparisons)
  retain the smooth sky and the visible coarse crossings. Larger tiles
  change some clipped light fringes elsewhere in the full-frame output.
- [Corpus 100k TensorRT inference](corpus100k-faster-inference.md#standing-gfx100s-comparisons)
  preserves the visually smooth sky and coarse chain-link crossings in
  the FP16 engine. Fine foliage and building wires stay soft.
- [Disjoint exterior Bayer phase](bayer-phase-quadrature.md#standing-gfx100s-comparisons)
  keeps a smooth sky and both coarse fence directions. Thin building cables
  and leaf details remain soft.
- [Distant Bayer phase gating](bayer-distant-phase-gate.md#standing-gfx100s-comparisons)
  retains smooth sky and both coarse fence directions. Fine building wires
  and foliage remain soft across the near, distant and fixed phase variants.
- [64-pixel Bayer carrier fitting](bayer-carrier-scale.md#standing-gfx100s-comparisons)
  retains both directions of the coarse fence. Sky, building and foliage
  crops reproduce the distant gate pixel for pixel.
- [Shared Bayer phase geometry](bayer-shared-phase.md#standing-gfx100s-comparisons)
  finds support for small spacing shifts in the coarse fence. Its
  intersections stay coherent. Sky, building and foliage match the fixed fit.
- [Exterior Bayer bend estimation](bayer-exterior-bend.md#standing-gfx100s-comparisons)
  slightly changes coarse wire contrast. The other three main crops
  reproduce the fixed fit at display precision.
- [Bend-aligned donor spectra](bayer-warped-spacing.md#standing-gfx100s-comparisons)
  reproduce all four preceding joint-checked crops. The sky stays
  smooth and coarse crossings remain coherent.
- [Local amplitude envelopes](bayer-amplitude-envelope.md#standing-gfx100s-comparisons)
  preserve the visible coarse weave. Checked green and all-color fits
  reproduce the sky, building and foliage at display precision.
- [Adaptive Bayer blending](bayer-phase-shrinkage.md#standing-gfx100s-comparisons)
  keeps the sky visually smooth and the coarse fence coherent. Building
  wires and fine leaves stay soft.
- [Wider Bayer neighborhoods](wide-bayer-neighborhood.md#standing-gfx100s-comparisons)
  keep the sky smooth and coarse fence crossings coherent. Fine building
  wires and foliage remain soft.
- [Competing-wave validation](competing-wave-validation.md#standing-gfx100s-comparisons)
  retains a smooth sky and coherent coarse crossings. Fine building
  lines and foliage stay soft.
- [Directional gap supervision](directional-gap-training.md#standing-gfx100s-comparisons)
  leaves a smooth sky and coherent coarse crossings. Fine foliage and
  building wires remain soft.
- [Matched local and spatial 25k models](scene-full-epoch-25k.md#standing-gfx100s-comparisons)
  show little visible change from 20k in the smooth sky, coarse fence,
  foliage and building details.
- [Matched local and spatial 30k models](scene-full-epoch-30k.md#standing-gfx100s-comparisons)
  retain the smooth sky and coherent coarse crossings. Fine leaf tips and
  building cables stay soft.
- [Matched local and spatial 40k models](scene-full-epoch-40k.md#standing-gfx100s-comparisons)
  keep a smooth sky and coherent coarse crossings. Fine cables and leaves
  stay soft. Spatial 40k changes the coarse fence by 3.571 DN16 RMS versus 35k.
- [Matched local and spatial 35k models](scene-full-epoch-35k.md#standing-gfx100s-comparisons)
  retain the smooth sky and coherent coarse crossings. Fine leaf
  and building details stay soft.
- [Within-window phase localization](local-phase-envelope.md#standing-gfx100s-comparisons)
  keeps the smooth sky and coherent coarse wires. The fine building and
  foliage details remain soft.
- [Learned phase gate mixtures](phase-correction-mixture.md#standing-gfx100s-comparisons)
  retain a smooth sky and coherent coarse crossings. Fine foliage and
  building wires remain soft.
- [Reserved Bayer waveform checks with a local edge](phase-edge-validation.md#standing-gfx100s-comparisons)
  retain coherent coarse crossings and a visually smooth sky. Fine
  building wires and foliage stay soft.
- [Local RAW activity gates](phase-activity.md#standing-gfx100s-comparisons)
  keep the sky smooth and reinforce some existing coarse-fence crossings.
  Fine building lines and foliage remain soft.
- [Bayer phase on local 20k](quiet-parent-phase.md#standing-gfx100s-comparisons)
  keeps the sky smooth and slightly reinforces existing coarse fence texture.
  The fine building wires and foliage stay soft.
- [Matched local and spatial 20k models](scene-full-epoch-20k.md#standing-gfx100s-comparisons)
  keep the sky smooth and both coarse fence directions coherent. Fine
  building lines and leaves remain soft.
- [Indexed Bayer phase and neighbor pairs](compact-spectral-witness.md#standing-gfx100s-comparisons)
  preserve the smooth overcast sky and coherent coarse fence. The additional
  checks leave the fine building lines and foliage soft.
- [Refined weak-wire phase](subbin-spectral-witness.md#standing-gfx100s-comparisons)
  preserves the smooth sky and coarse fence crossings. Fine building
  wires and foliage stay soft.
- [Exact gap supervision and Bayer witnesses](learned-spectral-gaps.md#standing-gfx100s-comparisons)
  retain a smooth sky and coherent coarse crossings across both sets of
  native comparisons. Fine building lines and foliage remain soft.
- [Learned spectral corrections](learned-spectral-detail.md#standing-gfx100s-comparisons)
  match the visually smooth Corpus 100k sky and preserve coarse crossings.
  Fine building detail and foliage stay soft.
- [Surrounding RAW spectral priors](scene-spectrum-detail.md#standing-gfx100s-comparisons)
  keep the sky visually smooth. The unbounded RAW-mean lift adds foliage
  and building grain. Matching the retained phase reduces the added grain.
- [Local and spatial scene context at 15k](scene-full-epoch.md#standing-gfx100s-at-update-15000)
  both keep a smooth sky and visible coarse crossings. Fine building lines
  and foliage remain soft.
- [Corpus 100k FP32 and FP16](corpus100k-mixed-precision.md#standing-gfx100s-comparisons)
  compare the actual full-frame outputs on the sky, building, foliage and coarse
  fence. Both precisions keep the sky smooth and preserve the visible crossings.
- [Exterior-frequency wire colour](query-exterior-colour.md#standing-gfx100s-comparisons)
  reproduces the prior four main comparisons, including the smooth sky and
  coherent coarse fence crossings.
- [Reserved Bayer wire colour](query-signed-colour.md#standing-gfx100s-comparisons)
  preserves the preceding sky, coarse fence, building and foliage pixels.
- [Dense regional scene context](scene-regional-context.md#standing-gfx100s-comparisons)
  retains smooth sky and both coarse wire directions. Raising the full
  preview to 3,072 changes the coarse fence more than the hybrid does.
- [Neighboring Bayer gap localization](query-gap-shoulders.md#standing-gfx100s-comparisons)
  reproduces the previous comparison in all four main crops, including
  the smooth sky and both coarse fence directions.
- [Shared Bayer gap check](query-shared-gap.md#standing-gfx100s-comparisons)
  reproduces the preceding sky, fence, foliage and building pixel for pixel.
  The sky stays smooth and the coarse fence retains both directions.
- [Per-direction wire shape](query-shape-routing.md#standing-gfx100s-comparisons)
  checks both routing policies. The main sky stays smooth and all four main
  crops reproduce the earlier exterior result.
- [Checked donor wire shape](query-donor-bandlimit.md#standing-gfx100s-comparisons)
  reproduces the sky, building, foliage and coarse fence from the
  exterior-donor comparison. The test only changes the left cab.
- [Exterior donor fallback with checked bands](query-donor-composition.md#standing-gfx100s-comparisons)
  preserves all four main crops from the checked-band review. The sky
  is smooth, the coarse diamonds remain visible and fine wires stay soft.
- [Checked Bayer harmonics](query-checked-junctions.md#standing-gfx100s-comparisons)
  leave the sky, building and foliage pixel-identical to the preceding wide
  fit. Both coarse fence directions remain visible, with a small change at crossings.
- [Three-quarter weak amplitude](query-local-gap.md#standing-gfx100s-comparisons)
  reproduces the previous exterior-checked crops. Sky remains smooth
  and both coarse fence directions stay visible.
- [Exterior bent-phase witness](query-exterior-witness.md#standing-gfx100s-comparisons)
  rejects faint building modulation from the unguarded pooled proposal
  and returns all main crops to the wide fit. The sky stays smooth.
- [Scene-contour Bayer aggregation](query-contour-support.md#standing-gfx100s-comparisons)
  leaves the sky, building and foliage at Corpus 100k. The coarse fence
  retains both crossing directions and looks like the wide fit.
- [Local weak-carrier support](query-phase-support.md#standing-gfx100s-comparisons)
  keeps the sky, foliage and building at Corpus 100k. Both coarse fence
  directions remain visible and the deficit check changes them very little.
- [Checked Bayer curvature](query-phase-curvature.md#standing-gfx100s-comparisons)
  keeps the overcast sky, foliage and building at the 100k parent.
  Small frequency shifts preserve both coarse fence directions.
- [Sensor-anchored Bayer fits](query-frequency-consensus.md#standing-gfx100s-comparisons)
  keep the sky, foliage and building at the 100k parent. The two coarse
  fence directions remain visible.
- [Reserved Bayer query search](query-bayer-reserve.md#standing-gfx100s-comparisons)
  returns the same sky and foliage as Corpus 100k. It retains both coarse
  fence directions. The thinnest building cables remain soft.
- [Narrow exterior RAW peaks](donor-peak-prominence.md#standing-gfx100s-comparisons)
  leave the sky pixel-identical and retain both coarse-fence directions.
  Building corrections are smaller and fine cables and foliage stay soft.
- [Local RAW support and exterior phase](green-gap-validation.md#standing-gfx100s-comparisons)
  preserves the overcast sky pixel for pixel. The coarse fence keeps both
  directions, with little change to fine foliage or thin building cables.
- [Full-epoch scene run at update 12,000](scene-full-epoch.md#standing-gfx100s-at-update-12000)
  shows a smooth sky and both coarse wire directions in the matched EMAs.
  Fine leaf tips, brackets and cables remain soft.
- [Full-epoch scene run at update 10,000](scene-full-epoch.md#standing-gfx100s-at-update-10000)
  shows a smooth sky and both coarse fence directions in the matched
  EMAs. Fine leaf margins and building cables remain soft.
- [Full-epoch scene run at update 7,500](scene-full-epoch.md#standing-gfx100s-at-update-7500)
  shows coarse crossings and a smooth sky in both EMAs. Fine foliage
  and building details remain soft.
- [Full-epoch scene run at update 5,000](scene-full-epoch.md#standing-gfx100s-at-update-5000)
  compares both matched EMAs. The sky stays smooth, both coarse crossing
  directions survive, and fine leaf edges and building cables stay soft.
- [Full-epoch scene run at update 2,000](scene-full-epoch.md#standing-gfx100s-at-update-2000)
  compares both matched EMAs. Sky stays smooth, both coarse-fence directions
  survive, and the thinnest building and foliage structures remain soft.
- [Green alias separation and exterior RAW](quincunx-green.md#standing-gfx100s-comparisons)
  keep the sky smooth and both coarse crossing directions visible.
  Dense reconstruction at original strength changes the coarse fence more
  than the calibrated lift. Fine foliage and small cables remain soft.
- [Surrounding RAW strength](context-strength.md#standing-gfx100s-comparisons)
  compares aligned and mirrored whole-frame information. Native output
  changes are small and the main sky remains smooth.
  [Native-green innovation](green-phase-innovation.md#standing-gfx100s-comparisons)
  also retains both coarse crossing directions, with fine foliage and cables soft.
- [Weak-edge teacher and measured-step gate](weak-edge-distill.md#standing-gfx100s-comparisons)
  cover all four main crops against V120 and Corpus 100k. Sky remains smooth
  and coarse crossings are visible. Thin cables and fine foliage remain soft.
- [Paired native luminance correction](paired-luminance-detail.md#standing-gfx100s-comparisons)
  compares the frozen Corpus 100k plus each head against Corpus 100k and V120.
  With both support windows the sky stays smooth, the coarse fence keeps its
  crossings, and thin cables and foliage remain soft.
  [Exact orientation averaging](paired-head-symmetry.md#standing-gfx100s-comparisons)
  gives similar native results across all four main crops.
  [Bayer innovation smoothing](paired-feedback-paths.md#standing-gfx100s-comparisons)
  keeps the sky and coarse fence intact. Cables and foliage remain soft.
  [Separate quiet smoothing](paired-flat-companion.md#standing-gfx100s-comparisons)
  also keeps both coarse crossing directions and a smooth sky.
  [Completed projected repeat heads](paired-shape-stability.md#standing-gfx100s-comparisons)
  keep the sky smooth and coarse fence coherent, with soft thin wires and foliage.
  [Standard repeat endpoint](paired-repeat-stability.md#standing-gfx100s-comparisons)
  shows similar sky and coarse crossings with both repeat-loss weights.
- [V120/V121 primary and full-frame review](v120-v121-primary.md): the general
  baseline, including matched full-frame noise conditioning.
- [V131 20k endpoint](v131-endpoint-quality.md) and
  [V132 20k endpoint](v132-endpoint-quality.md): sky, building, foliage and
  chain-link fence, plus both fine-cab profiles; weak crossings remain unresolved.
- [Matched2k scene-context arms](whole-scene-context-native-review.md): local-only,
  pooled and spatial conditioning, all main regions/both cab profiles actually
  viewed. Main detail stays close to V120; no convincing new fine crossings.
  The [completed64-source study](whole-scene-context-development64.md) adds
  diagnostic/intervention results for these same endpoints; it reuses these
  exact GFX outputs, with no new camera-score claim.
  [Both primary camera panels](whole-scene-context-camera-review.md) now have
  separate completed numerical/native review for these endpoints; full427 photos
  remain pending.
- [Full guided phase review](neural-guided-phase-full-panel.md) and
  [joint-color fine support](joint-fine-colour-support.md): available detail
  experiments with response/tint gains and persistent flat/color costs.
- [Full-corpus control10k midpoint](full-corpus-control10k-review.md): all four
  main regions and both cab profiles/ROIs/JPEGs actually viewed against matched
  V120. Sky smooth, building/foliage soft, coarse fence similar; no convincing
  new fine crossings. This midpoint does not fill the broad camera panels.
  The [six-model execution/raw-EMA follow-up](training-execution-quality.md)
  adds all three77-step profiles and10k raw, with26 boards actually viewed.
  No convincing new crossings; broader endpoint scores remain pending.
- [Completed corpus20k](full-corpus-control20k-review.md): all main regions and
  both cab ROIs/profiles/JPEGs viewed. Sky smooth, foliage/building soft, coarse
  fence similar; no convincing new faithful fine crossings. The separate
  [ADC-bin diagnostic](adc-bin-consistency.md) bypasses these positive-noise
  inputs identically and adds no new GFX image. The [separate full427 and
  known/unseen panels](full-corpus-control20k-primary.md) are complete.
- [Disjoint RAW direction-guide stress](scene-wave-guides.md): the coarse
  fence guide leaves the sky unchanged. Building and foliage changes are
  slight, and the coarse lattice remains visible. The companion cab test
  finds a modulation tradeoff and no clear new crossings.
- [RAW phase profiles](guided-phase-profiles.md): the guided phase-profile
  crop is exactly unchanged from V120 in sky and building. Foliage remains
  soft. The coarse fence has a slight modulation change.
- [Phase-fit shrinkage](guided-phase-fit-shrinkage.md) still gives exactly
  zero correction in sky and building. The coarse fence keeps its existing
  crossings and foliage stays soft.
- [Pooled RAW support](fold-support-pooling.md) reproduces the sky exactly.
  The building changes by 0.42 DN16 RMS, the coarse lattice stays coherent,
  and foliage remains soft.
- [Phase-profile agreement](phase-profile-agreement.md) reduces the
  building correction to 0.166 DN16 RMS. Sky still matches V120, and coarse
  crossings and foliage look similar to the pooled gate.
- [Donor subharmonics](donor-subharmonics.md) revises one coarse-fence
  direction. Its visible crossings look similar. Sky, building, and
  foliage reproduce the earlier pooled results.
- [Long-schedule 20k checkpoint](full-corpus-long20k-native.md) compares
  all four areas with V120 and short 20k. The coarse crossings remain
  visible, and foliage and building details remain soft.
- [Long-schedule 50k checkpoint](full-corpus-long50k-native.md) retains
  the smooth sky and visible coarse crossings. Small building features
  and foliage remain soft against the independent reference.
- [Long-schedule 86k checkpoint](full-corpus-long86k-native.md#native-gfx100s-review)
  retains the smooth sky and visible coarse crossings. Small hardware,
  cables and fine leaves remain soft. [All four ADC-bin modes](full-corpus-long86k-adc.md#standing-gfx-review)
  reproduce those positive-noise outputs exactly.
- [Full-corpus 100k endpoint](full-corpus-long100k.md#native-gfx100s-review)
  compares V120, 86k and 100k on all four main regions and both cab
  profiles. The overcast sky stays smooth and the coarse lattice remains
  coherent. Fine building hardware and foliage stay soft.
- [Expanded scene local-only 12k](expanded-scene-local12k.md#native-crops-and-standing-gfx-scenes)
  compares the new EMA with its 100k parent and V120. The smooth sky and
  coherent coarse lattice hold. Fine building hardware and foliage remain soft.
- [Expanded scene spatial 12k](expanded-scene-spatial12k.md#matched-development-and-standing-gfx-review)
  compares both matched 12k arms with 100k and V120. The sky stays smooth and
  the coarse fence keeps its crossings. Fine hardware and leaves remain soft.
- [Localized spatial 2,400](scene-local-contrast-2400.md#first-endpoint-standing-gfx-review)
  compares the first localized EMA with V120, Corpus 100k and spatial 12k.
  The sky stays visibly smooth and both coarse fence directions survive.
  Thin cables and fine leaves remain soft.
  The [plain local control](scene-local-contrast-2400.md#plain-local-control)
  has the same visible limitations on all four standing crops.
  The [plain spatial control](scene-local-contrast-2400.md#plain-spatial-standing-gfx-review)
  keeps a smooth sky and visible coarse crossings, with soft leaf tips
  and smaller bracket cables.
  The [four-arm comparison](scene-local-contrast-2400.md#matched-standing-gfx-review)
  includes localized local, which keeps the existing coarse crossings
  and smooth sky. Fine foliage and bracket details remain soft.
- [Disjoint RAW patch search](natural-raw-donor-evidence.md#standing-gfx100s-scenes)
  keeps the Corpus 100k crop bytes in all four main contexts.
  The foliage coarse match fails the local fine-detail check.
- [Local wire transmission](mesh-background-transmission.md#standing-gfx100s-checks)
  keeps the existing coarse crossings with a modest contrast change.
  Sky, foliage and building reproduce the respective parent pixels.
- [Preview resolution comparison](scene-preview-scale.md#standing-gfx100s-checks)
  preserves the smooth sky and the two coarse fence directions at 1,024,
  2,048 and 3,072 pixels. Thin cables and fine leaves stay soft.
- [Matched near-ADC continuation](near-adc-bridge-training.md#standing-gfx-scenes)
  compares both 800-update endpoints against 100k and V120. The sky
  stays smooth and the coarse lattice and dark foliage look close to 100k.
  The fixed measurement corrections return the same predictions.
- [Isolated RAW line fit](isolated-raw-line.md#native-detail-and-standing-cameras)
  finds no eligible isolated ridge in any of the four main contexts.
  Both fits return the local-only 2k parent exactly. All four views
  retain the smooth sky, coherent coarse fence, and soft fine detail.
- [Multiple RAW line guides](multiple-raw-line-guides.md#standing-gfx100s-scenes)
  compares two surround searches on the same local-only 2k parent.
  The shoulder check returns the sky, foliage and fence crops exactly.
  It makes a small change to the building crop. The existing coarse
  crossings stay coherent and the fine hardware stays soft.
- [Pooled local line evidence](weak-line-pooled-evidence.md#standing-gfx100s-checks)
  compares continuous, gap and edge fits on the same local-only 2k parent.
  Sky, foliage and coarse fence match that parent exactly. Small building
  corrections leave the fine hardware soft.
- [Joint mesh phase](joint-mesh-phase.md#standing-gfx100s-checks)
  tests a broader bank of two-direction exterior phase proposals.
  All four replays return their local-only 2k parent. The sky stays
  smooth and the existing coarse crossings remain visible.
- [Localized donor mesh](local-donor-mesh.md#standing-gfx100s-checks)
  admits both measured directions on the coarse fence. The extra query
  check rejects the building correction and returns the sky and foliage
  to the local-only 2k parent.
- [Crop-placement mesh review](local-mesh-stability.md#standing-gfx100s-crops)
  keeps the coarse fence correction across 13 overlapping queries. The
  combined fit returns sky, building and foliage to the local-only 2k parent.
- [Wider donor geometry](local-mesh-projective.md#standing-gfx100s-review)
  finds 21 additional coarse-fence tiles supporting the same pair. The
  wider fit accepts perspective and keeps coherent crossings. Sky,
  building and foliage retain the local-only 2k parent.
- [Audited mesh gap support](local-mesh-gap-support.md#standing-gfx100s-review)
  returns every main native crop to its exact wider-donor output with
  crossed checks. The local-deficit ablation slightly reduces part of
  the coarse-fence correction. Sky, building and foliage keep the parent.
- [Distributed Bayer gap audit](local-mesh-distributed-audit.md#standing-gfx100s-review)
  reproduces the column audit on all four main native crops. Both views
  keep the coarse crossings, smooth sky, and the same soft thin braces.
- [Adjacent donors and exterior phase](donor-phase-transport.md#standing-gfx100s-review)
  keep the earlier main-scene crops and show new crossings in the
  separate right fine cab crop. The sky stays smooth and the main
  fence crossings remain visible.
- [Smooth RAW support](smooth-mesh-support.md#standing-gfx100s-review)
  slightly reduces coarse fence contrast. Sky, foliage and building
  retain the same pixels in the smooth and step variants.
- [Side-dependent step fit](mesh-step-continuity.md#standing-gfx100s-review)
  keeps the coarse crossings with mild contrast changes. Sky, foliage
  and building retain their pixels. The direct rear rescale was also viewed.
- The refined foreground-edge check reproduces the packaged adjacent-donor
  pixels in all four main crops, preserving the smooth sky and coarse fence.
  [Refined edge playback](mesh-refined-edge.md#standing-gfx100s-review).
- The finite footprint attenuates the coarse fence by 2.18 DN16 RMS.
  Crossings remain visible, and the sky, building and foliage reproduce
  the adjacent-donor outputs. [Finite-support playback](mesh-shrunk-footprint.md#standing-gfx100s-review).
- The pooled and elliptical audits retain the smooth sky, soft
  building rails and foliage. The half-site ellipse check makes
  a small contrast cut on the coarse fence and keeps its crossings.
  [Native pooled comparisons](mesh-pooled-gap-evidence.md#standing-gfx100s-review).
- Averaging RAW gap proposals and refitting their strength keep the
  sky smooth and the coarse fence crossings visible. The refit gives
  a larger coarse contrast cut. [Native mean and refit comparisons](mesh-averaged-gap.md#standing-gfx100s-review).
- Tapering gives a small reduction in the coarse-fence contrast
  cut relative to the uniform strength refit. The coarse crossings
  stay visible and the sky remains smooth.
  [Tapered refit review](mesh-tapered-strength.md#independent-noise-and-standing-photos).
- Off-grid footprint refinement leaves sky, building and foliage
  pixels identical to the adjacent-donor path. Coarse crossings
  remain visible after a small local contrast cut.
  [Refined footprint review](mesh-refined-footprint.md#standing-gfx100s-review).
- A curved foreground and affine rear contrast preserve the
  adjacent-donor coarse crossings. The sky, foliage and building
  retain their previous pixels. [Native nuisance comparison](mesh-gap-information.md#standing-gfx100s-review).
- Both donor-tint variants match the local audit exactly. The
  sky retains its smooth pixels and the coarse crossings stay visible.
  [Native tint comparison](mesh-donor-tint.md#standing-gfx100s-review).
- [Near-ADC residual comparison](noisy-cfa-residual.md#both-standing-gfx100s-comparisons)
  compares two experimental positive-noise corrections above 86k. The
  sky stays smooth and the coarse fence keeps the same crossings. The
  opt-in bounded correction returns these higher-noise predictions exactly.
  The [coarse color correction](coarse-adc-color.md) also returns them exactly.
- [Oriented RAW support](oriented-raw-support.md) gives the same sky
  pixels. The rectangles make small changes to the building, foliage,
  and coarse fence, with the main crossings still visible.
- [Joint Bayer phase-profile evidence](joint-phase-profile-support.md)
  gives the same sky pixels as V120. The building and foliage stay
  soft and the coarse fence retains its visible crossings.
- [Donor waveform fitting](donor-phase-support.md) reproduces the
  V120 sky. The coarse crossings remain visible with subtle
  modulation changes. The foliage and thin building detail stay soft.
- [Post-validation RAW refits](phase-refit-delivery.md) reproduce the
  V120 sky in linear RGB and show a subtle change in coarse-fence
  contrast. Foliage and thin building detail stay soft.
- [Bounded guide recentering](phase-guide-recenter.md) preserves the
  V120 sky pixels and changes modulation around the coarse crossings.
  Foliage and thin building hardware stay soft.
- [Edge exclusions for guide selection](phase-guide-edge-guard.md)
  activate on the building crop. Sky, foliage and coarse fence keep
  the previous fit.
- [Shared RAW waveform](shared-phase-shape.md) matches the V120 sky,
  preserves visible coarse-fence crossings and leaves foliage and fine
  building hardware soft.
- [Disjoint-donor waveform](donor-waveform.md) matches the V120 sky
  and the independent building fit. Foliage remains soft and coarse
  crossings remain visible.
- [Same-side validation](phase-edge-side.md) activates only on the
  building. Sky matches V120, and foliage and coarse fence reproduce
  the original guarded fit.
- [Bright-side cross-edge validation](asymmetric-phase-evidence.md)
  matches V120 on sky and building. Foliage and the coarse fence
  reproduce the same-side validation fit.
- [RAW guide cross-check](phase-guide-crosscheck.md) matches V120 on sky,
  makes small changes to the building and foliage, and alters local coarse-fence
  modulation. The visible crossings persist.
- [RAW phase drift](phase-drift.md) reproduces the cross-checked sky and
  coarse fence in linear RGB. The small foliage and building shifts
  leave thin details soft.
- [Measured donor geometry](donor-phase-geometry.md) uses the planar
  fallback in all four areas. The sky stays smooth and visible coarse
  crossings remain. The [50k ADC projection](full-corpus-long50k-native.md#calibrated-adc-follow-up)
  also verifies exact bypass on these positive-noise inputs.
- [Opposing donor checks](bracket-phase-geometry.md) reproduce all
  four guarded crops in both orientations. The donor neighborhood
  view shows an interruption in the coarse lattice above the query.
- [Searching surrounding RAW](search-donor-geometry.md) keeps the sky
  identical, retains the coarse crossings and makes small building and
  foliage changes. The coarse fence returns close to V120.
- [Whole-frame donor ranking](screened-scene-donors.md) reproduces its
  matched spectral search on all four main crops. The near-context
  control changes the coarse fence slightly while retaining its crossings.
- [Appearance-first ranking](affinity-first-donors.md) keeps the sky and
  coarse fence identical to V120. Building and foliage detail remain
  soft. The second-direction follow-up reproduces all four outputs.
- [Localized donor validation](localized-donor-validation.md#native-gfx100s-comparisons)
  returns the sky, building and coarse fence to exact V120. Foliage
  changes by 1.223 DN16 RMS and fine leaves stay soft.
- [Full-frame window ranking](scene-window-donors.md#native-gfx100s-review)
  keeps the sky, building and foliage at V120 and avoids the wider
  spectral search's purple/green building bands. The coarse fence
  changes by 8.93 DN16 RMS, with the visible crossings retained.
- [Two-boundary query fit](query-rail-background.md#native-gfx100s-review)
  weakens the purple/green building bands even with the spectral
  guide fixed, reducing correction RMS from 31.55 to 3.92 DN16.
  The full-frame guide arm keeps the sky, building and foliage at
  V120 and retains the visible coarse crossings.
- [Surface-constrained phase averaging](surface-phase-aggregation.md#native-gfx100s-review)
  keeps the same sky, building and foliage outputs with full-frame
  guides. The energy cap reduces added color in the spectral building
  arm and retains the visible coarse-fence crossings.
- [Local phase bounds](local-phase-bounds.md#native-gfx100s-review)
  keep sky, building and foliage at V120 with full-frame guides.
  Both retain the visible coarse crossings. The local-energy
  correction is smaller than the signed peak correction.
- [Flexible query boundaries](flexible-query-edges.md#native-gfx100s-review)
  keep sky, building and foliage at V120 with full-frame guides
  and retain the coarse crossings. With the fixed spectral
  guide, four boundaries reduce the building correction to 2.94 DN16.
- [Nested background screening](screened-query-edges.md#native-gfx100s-review)
  reproduces the unscreened curves on all fixed crops at the
  nominal gate. The sky stays smooth and the coarse crossings persist.
- [Cross-color validation](cross-colour-refit.md#native-gfx100s-review)
  keeps sky at V120 and increases the full-frame coarse-fence correction
  with joint evidence. The visible lattice persists without new crossings.
  Spectral foliage corrections increase without clear recovery of fine leaves.
- The [uniform fundamental fit](wire-envelopes.md#native-gfx100s-review)
  keeps the sky and coarse crossings. The spectral building correction
  falls from 2.94 to 1.46 DN16 RMS relative to V120. Foliage stays soft.
- [Reserved RAW footprints](reserved-wire-footprint.md#native-gfx100s-review)
  keep the sky at V120. The low-margin spectral arm adds a faint building
  modulation. The partner-only arm retains the uniform coarse fence and
  adds no new crossings.
- [Eight-knot footprint transfer](scene-wire-footprint.md#native-gfx100s-review)
  keeps the sky and coarse fence. The spectral foliage correction grows
  slightly, with no clear new leaf detail.
- The [wider donor bank](donor-frequency-bank.md#native-gfx100s-review)
  keeps the sky and coarse crossings. Both reserve rules reproduce
  the original guide fit. Donor-only selection reduces the spectral
  building correction from 2.94 to 1.74 DN16 RMS relative to V120.
- [Shared perspective](shared-projective-phase.md#native-gfx100s-review)
  leaves the sky at V120. Applying the same estimated plane to both
  directions strengthens the coarse-fence correction and adds slight
  mottling, with no clear new crossings. Companion-only transfer keeps
  the coarse-fence result from the planar fit.
- [Narrow wire profiles](finite-wire-profiles.md#native-gfx100s-review)
  keep the sky at V120 and retain the coarse-fence correction when
  focusing on the companion. Replacing the dominant direction with a
  narrow profile softens the coarse modulation. Fine leaves remain soft.
- [Localized frequency search](localized-guide-frequency.md#native-gfx100s-review)
  keeps the sky and visible coarse crossings. The uniform spectral
  fallback strengthens the building correction without clear new detail.
- [Faint ADC follow-up](full427-faint-adc.md) verified that both models return
  their original positive-noise output for this scene.
- [A-only innovation validation](parent-innovation-validation.md) matches
  V120 on sky and weakens the prior analytic fit's building fringe. Foliage
  stays soft and the coarse lattice remains visible.
- [Spatial preview intervention](scene-context-extent.md) changes foliage
  and coarse-fence output when blurring context outside an unchanged RAW tile.
  Sky stays smooth and the existing coarse crossings persist.
- [Trained scene spectral gain](scene-spectral-detail.md) changes the
  fixed sky and coarse fence by less than 0.76 DN16 RMS. The sky stays smooth,
  and fine building and foliage detail remain soft.
- [Spectral gain follow-up](scene-spectral-gain-headroom.md) retains visible
  coarse fence diamonds and a smooth sky. Fine leaves and building metal
  detail remain soft after retuning.
- [Fine green mesh](gfx-green-mesh.md): the separate DSCF3842/3835 test.

The standing main scene is **DSCF3879 ISO6400 / DSCF3880 ISO100**. The low-ISO
capture differs in aperture and moving subjects and is a qualitative reference,
not exact GT. Older sections retain their original captures and status wording;
they are not a live experiment queue. [Current choices](current-model.md).

## Historical gallery and implementation notes

The new [supported-amplitude option](supported-wave-amplitude.md) keeps the
original positive global gate as selection and restores contrast only inside
unchanged reciprocal support. Fresh mesh response rises 26.4% and image RMS
falls 1.0% versus cross; mean/worst added blank RMS rise 42.1%/28.4%. All 256 absent
cases and 64 new photographic controls retain their parents. Full GFX mesh
contrast improves under both priors; nonperiodic texture, support seams, boundary
spill and highlight color remain unresolved. The explicit `detail` mode has
53 inspected native comparisons and complete RGB16 checks. V120 remains the general model recommendation. Detail is now the default
inside the explicitly enabled periodic stage.

## Reciprocal green support

The earlier [reciprocal green-support review](cross-phase-support.md) cuts fresh mean
added blank RMS 89% and its worst case 92% versus wide context, with 9.5% lower
response and 0.8% higher image RMS. Both full-frame mesh priors retain much of the
lattice. The known detached false patch is removed; weak/partial detail and
boundary spill remain. All 256 fresh absent neural cases retain parent values.
The explicit `cross` mode has 37 viewed native comparisons and complete RGB16
audits; it is a stricter support option, not a broad model-quality claim.

## Larger measured RAW contexts

The [guarded wider-context comparison](wide-phase-context.md) includes complete
V143 outputs for DSCF3879 and both DSCF3842 priors, main sky/building/foliage/fence,
fine mesh, both JPEGs, independent ISO100 references and strongest-change controls.
The explicit `wide` option includes a conservative correction-variance floor.
Fresh response/image-error gains accompany more mean blank spill and a smaller
worst tail. All matched and prior-mismatch flat controls retain their parents.

## Connected support and refitting: stronger lattice contrast

The [new complete-frame comparison](sparse-phase-support.md) selects sufficiently
large connected coefficient regions, then refits waves inside them. Both priors
retain main sky/building/foliage/fence, the fine mesh, both camera JPEGs and
independent ISO100 controls. Mesh contrast is stronger but recovery stays soft
and uneven. Wider sky and clipped-highlight maxima remain unchanged. Fresh mean
response/spill improve, with a worse blank-region tail shown explicitly.

## Continuous frequency fitting: clearer fine mesh

The [new full-frame comparison](offgrid-phase.md) refits active waves between FFT
bins before applying the same TV envelope. Both priors retain the standing main
sky/building/foliage/fence, fine mesh, both JPEGs and independent ISO100 controls.
Centred lattice changes are clearer; full-grid changes are smaller and uneven.
The wider sky stays unchanged;
fresh procedural checks show a small texture gain and increased adjacent-blank
spill. This additional explicit option preserves the earlier fixed-bin TV mode.

## TV phase fitting: clearer crossing mesh

The [new complete-frame comparison](edge-phase-envelope.md) smooths local wave
coefficients with TV on the same V143 parents and RAW inputs. The crossing mesh
is clearer under both priors, with both camera JPEGs retained. The wider 2.88MP
sky stays unchanged. Recovery remains soft and patchy; stronger bright-sign
changes include new independent ISO100 controls and measured-CFA diagnostics.
Fresh procedural checks find 48.8% less mean blank spill than Gaussian phase
fitting, with some regressions and slightly higher texture error. Earlier
`complex` and `scalar` modes remain explicit inference options.

## Local phase-aware correction: stronger mesh with less spill

The [new local patch report](local-phase-harmonic-patch.md) compares V1435k,
the global harmonic correction and local RAW evidence at both mesh windows and
both fixed priors, with both camera JPEGs and the main foliage/fence/sky/building.
Independent ISO100 references remain **not exactGT**. The soft lattice remains
visible and often stronger, while new synthetic validation shows less spill into
blank regions. Spill is reduced, not eliminated. Sky, building and foliage
retain parent values in those centred windows. The
[complete-frame tiled comparison](phase-harmonic-inference.md) now covers the
main scene and both fine-mesh priors, with RGB16 verification and a wider sky
check. Window placement changes the correction strength.

## V143 completed5,000: faint gains, real mesh still weak

The [completed trained report](v143-final5000-quality.md) includes native
foliage, larger fence, sky and building crops from DSCF3879/3880, plus both
fine-mesh ROIs/priors and both camera JPEGs from DSCF3842/3835. ISO100/AHD/JPEG
references are qualitative comparators, **not exact GT**. The nominal mesh
remains mostly erased, with weak nearby-prior diagonals and no clear new
lattice recovery. All original5k training, numeric and native reviews are complete. V143 gains
faint/shadow scores and noisy-flat spatial error; V120 was the general recommendation at this review.

## V142 crossed-line data1k: modest numerical gains, soft real detail

The [completed V142 data/native/flat report](v142-crossed-line-pilot.md) gains
faint PSNR and lowers noisy-flat spatial error versus V129. Main foliage
remains painterly, larger fence geometry coherent and sky visually quiet;
there is no clear new fine-detail recovery. DSCF3879 ISO6400 → V142 → independent
DSCF3880 ISO100 f/5.6, **not GT**. These retained512px-context native160 sensor-pixel
crops share+2EV display.
[Source/ROI/checkpoint/conditioning/display metadata](images/v142-crossed-line-v1/manifest.json).

![V142 main foliage native triplet](images/v142-crossed-line-v1/main-foliage-triplet.png)

![V142 main fence native triplet](images/v142-crossed-line-v1/main-chain-link-fence-triplet.png)

Sky32px-block detrended variation is2.7126DN16, below V1203.0905/V1292.8315.
This is descriptive variation, not exact-GT sky error. Noisy-flat spatial RMS
improves, while coarse noisy-flat error stays5.08% above V120 and selected
ADC-only DC bias worsens. V120 remains the general inference recommendation.

## V141 gradient-loss1k: no new visible mesh recovery

The [completed V141 loss/native/flat report](v141-gradient-epsilon-pilot.md)
finds mixed weak-band changes without clear new real-mesh recovery. Foliage
remains painterly, larger fence geometry coherent and sky quiet. These
retained512px-context native160 sensor-pixel crops share+2EV display.
DSCF3879 ISO6400 → V141 → independent DSCF3880 ISO100 f/5.6, **not GT**.
[Source/ROI/checkpoint/conditioning/display metadata](images/v141-gradient-epsilon-v1/manifest.json).

![V141 main foliage native triplet](images/v141-gradient-epsilon-v1/main-foliage-triplet.png)

![V141 main fence native triplet](images/v141-gradient-epsilon-v1/main-chain-link-fence-triplet.png)

Sky32px-block variation is6.85% below V120 and1.67% above matched V129; this is
a descriptive real-image statistic, not exact-GT error. Exact noisy flats have
coarse error near V129 and5.75% above V120. V120 remains the general choice.
No full-frame or broad-camera V141 quality result is claimed.

## V140 standalone1k: near-parent real-photo output

The [completed V140 native/flat review](v140-standalone-pilot.md) finds no clear
new mesh or foliage recovery. Main fence geometry remains coherent and sky
quiet. These retained512px-context native160 sensor-pixel crops share+2EV.
DSCF3879 ISO6400 → V140 → independent DSCF3880 ISO100 f/5.6, **not GT**.
[Source/ROI/checkpoint/conditioning/display metadata](images/v140-standalone-v1/manifest.json).

![V140 main foliage native triplet](images/v140-standalone-v1/main-foliage-triplet.png)

![V140 main fence native triplet](images/v140-standalone-v1/main-chain-link-fence-triplet.png)

The exact-flat and descriptive real-sky checks also remain near V120. No
full-frame, full-camera or broad quality gain is claimed. Existing complete
102MP and other version comparisons below remain intact.

**V120 Small was the general recommendation at this review.** The completed
[fixed-Haar full-frame comparison](v120-v121-primary.md#matched-profile-full-frame-gfx)
now matches older V115/V119 inputs exactly, including all130 variance/CFA/WB/
matrix batches. Rows below: noisy → V115 Small → V120 Small → separate ISO100
reference. Each cell is native160 pixels with shared +2EV and no resizing.
DSCF3879 ISO6400 and DSCF3880 ISO100 f/5.6 differ in aperture, time and moving
subjects; the independent ISO100 exposure is **not GT**.

The [V131/V132 spatial trial](raw-spatial-training.md) queues this six-region
scene and full-frame output, plus the additional DSCF3842/**DSCF3835** green
mesh. Both new full-frame methods use identical32px tile grids; older saved
pipelines retain their recorded grids/profiles with differences labeled.
The [V1311k context review](v131-progress1000-quality.md) is now complete,
with native comparisons below; its original20k worker stopped at the memory reserve.

The [V137 conditioned-global review](v137-global-conditioned-quality.md) is
complete on the four established512px contexts and corrected extra mesh pair,
with saved V120/V129/V136 predictions reused. Native comparisons are below.

![Matched V115/V120 building, fence and neon](images/v120-v121-fixed-Haar-GFX-v1/V115-V120-fixed-Haar-matched-gfx-1.png)

![Matched V115/V120 foliage, platform and sky](images/v120-v121-fixed-Haar-GFX-v1/V115-V120-fixed-Haar-matched-gfx-2.png)

Actually viewed: changes are subtle. Larger fence/building geometry is coherent
and sky quiet; foliage remains painterly and neon markings smear. Matched
V119/V120 and V120/V121 comparisons show no clear large fine-detail recovery.
Same-weight nominal/Haar comparisons also leave these weaknesses unresolved.
Both complete101.996MP outputs and four RGB16 TIFFs verify, including921,600
exact native linear-quantization values. The historical profile is a fixed
comparison convention, not newly verified camera calibration; current automatic
estimation and original nominal outputs remain preserved.
[All comparisons and four triplets](results/v120-v121-fixed-Haar-GFX-v1.json) ·
[Source/ROI/checkpoint/profile/display and actual-viewing receipt](images/v120-v121-fixed-Haar-GFX-v1/manifest.json).

## V124 at20k

The [completed control's native check](v124-final20000-native.md) compares noisy
→ V120 → V12414k → V1256k → V12420k → separate DSCF3880 ISO100/AHD reference,
**not GT**. Native160px cells share512px contexts,+2EV, WB/matrix and nominal
shot0.00128/read6.5536e−6. All four contexts were actually viewed. Foliage stays
painterly, fence diamonds coherent, building detail soft and sky quiet; no clear
new fine-detail recovery appears.

![V12420k foliage and saved controls](images/v124-final20000-native-v1/main-foliage-comparison.png)

![V12420k coarse chain-link fence](images/v124-final20000-native-v1/main-chain-link-fence-comparison.png)

[Sky](images/v124-final20000-native-v1/main-overcast-sky-comparison.png) ·
[Building](images/v124-final20000-native-v1/main-building-detail-comparison.png) ·
[Extra mesh and both JPEGs](gfx-green-mesh.md#v124-at20k) ·
[Checkpoint/source/ROI/noise/display metadata](images/v124-final20000-native-v1/manifest-v1.json).
This is a complete training checkpoint with limited native support. Full photo/
camera/color/full-frame qualification and matched V12520k comparison remain
queued; unequal budgets/backends do not isolate mean-loss quality.

## V125 at6k

The [latest progress review](v125-progress6000-quality.md) compares noisy → V120
→ saved V1252k → V1254k → V1256k → independent DSCF3880 ISO100/AHD, **not GT**.
All cells retain native160 pixels,512px contexts,+2EV and the same nominal
shot0.00128/read0.0000065536. All four contexts are viewed: foliage remains
painterly, coarse fence geometry coherent, building edges soft and sky quiet.
There is no clear new fine-detail recovery.

![V1256k foliage with saved controls](images/v125-progress6000-quality-v1/main-foliage-comparison.png)

![V1256k chain-link fence with saved controls](images/v125-progress6000-quality-v1/main-chain-link-fence-comparison.png)

[Sky](images/v125-progress6000-quality-v1/main-overcast-sky-comparison.png) ·
[Building](images/v125-progress6000-quality-v1/main-building-detail-comparison.png) ·
[Extra mesh and both camera JPEGs](gfx-green-mesh.md#v125-at6k) ·
[Checkpoint/ROI/noise/display metadata](images/v125-progress6000-quality-v1/manifest-v1.json).
V120 remains selected; V125's original20k training continues.

<a id="v125-at4k"></a>
The [earlier4k comparison](v125-progress4000-quality.md#real-gfx-detail) and its
original images/receipts remain preserved.

## V125 at2k

The [V125 progress review](v125-progress2000-quality.md) adds native comparisons
of all four established512px contexts. Columns: noisy → V120 → V1252k/20k EMA
→ independent DSCF3880 ISO100/AHD reference, **not GT**. Native160px cells share
+2EV, WB/matrix and nominal shot`.00128`/read`6.5536e−6`; this differs from the
fixed-Haar full-frame profile above.

![V125 main GFX foliage](images/v125-progress2000-quality-v1/main-foliage-comparison.png)

![V125 main GFX chain-link fence](images/v125-progress2000-quality-v1/main-chain-link-fence-comparison.png)

Actual viewing finds no clear new foliage/fence recovery: foliage stays
painterly, larger geometry coherent and sky smooth.
[Sky](images/v125-progress2000-quality-v1/main-overcast-sky-comparison.png) ·
[Building](images/v125-progress2000-quality-v1/main-building-detail-comparison.png) ·
[Corrected DSCF3842/DSCF3835 fine mesh and both camera JPEGs](gfx-green-mesh.md#v125-at2k) ·
[Source/ROI/checkpoint/noise/display metadata](images/v125-progress2000-quality-v1/manifest-v1.json).
The eight-photo training-monitor gain is mainly highlights; faint texture
regresses on separate retained contexts. V125's original20k run continues.

## V131 retained1k progress

The [completed progress review](v131-progress1000-quality.md) shows no clear
new foliage/fence recovery. Columns: noisy → V120 → V131 progress1k/20k →
independent DSCF3880 ISO100/AHD reference, **not GT**. Native160px cells share
512px contexts,+2EV, WB/matrix and nominal shot`.00128`/read`6.5536e−6`.
This profile differs from the fixed-Haar full-frame comparison above.

![V131 main GFX foliage](images/v131-progress1000-quality-v1/main-foliage-comparison.png)

![V131 main chain-link fence](images/v131-progress1000-quality-v1/main-chain-link-fence-comparison.png)

All four contexts were actually viewed, including
[sky](images/v131-progress1000-quality-v1/main-overcast-sky-comparison.png) and
[building](images/v131-progress1000-quality-v1/main-building-detail-comparison.png).
Foliage remains painterly, larger geometry coherent and sky quiet. The
[corrected DSCF3842/DSCF3835 mesh with both camera JPEGs](gfx-green-mesh.md#v131-retained1k-progress)
also shows no clear new lattice recovery. V131 retains V120's architecture;
Both full20k [V131](v131-endpoint-quality.md) and [V132](v132-endpoint-quality.md)
endpoints now have independent audits and completed native views of all four
main contexts plus the cab pair/JPEGs. Foliage remains soft and fine crossings
missing. The [native512 nuisance ablations](neural-nuisance-context512.md)
do not resolve those weaknesses.
[Source/ROI/checkpoint/noise/display metadata](images/v131-progress1000-quality-v1/manifest-v2.json).

## V137 conditioned-global pilot

The [completed matched1k review](v137-global-conditioned-quality.md) shows no
clear large foliage/fence recovery. Columns: noisy → V120 → V1291k → V1361k →
V1371k → separate DSCF3880 ISO100/AHD reference, **not GT**. Native160px cells
share512px contexts,+2EV, WB/matrix and nominal shot`.00128`/read`6.5536e−6`.
This context profile differs from the fixed-Haar full-frame comparison above.

![V137 main GFX foliage](images/v137-global-conditioned-quality-v1/main-foliage-comparison.png)

![V137 main chain-link fence](images/v137-global-conditioned-quality-v1/main-chain-link-fence-comparison.png)

All four contexts were actually viewed, including
[sky](images/v137-global-conditioned-quality-v1/main-overcast-sky-comparison.png) and
[building](images/v137-global-conditioned-quality-v1/main-building-detail-comparison.png).
Foliage remains soft/painterly, larger geometry coherent and sky quiet.
Stronger query/key adaptation and a small faint-ADC gain coexist with tiny
ordinary/shadow regressions and no clear new real-detail recovery. The
[corrected extra mesh](gfx-green-mesh.md#v137-conditioned-global-pilot) remains
weak. V120 was the general recommendation at this review; no new full-frame result is
claimed. [Source/ROI/all four checkpoint hashes/noise/display metadata](images/v137-global-conditioned-quality-v1/manifest.json).

## V136 global-attention pilot

The [completed matched1k review](v136-global-attention-quality.md) shows no clear
large foliage/fence recovery. Columns: noisy → V120 → V1291k → V1361k → separate
DSCF3880 ISO100/AHD reference, **not GT**. Native160px cells share512px contexts,
+2EV, WB/matrix and nominal shot`.00128`/read`6.5536e−6`. This context review
uses a different profile from the fixed-Haar full-frame comparison above.

![V136 main GFX foliage](images/v136-global-attention-quality-v1/main-foliage-comparison.png)

![V136 main chain-link fence](images/v136-global-attention-quality-v1/main-chain-link-fence-comparison.png)

All four contexts were actually viewed, including
[sky](images/v136-global-attention-quality-v1/main-overcast-sky-comparison.png) and
[building](images/v136-global-attention-quality-v1/main-building-detail-comparison.png).
Foliage remains soft/painterly, larger geometry coherent and sky quiet.
The [corrected DSCF3842/DSCF3835 fine mesh](gfx-green-mesh.md#v136-global-attention-pilot)
also remains weak. The pilot has tiny mean gains over matched V129, with mixed
local detail; V120 was the general recommendation at this review. This is not a new
complete-frame result. [Source/ROI/checkpoint/noise/display metadata](images/v136-global-attention-quality-v1/manifest.json).

<a id="v124-at-14000-updates"></a>
The [earlier14k progress comparison](v124-progress14000.md) and original images/
receipts remain preserved; its full four-CFA scores differ from the RGGB subset
in the newer20k native check.

## V122/V123 completed frequency trial

The [completed20k frequency trial](v122-v123-quality.md) shows no large new
foliage/fence recovery. Both complete101.996MP outputs and all six native
regions were reviewed. Rows: noisy → V122 adapter-only → V123 joint → separate
DSCF3880 ISO100 reference, **not GT**. Columns cover building/fence/neon and
foliage/platform/sky. Native160px cells share nominal conditioning,+2EV and
WB/matrix. V122 versus V123 is a matched model comparison.

![Frequency trial building, fence and neon](images/v122-v123-quality-v1/V122-V123-matched-gfx-1.png)

![Frequency trial foliage, platform and sky](images/v122-v123-quality-v1/V122-V123-matched-gfx-2.png)

Foliage stays painterly and saturated sign details smear. The larger fence is
coherent; the [extra3842/3835 fine mesh](gfx-green-mesh.md#v122v123-completed-frequency-trial)
remains weak at both fixed profiles. Older V115/V117 GFX controls use a different
Haar profile and are explicitly labeled pipeline comparisons. V120 remains the
general recommendation. [Source/ROI/weights/noise/display metadata](images/v122-v123-quality-v1/manifest.json).

## V130 FP32 training pilot

The [completed matched1,000-update trial](training-precision-pilot.md) slightly
improves selected synthetic faint-ADC bands but shows no clear large real-photo
recovery. Columns: noisy → V120 → V129 BF16 → V130 FP32 → separate DSCF3880
ISO100 reference, **not GT**. Native160px cells share512px contexts,+2EV,
WB/matrix and nominal shot0.00128/read0.0000065536.

![V130 foliage comparison](images/v130-fp32-pilot-quality-v1/main-foliage-comparison.png)

![V130 chain-link comparison](images/v130-fp32-pilot-quality-v1/main-chain-link-fence-comparison.png)

Foliage remains painterly and the larger fence coherent; candidate/control
differences are subtle. The [extra DSCF3842/DSCF3835 mesh](gfx-green-mesh.md#v130-fp32-training-pilot)
also remains weak under both profiles. All28 comparison boards were actually
viewed. [Source/ROI/checkpoint/conditioning/display metadata](images/v130-fp32-pilot-quality-v1/manifest.json).

## V129 curated-data pilot

The [completed1,000-update data pilot](reviewed-detail-training-pilot.md) shows
no useful visible recovery after adding the reviewed27-region data. Native160px
columns: noisy → V120 → V126 control → V129 → separate DSCF3880 ISO100 reference,
**not GT**. All methods share512px contexts, WB/matrix, noise profile and+2EV.

![V129 foliage comparison](images/v129-data-pilot-quality-v1/main-foliage-comparison.png)

![V129 chain-link comparison](images/v129-data-pilot-quality-v1/main-chain-link-fence-comparison.png)

Foliage remains painterly; the larger fence is coherent without a clear new
detail gain. Both corrected3842/3835 fine-mesh regions were also inspected under
[both fixed profiles](gfx-green-mesh.md#v129-curated-data-pilot). Exact source,
ROI, checkpoint and display settings are in the [manifest](images/v129-data-pilot-quality-v1/manifest.json).

## V128 completed feature-loss pilot

The [completed1,000-update feature-loss trial](v128-feature-pilot-quality.md)
shows no useful new foliage/fence recovery. Columns: noisy → V120 → V126 control
→ V128 → separate DSCF3880 ISO100 reference, **not GT**. Native160 crops share
the fixed nominal-profile512px contexts, +2EV, WB/matrix and noise inputs.

![Completed V128 foliage comparison](images/v128-feature-pilot-quality-v1/main-foliage-comparison.png)

![Completed V128 chain-link-fence comparison](images/v128-feature-pilot-quality-v1/main-chain-link-fence-comparison.png)

Fine foliage remains painterly; the larger fence pattern stays coherent. The
[corrected3842/3835 fine mesh](gfx-green-mesh.md#v128-feature-loss-pilot) also
remains weak under both fixed profiles. All28 comparison boards were actually
viewed, and every published native cell passes independent pixel checks.
[Checkpoint/source/ROI/conditioning/display metadata](images/v128-feature-pilot-quality-v1/manifest.json).

## V126/V127 completed shadow pilot

The [completed1,000-update matched pilot](reviewed-shadow-pilot-quality.md)
shows no clear useful foliage/fence improvement. Columns: noisy → V120 → V126
control → V127 shadow arm → independent DSCF3880 ISO100 reference, **not GT**.
These use the same nominal-profile512px contexts, native160 cells and +2EV
display. Shot/read are`.00128/6.5536e−6`; WB/matrix and pixels are shared.

![Completed V126/V127 foliage comparison](images/reviewed-shadow-pilot-quality-v1/V127-main-foliage-comparison.png)

![Completed V126/V127 chain-link-fence comparison](images/reviewed-shadow-pilot-quality-v1/V127-main-chain-link-fence-comparison.png)

Fine foliage stays painterly. The additional
[DSCF3842/DSCF3835 fine mesh](gfx-green-mesh.md#v126v127-shadow-data-pilot)
also remains weak under both fixed profiles. V120 was the general recommendation at this review.
[Checkpoint/source/ROI/profile/display metadata](images/reviewed-shadow-pilot-quality-v1/manifest.json).

## V123 midpoint: retained nominal-profile contexts

The [9,000-update V123 review](v123-midpoint-quality.md) adds four512px contexts
under the original nominal ISO6400 prior, reusing V120/V121 controls. Columns:
noisy → V120 → V121 → V1239k EMA → independent ISO100 reference, **not GT**.
Cells are native160px, shared +2EV/WB/matrix, without resizing. These use
shot`.00128`/read`6.5536e−6`, separate from the full-frame Haar comparison above.
Fine foliage remains soft, with no clear large recovery gain.

![V123 midpoint foliage, nominal-profile inputs](images/v123-mid9000-v1/main-foliage-comparison.png)

![V123 midpoint chain-link fence, nominal-profile inputs](images/v123-mid9000-v1/main-chain-link-fence-comparison.png)

Both extra [DSCF3842/3835 mesh regions](gfx-green-mesh.md#v123-at-9000-updates)
also remain weak under both fixed profiles. V123's original20k run is complete;
full endpoint numerical and selected native review is now
[complete](v122-v123-quality.md). The current recommendation stays V120.

## Tiny/Small alternatives

The older matched Haar-profile V114 Tiny/V115 Small boards remain useful alternatives.
Both have complete101.996MP FP32 blended outputs and verified linear/sRGB RGB16
exports. These new boards compare all six fixed regions at native160 pixels,
with shared +2EV/WB/matrix and no resizing. Rows: noisy, Tiny, Small, separate
ISO100 reference. DSCF3879 ISO6400 and DSCF3880 ISO100 f/5.6 differ in aperture,
time and moving subjects; ISO100 is an approximate reference, **not GT**.

![Full-frame building, fence and neon: noisy, Tiny, Small and ISO100 reference](images/v114-v115-quality/matched-gfx-1.png)

![Full-frame foliage, platform and sky: noisy, Tiny, Small and ISO100 reference](images/v114-v115-quality/matched-gfx-2.png)

Both retain coherent mesh/building edges and suppress sky noise. Fine foliage
remains painterly, neon markings smear and small surface/lattice detail is weak.
Tiny/Small native differences are small; these are useful current examples,
not evidence of a large real-photo improvement. [Complete quality comparison](v114-v115-quality.md) ·
[Source/ROI/checkpoint/noise/display receipts](images/v114-v115-quality/manifest.json).

All four TIFF hashes/shapes/dtypes pass;921,600 channel values in the twelve
retained ROIs exactly match FP32-to-linear-RGB16 quantization. Ordered FP32
inference/blending observations are116.57s/101.66s; different warmup/workspace
states prevent a speed ranking. Quality remains the priority before speed work.

## Additional fine green mesh case

V120/V121 also retain their completed nominal-profile full-frame outputs, independently
audited primary panels and actually viewed saved comparisons. Their
[matched nominal-profile six-region boards](v120-v121-primary.md#completed-local-and-native-review)
show coherent larger fence/building edges but soft foliage/neon detail, with
no clear large V121 real-detail gain. Those original outputs fall back to the
nominal ISO prior, while older outputs use the input-Haar profile. The additional
fixed-profile operators above close the matched model comparison. The
[explicit original profile labels](endpoint-quality-review.md#material-selection-and-gfx-conditioning)
preserve the pipeline difference.

The [DSCF3842/DSCF3835 comparison](gfx-green-mesh.md) adds the fine green
chain-link fence beside the red train's cab, with both straight-out-of-camera
JPEGs. V112, V114, V115 Small and V117 largely lose its fine lattice under the
disclosed nominal ISO6400 prior; this exposes a weakness that the larger mesh
in the existing standing case does not resolve. RawNIND pre-upsampled retains
more directional texture, without clearly recovering the reference lattice.

Using one fixed input-only profile from nearby DSCF3879 makes more diagonal
texture visible in V114/V115 on the same saved context, with substantial fine
lattice loss remaining. This is a conditioning comparison with reused nominal
controls, not a newly trained model. The shared +4EV example below is native160px:
camera JPEG → noisy → V114 nominal → V114 nearby profile → independent ISO100
AHD → ISO100 camera JPEG, with both ISO100 references **not GT**.

![Matched V114 nominal/nearby-profile fine green mesh](images/gfx-green-mesh-profile-transfer-v1/V114-fine-green-mesh-right-4EV.png)

[Both regions, V115, triplets and conditioning evidence](gfx-green-mesh.md#fixed-nearby-capture-profile).

The [completed V120 mesh comparison](gfx-green-mesh.md#v120-after-correcting-the-paired-data-mix)
adds the corrected-paired32 continuation after20k updates. At either fixed
profile it shows no clear fine-lattice recovery gain over V115 or V119; the blue
point and substantial mesh loss remain. Two native triplets and both matched
three-model boards are published. V120's broader numerical and complete-frame
comparisons are complete with their profile limits. The
[completed V121 mesh review](gfx-green-mesh.md#v121-after-adding-the-fourteen-region-bank)
also shows no clear gain at either matched profile. The [complete V119 quality review](v119-quality.md)
now documents its photo gains and camera/color regressions.

A [saved-array green-phase diagnostic](green-phase-spectrum.md) finds matching
diagonal frequency peaks in both measured RAW greens that V115/V119 strongly
attenuate. This supports the visible mesh loss; it is not a new restoration or
an exact-reference quality measurement.

![Fine green mesh, camera controls and all five methods](images/gfx-green-mesh-20231231-v1/comparison-2EV.png)

The original five-method board above uses the nominal prior and +2EV display.
All its cells are native160 crops from one768px context,
input-only integer coordinate matching and no resizing or warp. The ISO100
f/5.6 frame was taken46s earlier; its AHD output and camera JPEG are independent
qualitative references, **not GT**. These context comparisons supplement the
existing six full-frame regions. [Sources, noise and checkpoint metadata](images/gfx-green-mesh-20231231-v1/manifest.json).

## Completed V119 cleaned-data comparison

Rows are noisy,V115 Small,V119 Small,and the independent ISO100 reference.
All cells are native160px sensor crops from complete blended102MP outputs,
with the same+2EV/WB/matrix and no resizing. The ISO100 exposure remains
**approximate, not GT**.

![V115/V119 building, chain-link fence and neon](images/v119-quality-v1/V115-V119-matched-gfx-1.png)

![V115/V119 foliage, platform boundary and sky](images/v119-quality-v1/V115-V119-matched-gfx-2.png)

Native differences are small: fence/building geometry stays coherent, sky
smooth, foliage waxy and fine neon/platform detail soft. All three V119 parent
comparisons were viewed. Its photographic PSNR gain over V115 coexists with
known-camera and ADC-color regressions; these regions show no large real-photo
gain. [Complete metrics and native triplets](v119-quality.md) ·
[Source/ROI/checkpoint/noise/display metadata](images/v119-quality-v1/manifest.json) ·
[V117/V119 regions1–3](images/v119-quality-v1/V117-V119-matched-gfx-1.png) ·
[regions4–6](images/v119-quality-v1/V117-V119-matched-gfx-2.png).

Both V119 RGB16 outputs and460,800 retained-ROI channel values verify. Its
163.09s FP32 interval is an observation with separate warmup/workspace state,
not a speed ranking. Quality and100MP/10s remain open goals.

## Completed V117/V118 comparison

[V117](v117-v118-quality.md) is a useful single-view photo-score option at
37.04408dB, with slightly lower camera means and higher ADC bias than V114.
Rows below are noisy, V114, V117 and the separate ISO100 reference. Every cell
is an unchanged160px sensor crop from a complete blended102MP output, with the
same source/ROI/+2EV/WB/matrix. ISO100 remains **approximate, not GT**.

![V114/V117 full-frame building, fence and neon](images/v117-v118-quality/V114-V117-gfx-1.png)

![V114/V117 full-frame foliage, platform and sky](images/v117-v118-quality/V114-V117-gfx-2.png)

All three pairwise V114/V117/V118 comparisons were viewed. Geometry and sky
remain coherent; foliage stays waxy and saturated sign/platform detail soft.
No clear real-photo gain appears in these regions. The band term in V118 lowers
weak natural response against its control and worsens the ADC tail despite a
small analytic eight-pixel gain, so it stays off for further quality work.
[Matched V117/V118 regions1–3](images/v117-v118-quality/V117-V118-gfx-1.png) ·
[regions4–6](images/v117-v118-quality/V117-V118-gfx-2.png) ·
[Source/ROI/checkpoint/noise/display receipts](images/v117-v118-quality/manifest.json).
All four new TIFFs and921,600 retained-ROI RGB16 values verify. The112.94/95.39s
FP32 intervals are separate timing observations; warmup/workspace differences
prevent a speed ranking. Quality and100MP/10s remain open goals.

## Fixed Tiny/Small output mean

The [completed V115/V117 mean study](fixed-tiny-small-mean.md#standing-gfx-scene)
compares all six unchanged native regions against both components. Averaging
their retained FP32 full-frame crops leaves foliage painterly and blue neon
markings flat, with no clear qualitative gain. Its numerical scores are an
intermediate tradeoff; current useful single-model galleries remain above.

## Completed V116 data comparison

The [V116 full review](v116-quality.md) adds the fine-source/reviewed-mask
recipe with the same Tiny architecture and matched20k budget. Rows below are
noisy, V114, V116 and the separate ISO100 reference. All cells are native160px
crops from complete blended102MP frames, with common+2EV/WB/matrix.

![V114/V116 full-frame building, fence and neon](images/v116-quality/matched-gfx-1.png)

![V114/V116 full-frame foliage, platform and sky](images/v116-quality/matched-gfx-2.png)

Both preserve coherent fence/building structure and a smooth sky. Foliage stays
waxy and neon/platform detail soft; no clear visual improvement appears here.
V116's analytic eight-pixel carrier gain rises, but full-photo/unseen-CFA means
are slightly lower, broad weak natural-detail gain is unchanged and the ADC
color tail is worse. V114 has the better balance within that comparison; the
current general recommendation is the later V120 Small continuation.
ISO100 remains **approximate, not GT**. [Source/ROI/noise/weights/display receipts](images/v116-quality/manifest.json).
Both V116 TIFFs and all six retained native ROIs pass RGB16 checks. Its113.86s
FP32 interval is a separate timing observation, not a controlled speed gain.

## V114 eight-view context comparison

The [completed fixed24 V114 pilot](v114-eight-view.md) adds all six native GFX
regions. Rows are noisy, V104 eight views, V112 eight views, V114 single, V114
eight views, stronger RawNIND and the separate ISO100 reference. Columns: sky,
building, foliage, fence, neon, platform. All cells are unchanged160px crops
from512px contexts, with shared +2EV/WB/matrix; these are not full-frame
eight-view outputs. ISO100 remains approximate, **not GT**.

![Six native GFX regions with V114 single/eight-view and earlier controls](images/v114-dihedral8-pilot/gfx.png)

Sky and mesh/building geometry remain coherent. Foliage stays painterly and
neon markings smear; differences between V114 single/eight views and V112 eight
views are modest. The complete pilot improves material and selected camera
PSNR, with slightly higher selected color bias and lower spatial variation.
[Source/ROI/weights/noise/display receipts](images/v114-dihedral8-pilot/gfx.json).
Full V114 eight-view panels,102MP export and timing remain unmeasured.

## V112 and released RawNIND full-frame references

The following explicitly labeled comparison retains V104/V112 and both released
RawNIND variants at the same six regions. Learned methods retain more regular
mesh while foliage and saturated-sign structure remain soft.

![Complete-frame V104,V112,half/pre-upsampled RawNIND and independent ISO100 reference](images/v112-fullframe/comparison.png)

All36 native 160 cells were viewed, with common+2EV and no resizing. All twelve
underlying noisy/reference float arrays match exactly; one common preview is
used across CPU/GPU runs. [Source/ROI/weights/noise/display and preview provenance](images/v112-fullframe/manifest.json).
The separate ISO100 f/5.6 exposure is a qualitative reference, **not GT**.
V112's linear/sRGB RGB16 TIFFs are rehashed/reopened; the original exporter
checked33 decoded full-width rows per file against floats. FP32 inference/
blending takes167.51s, tile512/overlap64/B4. [Completed full-frame receipt](results/v112-fullframe-review-v1.json).

The [earlier six-context V104/V111/V112 comparison](images/v112-quality/gfx/comparison.png)
remains separately labeled, with its [original metadata](images/v112-quality/gfx/manifest.json).

## V112 eight-view context comparison

The [eight-view V112 comparison](v112-eight-view.md) improves all twelve
fixed photographic cases and both selected adverse camera crops. On the standing
GFX scene, native changes remain small: foliage and saturated sign detail stay
soft; sky and building/fence geometry remain coherent.

![Six GFX contexts: noisy, V104 eight views, V112 single/eight views, stronger RawNIND, separate ISO100 reference](images/v112-dihedral8-pilot/gfx.png)

All36 cells are native160 pixels from512px contexts, with common+2EV, WB and
matrix. Columns: sky, building, foliage, chain-link fence, neon, platform boundary.
DSCF3880 ISO100 f/5.6 remains an independently demosaiced qualitative reference,
**not GT**. These are context restorations; complete102MP eight-view V112 exports
and timing are unmeasured. [Source/ROI/checkpoint/noise/display receipts](images/v112-dihedral8-pilot/gfx.json).

## Eight-view full-frame reference

The optional [eight-view V104 full-frame review](dihedral-fullframe.md) now adds
all six fixed regions from its completed 102MP RGB16 export, alongside V104,
V112 and the stronger RawNIND reference. Single/eight-view changes look small;
fine foliage and saturated-sign detail remain soft. Its two TIFFs, sampled color
consistency and all 36 native cells are verified. The recorded FP32 inference/
blending interval is 885.93s; [full quality panels and independent audit](dihedral-quality.md)
are now complete. Fine-detail and ADC color weaknesses remain documented.

![RGB16 full-frame foliage/fence: noisy, V104 single/eight, V112, stronger RawNIND and separate ISO100 reference](images/v104-dihedral8-fullframe/comparison-1.png)

These restored cells all use camera-RGB16 exports, common +2EV and no resizing.
They are separate from the unquantized crop gallery above and earlier 512-pixel
[pilot context comparison](dihedral-quality.md#standing-gfx-scene).

## Other complete full-frame references

The [stronger released RawNIND reference now has a complete frame](rawnind-fullframe.md),
with the same CFA-channel calibration and all six native regions. Its blue-sign
grid is reduced relative to half; V104 retains more regular fence wires and
fine foliage remains soft across methods.

![V104 and both released RawNIND references, full-frame native crops](images/gfx-strong-fullframe/comparison.png)

[All eighteen triplets, common previews and metadata](images/gfx-strong-fullframe/manifest.json).
The separate ISO100 capture remains a qualitative reference, not GT. The earlier
V102/V104 comparison and its complete exports remain below.

![Six native GFX regions: noisy,V102,V104,RawNIND and independent ISO100 reference](images/gfx-v102-v104-fullframe/comparison.png)

Rows: noisy Malvar, V102, V104, RawNIND half with input-only CFA-channel gain,
independent ISO100 f/5.6 reference. Each cell is **160×160 native sensor pixels**,
never resized. Crops come from complete 101.996MP IEEE FP32 blended outputs,
with tile512/overlap64/B4, before RGB16 encoding. All 30 native cells were
viewed at original resolution; shared noisy/reference pixels match exactly.
Open the original PNG at 100%; a browser may fit it to the window.

The final row is a separately captured and independently demosaiced qualitative
reference, **not GT**. Aperture, motion, LED scan and exposure differ; it has no
pixelwise quality score. Shared conditioning is shot .0014635775921166604,
read variance 1.0715704128646712e-6, display ×4 (+2EV), using the noisy capture's
WB/matrix. PNGs are RGB8 previews of float output.
[All 18 triplets and source/ROI/checkpoint/noise/display metadata](images/gfx-v102-v104-fullframe/manifest.json).

![V104 full-frame foliage: noisy, restored and separate low-ISO reference](images/gfx-v102-v104-fullframe/V104-foliage.png)

![V104 full-frame fence: noisy, restored and separate low-ISO reference](images/gfx-v102-v104-fullframe/V104-chain-link-fence.png)

Foliage retains broad leaf shapes while losing fine surface detail. Fence
geometry is clearer than RawNIND; bright blue/neon and platform edges remain
rounded or filled. The separate f/5.6 capture has different optical detail.
Three resized full-frame overviews were also viewed: scene geometry is coherent,
while native detail must be assessed from the unchanged crops above.
[V102 overview](images/gfx-v102-v104-fullframe/V102-overview.png) ·
[V104 overview](images/gfx-v102-v104-fullframe/V104-overview.png) ·
[RawNIND overview](images/gfx-v102-v104-fullframe/RawNIND-overview.png).

All six linear/sRGB RGB16 TIFFs were completely rehashed and reopened as
8746×11662×3 uint16, 16 bits/channel. The original exporter also checked sampled
decoded rows against supplied floats; this is an export-path check rather than
a whole-image learned-precision bound.

| Method | Full-frame inference/blending, seconds | Peak CUDA allocation, GB |
| --- | ---: | ---: |
| V102 | 168.20 | 3.37 |
| V104 | 168.73 | 3.36 |
| RawNIND channel | 17.40 | 1.77 |

Settings: IEEE FP32, tile512/overlap64/B4, 520 tiles, channels-last. These
shared-machine observations exclude RAW decoding, model loading and writes.
They do not meet 100MP/10s; no speed optimization is claimed. Artifacts are in
`/mnt/external/demosaic/v102-reviewed-corpus-fullframe-20261023-v1/`.
The original controller and worker exited successfully.
[Full-frame audit, hashes and original export receipts](results/v104-reviewed-corpus-fullframe-v1.json).

## V111 final20k context comparison

The [current fusion-gate diagnostic](fusion-gate-quality.md#standing-gfx-scene-and-the-next-capacity-test)
also compares V104/V111 with their three fusion gates zeroed on all six contexts.
Native differences remain small and fine foliage/sign detail stays soft; the
selected photo/camera metrics favor retaining the learned fusion.

The [current Small feature-transfer boards](small-feature-transfer.md#color-and-standing-gfx-scene)
compare V112 Tiny and the Small initializer aligned to its learned lateral
outputs on all six contexts. Their appearance is close; foliage/sign detail
remains soft. These are 512-pixel context results with zero new joint updates,
separate from the complete-frame comparisons and pending trained Small results.

![Six GFX contexts: noisy, V104, V111, RawNIND pre-upsampled and separate ISO100 reference](images/v111-early-gfx/comparison.png)

[V111's completed material and real-photo review](v111-early-quality.md) adds
the same six standing regions after its original20k endpoint. These are
**512-pixel context** restorations, native 160 cells and shared+2EV, with reused
V104 and stronger RawNIND-preup outputs. V111/V104 look close: coherent mesh and
building edges persist, while fine foliage and saturated-sign structure remain
soft. All30 cells were actually viewed. The independent ISO100 f/5.6 image is
qualitative, not GT; these are not new102MP exports.
[All18 triplets, checkpoint/source/ROI/noise/display metadata](images/v111-early-gfx/manifest.json).

## Stronger released RawNIND reference

The [pre-upsampled RawNIND comparison](rawnind-variants.md) adds a stronger
released reference, improving all 12 selected photographic cases and eight
of nine development scene means over the half-resolution model. The released
width48 model has also been checked and does not improve the matched panel means.

![Six native GFX contexts: noisy, V104, RawNIND half, pre-upsampled, width48 and independent ISO100 reference](images/rawnind-three-variants-current/gfx/comparison.png)

These are matched **512-pixel context** restorations with unchanged native 160
display cells and shared +2EV; the complete 102MP comparison above retains
its original half-resolution reference. V104's exact retained CPU predictions
are reused. The alternative improves some coarse sign/rail structure over
half, but foliage remains soft and mesh less regular than V104. Shared display
clipping limits saturated-light comparisons. Width48 retains coarse fence mesh
and a conspicuous periodic grid/grain in the blue sign. The separate ISO100 f/5.6 capture
remains a qualitative reference, not GT or a pixelwise scoring target.
[All 24 triplets, source/ROI/checkpoint and display metadata](images/rawnind-three-variants-current/gfx/manifest.json).
All 36 cells in this additional board were actually viewed at native resolution.

## Other useful comparisons

The [V101/V102/V103 complete-frame gallery](images/current-gfx-v102-v103-fullframe/gfx-comparison.png)
([metadata](images/current-gfx-v102-v103-fullframe/manifest.json)) preserves the
previous comparison and its separate timings.

The [V102 fixed5k/final20k CPU512-context comparison](images/current-gfx-v102-final/gfx-comparison.png)
([metadata](images/current-gfx-v102-final/manifest.json),
[exact parent replay and report corrections](results/V102-final20000-detail-GFX-CPU-v1.json))
is separate from full-frame blending. Its final20k material-panel gain remains
in the [natural-detail guide](heldout-detail.md).
<a id="v102-at-5000-updates"></a>
<a id="v102-at-5000-and-20000-updates"></a>

The earlier [V84/V100/V101 complete-frame gallery](images/current-gfx-fullframe/gfx-comparison.png)
([original receipt](results/gfx-V84-V100-V101-fullframe-v1.json)) retains its
168.47/168.21/168.05s timings and original pixels; the new table measures a
separate run. [Older CPU contexts](images/current-gfx/gfx-comparison.png) and
[V43/V84/V95](images/current-quality/gfx-comparison.png) remain useful evidence.
The latter's single V95 noisy-sky channel differs by1RGB8 level, as recorded
in its receipt; current pixels are never adjusted for presentation.

The [current V104 conditioning study](noise-conditioning.md#real-gfx-contexts)
compares .50/.75/1.00/1.25× variance on the same six cached512 contexts. Lower
strengths retain more texture and grain; the nominal1× protocol is unchanged.
A local sky check finds normalized noise scale close to1, while the exact-target
contexts show lower high-noise PSNR under the alternative strengths. These
context results supplement the full-frame comparison above.
The [Q2,Sony a7RII and GFX50R comparison](cross-camera-qualitative.md) adds six
low-ISO regions for V102/V104 without a clean reference. The
[linear DNG/JPEG exporter](dng-export.md) and optional Bayer hot-pixel repair
are merged; repair is explicit and was off in these comparisons.

## Capture and crop protocol

DSCF3879 ISO 6400 and DSCF3880 ISO 100 are cached in
`.cache/gfx-qualitative-20231231/` (230MiB). The
[cache receipt](results/gfx-3879-3880-cache.json) records original/cache paths,
matching SHA256 hashes and source metadata. Subsequent testing reads the local
cache. Originals remain read-only; the scene and its siblings stay outside
training. Private RAWs and full-resolution renders stay outside Git.

Both captures are 11662×8746 Bayer images from the GFX100S and 55mm lens:

| Capture | Time | ISO | Aperture | Shutter |
| --- | --- | ---: | ---: | ---: |
| DSCF3879 | 17:13:27 | 6400 | f/1.7 | 1/240s |
| DSCF3880 | 17:17:05 | 100 | f/5.6 | 3s |

They are 3min38s apart. Aperture, depth of field, moving subjects, clouds and
LED scan differ. The sharper ISO 100 exposure is a qualitative reference,
**not exact GT**. No pixelwise PSNR/SSIM is computed against it.

The six regions were fixed from input/reference images before this comparison.
Only integer crop offsets are used: normalized-green correlation over a 512px
context, ±12px; featureless sky uses identical coordinates. Displayed pixels
are never warped, resized, sharpened or independently exposure-adjusted.

| Region | DSCF3879 top-left (x,y) | DSCF3880 top-left (x,y) |
| --- | --- | --- |
| Overcast sky | (5800,1400) | (5800,1400) |
| Building detail | (5790,2690) | (5791,2690) |
| Foliage | (8890,5570) | (8890,5570) |
| Chain-link fence | (2240,6000) | (2241,6000) |
| Colored neon sign | (9060,2050) | (9060,2050) |
| Illuminated platform boundary | (10320,4520) | (10321,4520) |

## Isolated blue features

Two blue features noticed in a V84 overview already occur in the noisy RAW.
The first also persists in the separate ISO 100 exposure; the second is absent
at those sensor coordinates in that later capture. Neither is created solely
by restoration. This pair does not distinguish scene lights, motion and sensor
causes, so the current processing retains them.

| Sensor (x,y) | ISO 6400 blue photosite | ISO 100 blue photosite |
| --- | ---: | ---: |
| (9065,5759) | .32675 | .32808 |
| (8991,5903) | .11302 | .00169 |

Values are black-subtracted/white-normalized sensor units. These posthoc input
diagnostics use two native 160×160 crops from each RAW, separately Malvar-demosaiced
with shared WB/matrix and +2 EV. The independent ISO 100 capture is not GT. They
are source observations, rather than independent model-selection cases.
[Source, ROI, pixels and display metadata](results/gfx-blue-feature-input-reference-v1.json).

![Native input/reference inspection of two blue features](images/gfx-blue-feature-input-reference.png)

## Reproduction

The source-frozen completed job is recorded under
`.cache/current-quality-20261023-v1/reviewed-corpus-fullframe-v1/`.
Its plan binds the fixed checkpoint hashes, source code, protected local RAW
cache and six ROIs. All seven preceding evaluation stages finished before
this GPU job began. Crops are extracted after complete-frame blending and
retain exact source/reference pixels. Preserve this evidence and use a fresh
output directory for any later model comparison.
