# Ship native 100 MP mixed-precision exports and compare full TIFFs

Recorded: 2026-11-30T08:02:08-08:00 (America/Los_Angeles).


The final nine-block Corpus EMA restored all nine photographed 100–102 MP RAWs twice in 8.06–8.81 s with cached engines and kernels. These are fresh CLI launches through RGB16 TIFF and sidecar close. The fully trained checkpoint is available at `/mnt/external/demosaic/models/native-corpus-100k.safetensors`. The public `--native-100mp` preset selects the measured 1472/16 profile. On the matched 102 MP photographic windows it gains 2.680 dB over binned fast Corpus, reaching 31.091 dB. The full-trunk 1472/16 control reaches 31.918 dB and takes 12.09–12.84 s. [Deployment report and command](../docs/native-corpus-budget.md) · [Full training and fixed panel report](../docs/native-corpus-100k.md#completed-100000-update-retrain) · [Updated PSNR history](../docs/performance-history.md)

Inspected native GFX100S sky, building, foliage and chain link, both cab sides and priors with independent ISO100 and both JPEGs, all six Q2/Sony/GFX50R regions, ten other public 100 MP windows, and a deliberately selected active public wire-fit region. The fitted wires survive in parts of the cab, with more error inside known gaps on exact-target tests. Native processing restores more photographic structure. The larger grid costs 0.114 dB at +2 EV on 18 independent photographs. The small grid also met ten seconds on all nine RAWs. [Platform map](../docs/gfx-qualitative.md) · [Cab map](../docs/gfx-green-mesh.md) · [Additional cameras](../docs/cross-camera-qualitative.md)

The local checkout reproduced all 7,339,375,680 RGB16 channel values on 24 full exports. Its first full platform invocation compiled two modified Triton kernels and took 10.26 s. The remaining 17 photographed runs took 7.97–8.84 s. Three more platform processes reproduced the entire TIFF in 8.14–8.23 s. [Verification and frozen sources](../docs/native-corpus-budget.md#working-checkout-and-repeatability)

The full encoded RGB16 photo sheet scored 31.088 dB after reading it back from disk. The complete CPU test run passed 5,937 with 55 skips. All 50 release-focused tests passed on the CUDA-enabled checkout. [Frozen evidence and test records](../docs/native-corpus-budget.md#reproducing-the-comparison)
