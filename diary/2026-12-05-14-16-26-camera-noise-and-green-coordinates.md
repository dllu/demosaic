# Matched camera noise and green-reference spectral coordinates

Recorded: 2026-12-05T14:16:26-08:00 (America/Los_Angeles).

The recovered coupled-attention checkpoint completed its full photo and camera panels and all 37 native renders. I inspected the two cab crops under both profiles, the platform fence, the three IFC priors, the Leica/Sony/GFX 50R crops, the plaque and the exact targets. Camera-noise coupling lowers measured crossing leakage and leaves most of the left cab unresolved. The independent 512-photo SNR run is pending. [Checkpoint and matched comparison](../docs/comparisons/unified-frame/native-attention.md#matched-camera-noise-training) · [PSNR history](../docs/performance-history.md) · [Platform map](../docs/gfx-qualitative.md) · [Cab map](../docs/gfx-green-mesh.md)

A single signed-GAT decoder with physically projected green carrier measurements retains much more of the cab. Controlled displaced gratings exposed a second registration of the already-green carrier in the first prototype. Real cab contrast increased on the right with its corrected detector operator. Real red/blue sites also expose spurious color modulation when a luma carrier is copied into a flat channel. The long A100 run started with registered Bayer projection. [Architecture and native results](../docs/comparisons/unified-frame/native-sensor.md#measured-detail-in-green-sensor-coordinates)
