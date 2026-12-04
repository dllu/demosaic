# Recovering measured contrast in the Ochanomizu cab mesh

Recorded: 2026-12-03T23:50:54-08:00 (America/Los_Angeles).

The independent green Bayer phases retain both diagonal families of the Ochanomizu cab mesh. Quality attenuates them heavily, and the original Direct CA weights attenuate them even more. I kept both captures, their siblings and the other standing scenes out of training and used the raw phase agreement to build a reconstruction path ahead of the denoiser.

The first corpus pass recovered structure on the right but missed the left. Periodic patterns also appeared beside unrelated edges on the building and IFC. Comparing the raw-measurement path on and off traced those grids to broadband edge responses. Local checks on the opposite green lattice, neighboring frequencies and material boundaries suppressed them. Fitting the readout and modulation on fresh training augmentations raised both diagonal families above half the ISO 100 contrast. The right still looked too regular at native size, while left-side local contrast was patchy.

The final training stage included measured RawNIND CFA pairs, ideal-lens QI draws and simulated CA with a 0.45-pixel reduction in target Gaussian sigma. Pixel-area integration remains in the target. I included second harmonics only when the sensor supports them, constrained low-frequency color against the observations, and trained two fine-scale decoder blocks with the optical estimator. The final model improved the left wires, dark blanks, both optical photo tests and all four exact native crops over its matched parent. Gap fidelity, some wire shapes and ordinary photographic texture remain open problems.

Using 768-pixel tiles with 48 pixels of overlap initially cost 12% in full-frame wall time against Quality. Reducing the overlap to 32 removed an unnecessary tile row and column on the GFX sensor. Across six whole-file exports the median dropped to 29.45 s, versus 30.97 s for Quality. I replayed the 37 fixed cases with three overlaps. Each configuration clears 50% coherent contrast in all eight cab measurements, although individual wire shapes still depend on the tile grid. [Timing receipts](../docs/results/spectral-ca-balanced-v1/timings.json) · [Tile sensitivity](../docs/results/spectral-ca-balanced-v1/overlap-controls.json)

[All three training receipts, fitted controls, timings and optical crops](../docs/comparisons/spectral-ca/balanced.md) · [PSNR history](../docs/performance-history.md) · [Main Ochanomizu review](../docs/gfx-qualitative.md) · [Fine cab mesh review](../docs/gfx-green-mesh.md)

Standard 427-photo / known CFA / unseen CFA PSNR was 34.548 / 53.246 / 52.654 dB, with 0/427 photo wins over Quality. The source-bound chart includes all four trained endpoints and the matched color-policy comparison.
