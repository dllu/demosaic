# Restart joint restoration at DRUNet scale with calibrated teacher initialization

Recorded: 2026-12-04T17:30:11-08:00 (America/Los_Angeles).

Stopped the [2.5M scratch study](../docs/comparisons/unified-gat/README.md) and kept its controls, partial checkpoints and frozen sources. The native skip in its wide DC-window experiment removed real spatial information. Replaced the architecture with a [32.95M standalone DRUNet](../docs/comparisons/unified-physics/README.md), explicit detector saturation and a learned input lens field. A normalized teacher feature and residual fit substantially improved initialization. Quality and Optical Joint supply training labels. The independent inference path uses one RGB reconstruction.

The first large unnormalized control was interrupted at update 14,800. The corrected warm start handed its full state to the Colab L4 at update 4,000. A matched local material study trains on physical opacity at crossings, finite supports and adjacent photographic surfaces with a common sensor realization.


Six completed full-model endpoints now have source-bound [fixed photo and camera panels](../docs/performance-history.md), separate independent-exposure SNR evaluations and [individual native reviews](../docs/comparisons/unified-physics/README.md). The wide-context model reached 36.111 dB on the 427-photo panel. The measured-geometry branch improves blind displacement error but increases false displacement on zero-CA controls. The sensor-repeat branch reaches 49.4% / 49.1% of the independent ISO 100 reference in the right cab crop and 18.2% / 17.6% on the left. Its fully trained trunk still shows tile seams across the dark helipad and a high-frequency residue on flat surfaces. [Native platform and IFC crops](../docs/gfx-qualitative.md) · [Both cab regions and JPEGs](../docs/gfx-green-mesh.md) · [Independent-repeat archive and training time](../docs/results/unified-physics-repeats-v6/compute.json)

The standalone lens-pair control has its own synthetic and native review. Its calibration scores are outside the full-model PSNR axis. The sensor-frame successor carries the wide-context trunk and measured lens parameters into a new phase-shared architecture. [Lens-pair results](../docs/results/unified-lens-pairs-v1/README.md) · [Sensor-frame architecture and training](../docs/comparisons/unified-frame/README.md)
