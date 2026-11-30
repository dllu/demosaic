# From Bayer samples to linear RGB

The input is a 2×2 Bayer mosaic. A red site has a measured red value but needs green and blue estimates, and even the measured red value carries noise. Fast and Quality predict all three channels together. Their output stays on the original sensor grid.

1. **Decode the measurements.** LibRaw exposes the visible sensor rectangle, Bayer order and per-channel black and white levels. After black subtraction and white normalization, negative read noise is retained. A flat-patch fit or supplied calibration gives the shot and read coefficients. [RAW reader](../src/demosaic/io.py) · [Noise estimator](../src/demosaic/calibration.py)
2. **Form two views of each tile.** The restoration path stabilizes signal-dependent variance and computes an initial RGB estimate with Malvar interpolation. The context path uses a color preview of the *linear* measurements. Original sample values, CFA positions, noise and camera metadata also enter the restoration network. [Physical input features and restoration trunk](../src/demosaic/pretrained_rgb.py) · [Variance stabilization](../src/demosaic/vst.py)
3. **Restore the tile.** DRUNet contracts the RGB image through a sequence of residual blocks and expands it again using skip connections. Meta's frozen DINOv3 ConvNeXt-Small extracts features at several scales. Learned projections inject those features into the restoration trunk. Both modes have their own trained restoration weights. [DINO feature pyramid](../src/demosaic/dino_pyramid.py)
4. **Return to camera light.** The inverse transform gives linear camera RGB. Overlapping predictions are blended on the native grid. Fast adds residual-grain filtering, feathered overlaps and a correction for flat regions supported by the Bayer measurements. [Tile reconstruction](../src/demosaic/inference.py) · [Flat shading](../src/demosaic/flat_shading.py)
5. **Encode once.** The linear TIFF scales the brightest prediction into unsigned 16-bit range and stores the scale for later editing. An optional preview applies white balance, a camera-to-sRGB matrix and the sRGB transfer function. [Image I/O](../src/demosaic/io.py)

## Implementation map

The [public command](../src/demosaic/restore.py) selects one of [two verified checkpoints and tile profiles](../src/demosaic/release_models.py). Fast compiles and caches TensorRT plans per checkpoint, hardware and engine configuration. Quality uses the full PyTorch network. [Mode tradeoffs](current-model.md) · [Flowchart](../README.md#how-it-works)

Research-only model families, post-processors and study orchestration are accessible in the source checkout. The inference wheel packages the modules needed for the two released modes. [Research checkout](../research/README.md) · [Historical package and experiment architecture](research-architecture.md)
