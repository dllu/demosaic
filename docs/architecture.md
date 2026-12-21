# From Bayer samples to linear RGB

The input is a 2×2 Bayer mosaic. A red site has a measured red value but needs green and blue estimates, and even the measured red value carries noise. All models predict RGB on the original sensor grid. [Model choices](current-model.md) · [CLI and lens controls](usage.md)

## Unified restoration

The [loader](../src/demosaic/unified_inference.py) selects the network from the checkpoint metadata. Both models operate in a signed generalized Anscombe transform (GAT), which stabilizes signal-dependent noise while retaining values below the black level. A camera RAW can supply a lateral color profile and an aperture-derived estimate of optical blur.

```mermaid
flowchart LR
    R["Bayer samples and noise"] --> Z["Signed GAT"]
    Z --> M["Measured and aligned colors"]
    C["Lens offsets"] --> M
    M --> A["Malvar RGB estimate"]
    M --> N["Native NAFNet"]
    A --> N
    N --> D["Local optical correction"]
    C --> D
    B["Channel blur widths"] --> D
    D --> O["Inverse GAT and tile blending"]
    O --> T["Linear RGB16"]
```

**Quality 2** uses the Stage 2 optical EMA. Before the first transform, [a one-sided sensor model](../src/demosaic/native_detail.py) downweights extreme sub-black codes using the four nearest samples of the same Bayer phase. Clipping flags still use the original readings. For camera RAWs, [the lens estimator](../src/demosaic/radial_registration.py) checks red and blue separately by leaving one sensor quadrant out at a time. The fitted field reaches the network only for colors whose offsets predict the held-out observations more accurately. [Controls and limits](results/quality2-preview/report.md)

The diagram follows **Unified Stage 2**. The [sensor input](../src/demosaic/unified_backbone.py) carries measured and registered colors, Bayer masks, clipping flags, noise and camera metadata. The [NAFNet trunk](../src/demosaic/backbones/native_nafnet.py) predicts a residual over the interpolated RGB estimate. The [Stage 2 head](../src/demosaic/native_optical.py) learns weights for two local detail bands and horizontal and vertical differences. A constant patch has zero differences. With zero supplied width and displacement the correction also vanishes, preserving Stage 1B. Around real edges it can still [overshoot or leave color fringes](comparisons/unified-stage2/README.md#union-pacific).

The bundled V7 DRUNet stabilizes the four physical Bayer samples in exact signed-GAT coordinates. Its input lens encoder estimates smooth red/blue shifts and channel blur. Rectified and original phases, saturation flags, noise and optical conditions feed one full-resolution DRUNet. Malvar interpolation supplies the native spatial skip. The sole RGB residual is added before the exact inverse transform. The packaged 33.03M sensor-frame model uses a shared spatial stem for the actual CFA colors and clipping bits, and a noise-only scale. It applies one overlapping-window attention layer at 1/8 resolution. For blind RAW inference it fits a single radial lens field across the visible sensor and evaluates that field in the coordinate system of each tile. The teachers are used for initialization and training. [Sensor-frame architecture](comparisons/unified-frame/README.md) · [Network](../src/demosaic/unified_gat.py) · [Measured lens geometry, architecture and native comparisons](comparisons/unified-physics/README.md)

## Fast and Quality

1. **Decode the measurements.** LibRaw exposes the visible sensor rectangle, Bayer order and per-channel black and white levels. After black subtraction and white normalization, negative read noise is retained. A flat-patch fit or supplied calibration gives the shot and read coefficients. [RAW reader](../src/demosaic/io.py) · [Noise estimator](../src/demosaic/calibration.py)
2. **Form two views of each tile.** The restoration path stabilizes signal-dependent variance and computes an initial RGB estimate with Malvar interpolation. The context path uses a color preview of the *linear* measurements. Original sample values, CFA positions, noise and camera metadata also enter the restoration network. [Physical input features and restoration trunk](../src/demosaic/pretrained_rgb.py) · [Variance stabilization](../src/demosaic/vst.py)
3. **Restore the tile.** DRUNet contracts the RGB image through a sequence of residual blocks and expands it again using skip connections. Meta's frozen DINOv3 ConvNeXt-Small extracts features at several scales. Learned projections inject those features into the restoration trunk. Both modes have their own trained restoration weights. [DINO feature pyramid](../src/demosaic/dino_pyramid.py)
4. **Return to camera light.** The inverse transform gives linear camera RGB. Overlapping predictions are blended on the native grid. Fast also filters residual grain and feathers the overlaps. After blending, both modes fit overlapping planes to four separate Bayer phases on a grid anchored to the sensor. A fit must agree with the local noise and have support across a broad area. The two measured greens help identify real contours. At those contours the correction adjusts only a statistically supported brightness offset. Isolated bright samples receive a native-pixel taper. [Tile reconstruction](../src/demosaic/inference.py) · [Flat shading](../src/demosaic/flat_shading.py)
5. **Encode once.** The linear TIFF scales the brightest prediction into unsigned 16-bit range and stores the scale for later editing. An optional preview applies white balance, a camera-to-sRGB matrix and the sRGB transfer function. [Image I/O](../src/demosaic/io.py)

## Implementation map

Fast and Quality follow the five steps above. Fast compiles and caches TensorRT plans per checkpoint, hardware and engine configuration. Quality uses the full PyTorch network. Direct CA uses a separate Bayer network. Spectral CA reuses the Quality backbone with optical and decoder weights. [Public command](../src/demosaic/restore.py) · [Checkpoint selection](../src/demosaic/release_models.py) · [Mode tradeoffs](current-model.md)

The alternate 32.93M bottleneck uses the cross spectrum of the two measured green phases after compensating their subpixel separation. Saturation masks and the shot/read model control the estimate in each overlapping native window. A single learned projection injects the measurement at stride eight. From there the ordinary DRUNet decoder predicts RGB. [Green-phase estimator](../src/demosaic/green_spectrum.py) · [Matched bottleneck comparison](comparisons/unified-frame/spectrum.md)

The inference wheel includes the NAFNet implementation and bundled Unified DRUNet. [Quality 2 requires separate weights](usage.md#standalone-joint-restoration). The full source checkout includes training, historical models and their evaluation programs. [Research checkout](../research/README.md) · [Historical package and experiment architecture](research-architecture.md)

## Integration in another RAW editor

The public command applies the correction through `restore_tiled(..., smooth_regions=True)` in Fast and Quality. A separate runtime can call `restore_smooth_regions` on the blended, linear camera RGB before applying exposure, white balance, a camera matrix or any geometric warp. Supply the normalized visible Bayer frame, four physical phase colors, the actual shot/read coefficients and the sensor origin of the RGB extent. Region evaluation needs the aligned halo used in `restore_tiled`. Include the reconstruction-policy version in the editor’s cache key so old denoised frames get recomputed. [Public policy](../src/demosaic/restore.py) · [ROI alignment and post-blend call](../src/demosaic/inference.py)
