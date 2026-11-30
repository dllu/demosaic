from types import SimpleNamespace

import numpy as np
import pytest
import torch

from demosaic.cfa import color_indices, unpack
from demosaic.inference import _pad_bayer, load_checkpoint, restore_tiled
from demosaic.model import JointDemosaic, ModelConfig


@pytest.mark.parametrize("shape", [(2, 2), (3, 5), (6, 7), (8, 16), (9, 16), (16, 11), (16, 16)])
def test_bayer_padding_extends_last_complete_cell_on_strided_input(shape):
    height, width = shape
    raw = torch.arange(height * width * 2).reshape(height, -1)[:, ::2]
    padded = _pad_bayer(raw, 16, 16)
    for y in range(16):
        for x in range(16):
            row = y if y < height else (height // 2 - 1) * 2 + y % 2
            col = x if x < width else (width // 2 - 1) * 2 + x % 2
            assert padded[y, x] == raw[row, col]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA checkpoint staging")
@pytest.mark.parametrize("pinning_available", [True, False])
def test_tiled_cuda_checkpoint_matches_blocking_upload(tmp_path, monkeypatch, pinning_available):
    config = ModelConfig(
        restoration_backbone="packed-isotropic",
        camera_conditioning=True,
        width=4,
        isotropic_groups=1,
        isotropic_blocks=1,
        isotropic_local_width=4,
    )
    checkpoint = tmp_path / "model.pt"
    model = JointDemosaic(config)
    torch.save({"model_config": config.to_dict(), "model": model.state_dict()}, checkpoint)
    blocking, baseline_state = load_checkpoint(checkpoint, "cuda:0")
    if not pinning_available:

        def fail_pinning(*_args, **_kwargs):
            raise RuntimeError("Pinned allocation unavailable")

        monkeypatch.setattr(torch.Tensor, "pin_memory", fail_pinning)
    staged, state = load_checkpoint(checkpoint, "cuda:0", tiled_inference=True)
    assert state["loaded_sha256"] == baseline_state["loaded_sha256"]
    assert all(
        weight.is_contiguous(memory_format=torch.channels_last)
        for weight in staged.parameters()
        if weight.ndim == 4
    )
    for expected, actual in zip(
        blocking.state_dict().values(), staged.state_dict().values(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    raw = np.random.default_rng(1).uniform(0.1, 0.2, (63, 95)).astype(np.float32)
    options = {"shot": 0.00128, "read": 6.5536e-6, "tile": 64, "overlap": 16, "device": "cuda:0"}
    outputs = [
        restore_tiled(net, raw, color_indices("RGGB"), **options)[0] for net in (blocking, staged)
    ]
    torch.testing.assert_close(*outputs, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(70, 74), (69, 73)])
@pytest.mark.parametrize("overlap", [16, 18])
def test_actual_packed_trunk_preserves_its_quarter_lattice_at_final_tiles(shape, overlap):
    torch.set_num_threads(2)
    net = JointDemosaic(
        ModelConfig(
            restoration_backbone="packed-isotropic",
            camera_conditioning=True,
            width=4,
            isotropic_groups=1,
            isotropic_blocks=1,
            isotropic_local_width=4,
        )
    ).eval()
    # Make the actual pixel-shuffle paths emit a known native4-period residual.
    # It has no spatial filtering, so differences cannot be blamed on halos.
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.packed_isotropic.up[0].bias[:4].copy_(torch.arange(4) * 0.001)
        net.packed_isotropic.head.weight[:, 0, 1, 1] = 1
    colors = color_indices("GBRG")
    color = torch.tensor([0.2, 0.3, 0.6])
    y, x = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")
    raw = color[colors.reshape(2, 2)[y % 2, x % 2]].numpy()
    actual, stats = restore_tiled(
        net,
        raw,
        colors,
        shot=0,
        read=0,
        tile=64,
        overlap=overlap,
        batch_size=3,
        device="cpu",
    )
    expected = color[:, None, None] + ((y // 2 % 2) * 2 + x // 2 % 2) * 0.001
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-7)
    assert actual.shape == (3, *shape)
    assert stats["tile_grid_alignment"] == 4
    assert stats["tile_stride"] % 4 == 0 and 64 - stats["tile_stride"] >= overlap


class LatticeModel(torch.nn.Module):
    def __init__(self, period, *, packed, dino):
        super().__init__()
        self.period = period
        self.config = SimpleNamespace(
            restoration_backbone="packed-isotropic" if packed else "local", dino=dino
        )

    def forward(self, packed, *_args):
        values = unpack(packed)
        height, width = values.shape[-2:]
        y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        residual = ((y % self.period) + (x % self.period)) * 0.0001
        return (values + residual).expand(-1, 3, -1, -1)


def test_raw_flat_shading_roi_agrees_with_full_frame_on_odd_sensor():
    raw = torch.full((345, 397), 0.03)
    model = LatticeModel(8, packed=False, dino=False)
    colors = color_indices("RGGB")
    opts = {
        "shot": 1e-4,
        "read": 1e-6,
        "tile": 128,
        "overlap": 32,
        "batch_size": 1,
        "device": "cpu",
        "precision": "float32",
        "flat_shading": True,
    }
    full, stats = restore_tiled(model, raw, colors, **opts)
    assert stats["flat_shading"]["supported_grid_samples_in_extent"] > 0
    for x, y, w, h in [(115, 137, 67, 51), (313, 297, 84, 48)]:
        crop, _ = restore_tiled(model, raw, colors, roi=(x, y, w, h), **opts)
        torch.testing.assert_close(crop, full[:, y : y + h, x : x + w], rtol=0, atol=1e-7)


@pytest.mark.parametrize("overlap", [16, 18])
def test_packed_dino_context_keeps_the_32_pixel_grid(overlap):
    model = LatticeModel(32, packed=True, dino=True)
    raw = np.linspace(0.1, 0.2, 69 * 73, dtype=np.float32).reshape(69, 73)
    actual, stats = restore_tiled(
        model,
        raw,
        color_indices("RGGB"),
        shot=0,
        read=0,
        tile=64,
        overlap=overlap,
        batch_size=3,
        device="cpu",
    )
    y, x = torch.meshgrid(torch.arange(69), torch.arange(73), indexing="ij")
    expected = (torch.from_numpy(raw) + ((y % 32) + (x % 32)) * 0.0001).expand(3, -1, -1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-7)
    assert stats["tile_grid_alignment"] == stats["tile_stride"] == 32


def test_legacy_model_keeps_the_existing_bayer_grid_and_stride():
    model = LatticeModel(2, packed=False, dino=False)
    raw = np.full((69, 73), 0.2, dtype=np.float32)
    actual, stats = restore_tiled(
        model,
        raw,
        color_indices("RGGB"),
        shot=0,
        read=0,
        tile=64,
        overlap=18,
        batch_size=3,
        device="cpu",
    )
    y, x = torch.meshgrid(torch.arange(69), torch.arange(73), indexing="ij")
    expected = (0.2 + ((y % 2) + (x % 2)) * 0.0001).expand(3, -1, -1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-7)
    assert stats["tile_grid_alignment"] == 2 and stats["tile_stride"] == 46


@pytest.mark.parametrize("dino,period", [(False, 16), (True, 32)])
@pytest.mark.parametrize("overlap", [16, 18])
def test_spatial_feature_tiles_preserve_window_grid_at_odd_last_borders(dino, period, overlap):
    model = LatticeModel(period, packed=False, dino=dino)
    model.config.raw_spatial_features = True
    raw = np.linspace(0.1, 0.2, 69 * 73, dtype=np.float32).reshape(69, 73)
    actual, stats = restore_tiled(
        model,
        raw,
        color_indices("GBRG"),
        shot=0,
        read=0,
        tile=64,
        overlap=overlap,
        batch_size=3,
        device="cpu",
    )
    y, x = torch.meshgrid(torch.arange(69), torch.arange(73), indexing="ij")
    expected = (torch.from_numpy(raw) + ((y % period) + (x % period)) * 0.0001).expand(3, -1, -1)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=0)
    assert stats["tile_grid_alignment"] == period
    assert stats["tile_stride"] % period == 0 and 64 - stats["tile_stride"] >= overlap


@pytest.mark.parametrize("tile,overlap", [(48, 16), (64, 62)])
def test_invalid_packed_dino_grid_reports_geometry_error(tile, overlap):
    with pytest.raises(ValueError, match="32"):
        restore_tiled(
            LatticeModel(32, packed=True, dino=True),
            np.ones((70, 74)),
            color_indices("RGGB"),
            shot=0,
            read=0,
            tile=tile,
            overlap=overlap,
            device="cpu",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Checks CUDA autocast routing")
def test_highlight_guard_routes_overlaps_and_preserves_blend_order():
    class Probe(torch.nn.Module):
        def forward(self, tiles, variance, colors, wb, matrix):
            flag = torch.is_autocast_enabled("cuda")
            return torch.full((len(tiles), 3, 32, 32), float(flag), device=tiles.device)

    # The exact-threshold sample belongs to tiles starting at x=24 and x=48.
    raw = np.full((31, 103), np.nextafter(np.float32(0.98), np.float32(0)), dtype=np.float32)
    raw[30, 52] = 0.98
    rgb, stats = restore_tiled(
        Probe(),
        raw,
        color_indices("BGGR"),
        shot=0.001,
        read=0,
        tile=32,
        overlap=8,
        batch_size=3,
        device="cuda",
        precision="float16",
        guard_highlights=True,
    )
    assert stats["highlight_guard"] == {"threshold": 0.98, "fp32_tiles": 2}
    assert stats["tiles"] == 4
    edge = torch.hann_window(32, periodic=False).clamp_min(0.02)
    weight = edge[:, None] * edge[None, :]
    expected, norm = torch.zeros(32, 104), torch.zeros(32, 104)
    for x, amp in [(0, True), (24, False), (48, False), (72, True)]:
        expected[:, x : x + 32].add_(float(amp) * weight)
        norm[:, x : x + 32].add_(weight)
    torch.testing.assert_close(rgb, (expected / norm)[:31, :103].expand_as(rgb), rtol=0, atol=0)


def test_highlight_guard_rejects_cpu():
    with pytest.raises(ValueError, match="Highlight guarding requires CUDA float16"):
        restore_tiled(
            torch.nn.Identity(),
            np.zeros((32, 32)),
            color_indices("RGGB"),
            shot=0,
            read=0,
            device="cpu",
            precision="float16",
            guard_highlights=True,
        )


@pytest.mark.parametrize("ensemble", ["none", "dihedral8"])
def test_clipped_context_uses_positive_noise_and_exact_sample_fraction(ensemble):
    class ContextProbe(torch.nn.Module):
        config = SimpleNamespace(
            dino=True,
            restoration_backbone="pretrained-rgb",
            dino_feature_fusion="convnext-pyramid",
            late_rgb_refinement="none",
        )

        def forward(self, tiles, variance, colors, wb, matrix, *, use_context=True):
            return torch.full((len(tiles), 3, 32, 32), float(use_context))

    raw = np.zeros((32, 96), np.float32)
    # The first tile has one sample too few and the second hits the exact cutoff.
    raw[:2, :64] = 0.98
    raw[0, 0] = np.nextafter(np.float32(0.98), np.float32(0))
    args = {
        "tile": 32,
        "overlap": 0,
        "batch_size": 3,
        "device": "cpu",
        "self_ensemble": ensemble,
        "skip_clipped_context": True,
    }
    model = ContextProbe()
    for shot, read, wb, expected_skips in [
        (0.001, 0, None, 1),
        (0, 1e-6, [3, 2 ** (2 / 3), 1], 1),
        (0, 1e-6, [4, 2, 3.2], 0),
        (0, 0, [1, 1, 1], 0),
    ]:
        rgb, stats = restore_tiled(
            model, raw, color_indices("GRBG"), shot=shot, read=read, wb=wb, **args
        )
        expected = torch.ones_like(rgb)
        if expected_skips:
            expected[:, :, 32:64] = 0
        torch.testing.assert_close(rgb, expected, rtol=0, atol=0)
        assert stats["clipped_context"]["bypassed_tiles"] == expected_skips


def test_checkpoint_digest_stays_bound_to_deserialized_inode(tmp_path, monkeypatch):
    import hashlib

    import demosaic.model as model_module

    config = ModelConfig(width=4, encoder_blocks=(1,), middle_blocks=1, decoder_blocks=(1,))
    net = JointDemosaic(config)
    path = tmp_path / "last.pt"
    torch.save({"model_config": config.to_dict(), "model": net.state_dict()}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    replacement = tmp_path / "next.pt"
    replacement.write_bytes(b"new inode")

    def build(config):
        replacement.replace(path)
        return JointDemosaic(config)

    monkeypatch.setattr(model_module, "JointDemosaic", build)
    _, state = load_checkpoint(path)
    assert state["loaded_sha256"] == digest
    assert path.read_bytes() == b"new inode"


class BatchSensitiveModel(torch.nn.Module):
    """Expose tile context, order, slot and final-batch size in the prediction."""

    def forward(self, packed, *_args):
        samples = unpack(packed)
        slot = torch.arange(len(packed))[:, None, None, None]
        mean = samples.mean((1, 2, 3), keepdim=True)
        return (samples + mean * 0.05 + slot * 0.01 + len(packed) * 0.001).expand(-1, 3, -1, -1)


@pytest.mark.parametrize("roi", [(49, 77, 21, 17), (0, 0, 1, 1), (312, 235, 21, 22)])
@pytest.mark.parametrize("edit", ["none", "partial_clipping", "adc_detail", "neutral_highlights"])
def test_sensor_region_matches_full_frame_with_original_batch_slots(roi, edit):
    torch.set_num_threads(2)
    raw = np.random.default_rng(123).normal(0.999, 0.01, (257, 333)).clip(0, 1).astype("float32")
    opts = {
        "shot": 0 if edit == "adc_detail" else 0.0001,
        "read": 0,
        "tile": 64,
        "overlap": 24,
        "batch_size": 3,
        "device": "cpu",
    }
    if edit != "none":
        opts[edit] = True
    full, base = restore_tiled(BatchSensitiveModel(), raw, color_indices("GRBG"), **opts)
    region, stats = restore_tiled(
        BatchSensitiveModel(), raw, color_indices("GRBG"), roi=roi, **opts
    )
    x, y, w, h = roi
    torch.testing.assert_close(region, full[:, y : y + h, x : x + w], rtol=0, atol=0)
    assert stats["sensor_roi"]["full_grid_tiles"] == base["tiles"]
    assert stats["sensor_roi"]["xywh"] == list(roi)
    if edit != "partial_clipping":
        assert stats["tiles"] < base["tiles"]
    if edit == "partial_clipping":
        assert stats[edit]["active_grid_locations"] > 0


@pytest.mark.parametrize("roi", [(-1, 2, 5, 5), (5, 2, 0, 3), (3, 1, 5, 61), (0.5, 0, 2, 1)])
def test_sensor_region_rejects_invalid_visible_extent(roi):
    with pytest.raises(ValueError, match="Sensor ROI"):
        restore_tiled(
            BatchSensitiveModel(),
            np.zeros((61, 63), np.float32),
            color_indices("RGGB"),
            tile=32,
            overlap=8,
            shot=0,
            read=0,
            device="cpu",
            roi=roi,
        )


def test_partial_clipping_roi_reproduces_irregular_final_interpolation_block():
    torch.set_num_threads(2)
    raw = np.random.default_rng(3).normal(1, 0.005, (127, 2313)).clip(0, 1).astype("float32")
    opts = {
        "shot": 0.000025,
        "read": 0,
        "tile": 128,
        "overlap": 24,
        "batch_size": 3,
        "device": "cpu",
        "partial_clipping": True,
    }
    full, base = restore_tiled(BatchSensitiveModel(), raw, color_indices("BGGR"), **opts)
    roi = (2021, 23, 221, 49)
    region, stats = restore_tiled(
        BatchSensitiveModel(), raw, color_indices("BGGR"), roi=roi, **opts
    )
    torch.testing.assert_close(region, full[:, 23:72, 2021:2242], rtol=0, atol=0)
    assert stats["tiles"] < base["tiles"] and stats["partial_clipping"]["active_grid_locations"] > 0


def test_adaptive_preview_keeps_whole_batch_native_at_one_percent_clipping():
    from demosaic.inference import _allows_half_preview

    below = np.full((40, 40), np.nextafter(np.float32(0.98), np.float32(0)), np.float32)
    below.flat[:15] = 1
    at = below.copy()
    at.flat[15] = np.float32(0.98)
    assert _allows_half_preview([below, below])
    assert not _allows_half_preview([below, at])
    assert not _allows_half_preview([at, below])


def test_frame_preview_limit_counts_companions_and_ignores_bypassed_batches():
    from demosaic.inference import _budget_native_previews

    raw = np.zeros((16, 64), np.float32)
    raw[:, 16:32] = 1
    raw[:, 48:64] = 1
    batches = [
        (("float16", False), ((0, 0), (0, 16))),
        (("float16", False), ((0, 32),)),
        (("float16", True), ((0, 48),)),
    ]
    assert _budget_native_previews(batches, raw, 16, 2) == ({(0, 0)}, 2)
    assert _budget_native_previews(batches, raw, 16, 1) == (set(), 2)
    assert _budget_native_previews(batches, raw * 0.5, 16, 0) == (set(), 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires pinned CUDA tile transfers")
def test_tile_pipeline_preserves_order_and_short_batches_on_caller_stream(monkeypatch):
    from demosaic.inference import _CudaTilePipeline

    class Probe(torch.nn.Module):
        def forward(self, packed, variance, colors, wb, matrix):
            slot = torch.arange(len(packed), device=packed.device)[:, None, None, None]
            result = unpack(packed) + slot * 0.01 + wb[:, :, None, None] * 0.001
            return result.contiguous(memory_format=torch.channels_last)

    engine = SimpleNamespace(tile=32, batch_size=3, tiles=0)
    model = Probe()
    model.trt_receipt = {}
    model.trt_stream = torch.cuda.Stream()
    model.pretrained_rgb = SimpleNamespace(network=SimpleNamespace(trt_engine=engine))
    model.context = SimpleNamespace(trt_engine=engine)
    # Nonconstant phases, irregular overlaps and a short final group.
    raw = np.random.default_rng(327).random((87, 123), dtype=np.float32)
    args = {
        "tile": 32,
        "overlap": 8,
        "batch_size": 3,
        "shot": 0.001,
        "read": 0,
        "device": "cuda",
        "precision": "float16",
        "wb": [1.2, 1, 1.7],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        a, recorded = restore_tiled(model, raw, color_indices("BGGR"), **args)
        assert (
            recorded["tiles"] % 3
            and recorded["pinned_tile_staging_bytes"] == 2 * 3 * 4 * 32 * 32 * 4
        )
        allocate = torch.empty

        def unavailable(*args, **kwargs):
            if kwargs.get("pin_memory"):
                raise RuntimeError("Pinned host allocation unavailable")
            return allocate(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", unavailable)
        b, fallback = restore_tiled(model, raw, color_indices("BGGR"), **args)
        assert fallback["pinned_tile_staging_bytes"] == 0
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert _CudaTilePipeline.allocate(1, 32, "cuda") is None


def test_feathering_reduces_tile_boundary_jumps_and_preserves_irregular_roi():
    class TileMean(torch.nn.Module):
        def forward(self, packed, *_args):
            # Give each tile a different additive bias, as with varying context.
            base = unpack(packed)
            return (base + base.mean((2, 3), keepdim=True)).expand(-1, 3, -1, -1)

    raw = torch.linspace(0, 1, 291).expand(129, -1).contiguous()
    colors = color_indices("GRBG")
    options = {"device": "cpu", "tile": 128, "overlap": 16, "shot": 0, "read": 0}
    model = TileMean()
    original, _ = restore_tiled(model, raw, colors, **options)
    blended, stats = restore_tiled(model, raw, colors, feather_overlap=True, **options)
    start = stats["tile_stride"]
    line = lambda q: float((q[0, 64, start] - q[0, 64, start - 1]).abs())
    assert stats["feather_overlap_pixels"] == 8
    assert line(blended) < line(original) / 2
    crop, _ = restore_tiled(
        model, raw, colors, roi=(103, 37, 188, 92), feather_overlap=True, **options
    )
    torch.testing.assert_close(crop, blended[:, 37:, 103:], atol=1e-6, rtol=0)
    assert torch.isfinite(blended).all()


def test_residual_grain_roi_uses_the_full_grid_and_adc_bypasses():
    model = LatticeModel(8, packed=False, dino=False)
    raw = torch.randn((81, 119), generator=torch.Generator().manual_seed(12)) * 0.004 + 0.035
    opts = {"tile": 64, "overlap": 16, "batch_size": 3, "device": "cpu", "precision": "float32"}
    colors = color_indices("RGGB")
    for shot, read in ((0.00128, 6.5536e-6), (0.0, 0.0)):
        full, stats = restore_tiled(
            model, raw, colors, shot=shot, read=read, residual_grain=True, **opts
        )
        crop, _ = restore_tiled(
            model,
            raw,
            colors,
            shot=shot,
            read=read,
            roi=(27, 19, 45, 53),
            residual_grain=True,
            **opts,
        )
        torch.testing.assert_close(crop, full[:, 19:72, 27:72], atol=1e-7, rtol=0)
        plain, _ = restore_tiled(model, raw, colors, shot=shot, read=read, **opts)
        assert stats["residual_grain"]["applied"] == bool(shot)
        assert torch.equal(plain, full) == (shot == 0)
