import numpy as np
import pytest
import torch

from demosaic.cfa import PATTERNS, color_indices, mosaic, pack, unpack
from demosaic.model import JointDemosaic, ModelConfig
from demosaic.unfolded import anchored_gat, canonical_phases, haar, inverse_haar
from demosaic.unfolded_flow import DetailFlow


def test_canonicalizing_mixed_patterns_preserves_every_native_measurement():
    colors = torch.stack([color_indices(p) for p in PATTERNS])
    rgb = torch.arange(3 * 18 * 22.0).reshape(1, 3, 18, 22).expand(4, -1, -1, -1)
    raw = mosaic(rgb, colors)
    red = (colors == 0).int().argmax(1)[:, None, None, None]
    canonical = canonical_phases(raw, red >= 2, red % 2 == 1)
    for i, pos in enumerate(red.flatten().tolist()):
        plane = unpack(raw[i : i + 1])
        if pos >= 2:
            plane = plane.flip((-2,))
        if pos % 2:
            plane = plane.flip((-1,))
        assert torch.equal(pack(plane), canonical[i : i + 1])
    assert torch.equal(canonical_phases(canonical, red >= 2, red % 2 == 1), raw)


def test_anchored_coordinates_do_not_depend_on_crop_or_companions():
    y = torch.linspace(-0.01, 1, 18 * 22).reshape(1, 1, 18, 22)
    for a, r in [(0, 0), (0, 1e-6), (0.001, 1e-5)]:
        shot, read = torch.tensor(a), torch.tensor(r)
        fn = lambda v, shot=shot, read=read: anchored_gat(v, shot, read)
        assert torch.equal(fn(y)[..., 5:12, 2:9], fn(y[..., 5:12, 2:9]))
        assert torch.equal(fn(torch.tensor([0.0, 1.0])), torch.tensor([0.0, 1.0]))
        assert torch.isfinite(fn(y)).all()
    values = torch.randn(3, 5, 18, 22)
    torch.testing.assert_close(inverse_haar(haar(values)), values)


def test_likelihood_ball_censored_and_zero_strength_identity():
    rgb = torch.zeros(1, 3, 12, 12)
    raw = torch.full((1, 4, 6, 6), 0.25)
    colors = color_indices("GBRG")[None]
    var = torch.full_like(raw, 0.0001)
    out = DetailFlow.project(rgb, raw, var, colors)
    torch.testing.assert_close(mosaic(out, colors), torch.full_like(raw, 0.22), atol=1e-6, rtol=0)
    high = torch.full_like(rgb, 1.4)
    assert torch.equal(DetailFlow.project(high, torch.ones_like(raw), var, colors), high)
    assert DetailFlow().integrate(rgb, raw, var, colors, None, 0, 4) is rgb


def test_packed_unfolded_cpu_tiling_with_single_frame_conditioning():
    from demosaic.inference import restore_tiled

    model = JointDemosaic(
        ModelConfig(
            restoration_backbone="packed-unfolded",
            width=8,
            variance_stabilization=True,
            physical_anchors=True,
        )
    )
    raw = np.random.default_rng(1).random((53, 67), dtype=np.float32)
    opts = {
        "shot": 0.001,
        "read": 2e-6,
        "device": "cpu",
        "precision": "float32",
        "tile": 32,
        "overlap": 8,
        "batch_size": 2,
    }
    rgb, stats = restore_tiled(model, raw, color_indices("GRBG"), **opts)
    assert stats["packed_guide_shape"] == [27, 32]
    with pytest.raises(ValueError, match="DINO packed model"):
        restore_tiled(model, raw, color_indices("GRBG"), packed_guide_size=224, **opts)
    roi, _ = restore_tiled(model, raw, color_indices("GRBG"), roi=(5, 19, 25, 23), **opts)
    torch.testing.assert_close(roi, rgb[:, 19:42, 5:30])
    assert torch.isfinite(rgb).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA screen")
def test_screen_preserves_reference_on_native_flat_and_weak_crossings():
    from demosaic.scene_plane import restore_scene_detail

    rng = np.random.default_rng(81)
    yy, xx = np.mgrid[:768, :768]
    clean = 0.06 + 0.0005 * (
        np.cos(2 * np.pi * (0.104 * xx + 0.07 * yy)) + np.cos(2 * np.pi * (0.098 * xx - 0.084 * yy))
    )
    sd = np.sqrt(0.001 * clean + 1e-6)
    raw = (clean + rng.normal(size=xx.shape) * sd).astype("float32")
    packed = np.stack([raw[i // 2 :: 2, i % 2 :: 2] for i in range(4)])
    rgb = np.repeat(clean.astype("float32")[None], 3, 0)
    args = (rgb, packed, PATTERNS["BGGR"], (0, 0, 768, 768), (127, 155, 476, 381))
    kwargs = {"shot": 0.001, "read": 1e-6, "wb": np.ones(3), "matrix": np.eye(3)}
    reference, stats = restore_scene_detail(*args, **kwargs)
    got, actual = restore_scene_detail(*args, **kwargs, screen_device="cuda")
    np.testing.assert_array_equal(got, reference)
    assert stats == actual


def test_dark_estimator_recovers_temporal_row_and_read_variance():
    from demosaic.dark_frames import measure

    rng = np.random.default_rng(12)
    fixed = rng.normal(0.001, 0.0005, (1, 96, 160))
    rows = rng.normal(0, 0.002, (28, 96, 1))
    values = fixed + rows + rng.normal(0, 0.003, (28, 96, 160))
    estimate = measure(values)
    assert estimate["read_variance"] == pytest.approx(0.003**2, rel=0.03)
    assert estimate["row_variance"] == pytest.approx(0.002**2, rel=0.09)
    assert abs(estimate["bias"] - 0.001) < 0.0002


@pytest.mark.parametrize("selected", ["model", "ema"])
def test_mapped_inference_checkpoint_preserves_selected_weights_and_identity(
    tmp_path, monkeypatch, selected
):
    import dataclasses
    import hashlib

    from demosaic import inference_checkpoint
    from demosaic.inference import load_checkpoint

    monkeypatch.setattr(inference_checkpoint, "writable_path", lambda p: p.resolve())
    config = ModelConfig(
        restoration_backbone="packed-unfolded",
        width=8,
        physical_anchors=True,
        variance_stabilization=True,
    )
    model = JointDemosaic(config)
    weights = model.state_dict()
    state = {"model_config": dataclasses.asdict(config), "model": weights, "step": 12}
    if selected == "ema":
        state["ema"] = {k: v + 1 if v.is_floating_point() else v for k, v in weights.items()}
    original = tmp_path / "training.pt"
    torch.save(state, original)
    compact = inference_checkpoint.export(original, tmp_path / "weights.safetensors")
    restored, meta = load_checkpoint(compact)
    assert meta["source_checkpoint_sha256"] == hashlib.sha256(original.read_bytes()).hexdigest()
    assert meta["loaded_sha256"] == hashlib.sha256(compact.read_bytes()).hexdigest()
    assert meta["step"] == 12 and selected in meta
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in state[selected].items())
    with pytest.raises(ValueError):
        inference_checkpoint.export(original, compact)


def test_spatial_dark_and_shot_probes_preserve_phase_and_exclude_clipped_blocks():
    from analyze_dark_sweep import block_levels, dominance, plane_stats

    raw = np.full((16, 32), 0.05, dtype=np.float32)
    raw[::2, 1::2] = 0.2
    raw[0, 0] = 1
    levels = block_levels(raw)
    assert np.isnan(levels[0, 0]) and levels.shape == (2, 4)
    result = dominance(levels, 1, np.full(4, 0.1))
    assert result["fraction_shot_over_half"] == pytest.approx(2 / 7)
    noise = np.random.default_rng(4).normal(0, 0.012, (256, 256)).astype(np.float32)
    measured = plane_stats(noise, 1024, 16383)
    assert measured["adjacent_spatial_variance"] == pytest.approx(0.012**2, rel=0.035)
    assert measured["trimmed_adjacent_variance"] < measured["adjacent_spatial_variance"]
