"""Phase geometry, scale routing and native postprocessing for fast export."""

import pytest
import torch

from demosaic import inference
from demosaic.cli import parser, resolve_inference_profile
from demosaic.fast_scene import (
    _native_reconstruction,
    bin_bayer,
    correct_flat_shading,
    restore_fast_scene,
)


def test_native_speed_profile_uses_native_tiles_and_compiled_mixed_precision():
    args = parser().parse_args(["infer", "model", "input", "output", "--native-speed"])
    resolve_inference_profile(args)
    assert (args.tile, args.overlap, args.batch_size, args.precision) == (1152, 64, 1, "float16")
    assert args.trt_adaptive_preview and args.trt_fp16_encoder and args.fused_vst
    assert args.tensorrt_cache and not args.fast_scene_detail
    args.fast_scene_detail = True
    with pytest.raises(ValueError, match="spatially binned"):
        resolve_inference_profile(args)


def test_native_100mp_matches_timed_export_and_respects_explicit_options():
    command = ["infer", "model", "input", "output"]
    cli = parser()
    preset = cli.parse_args(command + ["--native-100mp"])
    timed_flags = (
        "--native-speed --tile 1472 --overlap 16 --flat-shading --feather-overlap "
        "--residual-grain --trt-mixed-output --trt-preview-limit 16 --linear-headroom auto"
    )
    explicit = cli.parse_args(command + timed_flags.split())
    resolve_inference_profile(preset)
    resolve_inference_profile(explicit)
    assert vars(preset) == vars(explicit) | {"native_100mp": True}
    overrides = "--mesh-carriers --tile 1152 --overlap 64 --trt-preview-limit 0 --linear-headroom 1"
    custom = cli.parse_args(command + ["--native-100mp"] + overrides.split())
    resolve_inference_profile(custom)
    assert custom.mesh_carriers and custom.flat_shading
    assert (custom.tile, custom.overlap, custom.trt_preview_limit, custom.linear_headroom) == (
        1152,
        64,
        0,
        1.0,
    )
    plain = cli.parse_args(command)
    resolve_inference_profile(plain)
    assert (plain.overlap, plain.linear_headroom) == (64, 1.0)


def test_flat_shading_corrects_block_means_and_preserves_native_texture():
    y, x = torch.meshgrid(torch.arange(529), torch.arange(603), indexing="ij")
    texture = ((x + y) % 2 - 0.5) / 128
    target = torch.tensor([0.17, 0.11, 0.09])
    colors = [1, 2, 0, 1]
    raw = target[torch.tensor(colors)[2 * (y % 2) + (x % 2)]]
    base = target[:, None, None] + texture + 0.02

    def correct(buffer, origin):
        return correct_flat_shading(buffer, raw, colors, 0.001, 1e-6, origin=origin, device="cpu")

    whole = base.clone()
    assert correct(whole, (0, 0)) > 0
    torch.testing.assert_close(
        whole[:, 132:376, 132:376], (base - 0.02)[:, 132:376, 132:376], atol=2e-6, rtol=0
    )
    # Offset ROI abuts the partial last 8x8 block and crosses the 512-row work boundary.
    region = base[:, 64:, 80:].clone()
    correct(region, (80, 64))
    torch.testing.assert_close(region[:, 16:, 16:], whole[:, 80:, 96:], atol=1e-7, rtol=0)


@pytest.mark.parametrize("shape", [(2, 3), (39, 53), (64, 64)])
def test_bin_bayer_separates_phases_and_samples_correct_centers(shape):
    y, x = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")
    # Distinguish both greens as well as red and blue.
    phase = (2 * (y % 2) + x % 2).float()
    actual = bin_bayer(phase)
    yy, xx = torch.meshgrid(
        torch.arange(actual.size(0)), torch.arange(actual.size(1)), indexing="ij"
    )
    torch.testing.assert_close(actual, (2 * (yy % 2) + xx % 2).float())
    if min(shape) >= 4:
        sl = (slice(0, shape[0] // 4 * 2), slice(0, shape[1] // 4 * 2))
        plane = phase + 0.01 * x + 0.03 * y
        expected = actual + 0.01 * (2 * xx + 0.5) + 0.03 * (2 * yy + 0.5)
        torch.testing.assert_close(bin_bayer(plane)[sl], expected[sl])


@pytest.mark.parametrize("colors", [[0, 1, 1, 2], [1, 2, 0, 1], [1, 0, 2, 1], [2, 1, 1, 0]])
def test_native_spectral_recovery_crosses_stripes_and_preserves_color(colors):
    torch.set_num_threads(2)
    y, x = torch.meshgrid(torch.arange(561), torch.arange(265), indexing="ij")
    wave = 0.002 * torch.cos(2 * torch.pi * (0.09375 * x + 0.0625 * y))
    ground = torch.tensor([0.07, 0.13, 0.21])[:, None, None] + wave
    base = (ground - wave).contiguous()
    raw = ground.gather(0, torch.tensor(colors)[(2 * (y % 2) + x % 2)][None])[0]
    rgb = _native_reconstruction(raw, base, colors, 0, 1e-7)
    for ys in (slice(80, 420), slice(508, 516)):
        # Each region includes spectral-window seams and the latter crosses a work stripe.
        assert (rgb[:, ys, 62:-62] - ground[:, ys, 62:-62]).square().mean().sqrt() < 3e-4


def test_all_scales_share_native_grid_and_adc_applies_after_blend(monkeypatch):
    torch.set_num_threads(2)
    y, x = torch.meshgrid(torch.arange(149), torch.arange(181), indexing="ij")
    rgb_value = torch.tensor([0.12, 0.30, 0.08])
    colors = torch.tensor([2, 1, 1, 0])
    raw = rgb_value[colors[2 * (y % 2) + x % 2]]
    # Sharp detail in half of the frame forces native, half and quarter groups.
    raw[:, :95] += (x[:, :95] // 7 % 2) * 0.1
    original = raw.clone()

    def restore(_, atlas, colors, **kw):
        assert not kw["adc_detail"] and not kw["partial_clipping"] and kw["overlap"] == 0
        assert atlas.shape[0] % kw["tile"] == 0
        return rgb_value[:, None, None].expand(3, *atlas.shape), {
            "seconds": 0,
            "compute_precision": "float32",
        }

    monkeypatch.setattr(inference, "restore_tiled", restore)
    options = {
        "tile": 64,
        "overlap": 16,
        "batch_size": 1,
        "device": "cpu",
        "adc_detail": True,
        "partial_clipping": True,
    }
    rgb, stats = restore_fast_scene(None, raw, colors, shot=0, read=0, **options)
    assert rgb.shape == (3, *raw.shape) and stats["adc_detail"]["applied"]
    assert set(stats["fast_scene_detail"]["groups"]) == {1, 2, 4}
    assert stats["partial_clipping"]["active_grid_locations"] == 0
    measured = rgb.gather(0, colors[2 * (y % 2) + x % 2][None])[0]
    assert torch.equal(measured, original)
    assert torch.equal(raw, original)
    roi, _ = restore_fast_scene(None, raw, colors, shot=0, read=0, roi=(51, 37, 35, 27), **options)
    assert torch.equal(roi, rgb[:, 37:64, 51:86])


@pytest.mark.parametrize(
    "raw,shot,read",
    [
        (torch.ones(1, 8), 0, 0),
        (torch.full((4, 4), float("nan")), 0, 0),
        (torch.ones(4, 4), float("inf"), 0),
        (torch.ones(4, 4), 0, -1),
    ],
)
def test_invalid_sensor_data_rejected_before_model(raw, shot, read):
    with pytest.raises(ValueError):
        restore_fast_scene(None, raw, [0, 1, 1, 2], shot=shot, read=read, device="cpu")


def test_batch_validates_paths_across_all_jobs_before_export(tmp_path):
    import json

    from fast_scene_batch import read_jobs

    camera = tmp_path / "photo.raf"
    camera.touch()
    manifest = tmp_path / "jobs.json"
    checkpoint = tmp_path / "corpus.pt"
    output = tmp_path / "restored.tif"
    job = {"input": str(camera), "output": str(output), "shot": 0.00128, "read": 6.5536e-6}
    manifest.write_text(json.dumps([job]))
    assert read_jobs(manifest, checkpoint) == [(camera, output, 0.00128, 6.5536e-6)]
    manifest.write_text(json.dumps([job, {**job, "output": str(output.with_suffix(".tiff"))}]))
    with pytest.raises(ValueError, match="distinct"):
        read_jobs(manifest, checkpoint)
    output.with_suffix(".json").touch()
    manifest.write_text(
        json.dumps(
            [
                job,
                {
                    **job,
                    "input": str(output.with_suffix(".json")),
                    "output": str(tmp_path / "next.tif"),
                },
            ]
        )
    )
    with pytest.raises(ValueError, match="overwrite"):
        read_jobs(manifest, checkpoint)


def test_flat_shading_sparse_strips_agree_with_full_interpolation(monkeypatch):
    import torch.nn.functional as F

    from demosaic import fast_scene

    h, w = 547, 611
    rng = torch.Generator().manual_seed(34)
    data = torch.rand(3, h, w, generator=rng) * 1.5 - 0.1
    confidence = torch.zeros(1, 1, h // 8 + 1, w // 8 + 1)
    confidence[:, :, 0:3, 3:8] = 1
    confidence[:, :, 31:33, 38:42] = 0.7
    confidence[:, :, -1, -2:] = 0.5
    numerator = torch.rand(1, 3, *confidence.shape[-2:], generator=rng) * confidence
    field = torch.cat((numerator, confidence), 1)
    monkeypatch.setattr("demosaic.flat_shading._flat_field", lambda *args: field)

    mean = F.pad(F.avg_pool2d(data[None], 8, 8), (0, 1, 0, 1), mode="replicate")
    delta = F.interpolate(
        numerator - mean * confidence, scale_factor=8, mode="bilinear", align_corners=False
    )
    expected = data + delta[0, :, :h, :w]
    got = fast_scene.correct_flat_shading(
        data, data[0], [0, 1, 1, 2], 0.01, 0, origin=(0, 0), device="cpu"
    )
    assert got == int(confidence.count_nonzero())
    torch.testing.assert_close(data, expected, atol=0, rtol=0)
