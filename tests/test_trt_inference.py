import json

import pytest
import torch

from demosaic.trt_inference import Engine, _plan, output_strides, prepare_tensorrt


def test_hwc8_strides_use_scalar_channel_elements():
    shape = (4, 64, 512, 512)
    expected = torch.empty(shape, device="meta", memory_format=torch.channels_last).stride()
    assert output_strides(shape, (2097152, 1, 4096, 8), 1, 8) == expected
    assert output_strides(shape, expected, -1, -1) == expected
    with pytest.raises(ValueError, match="vectorized"):
        output_strides((2, 7, 8, 8), (64, 1, 8, 1), 1, 8)


def test_cache_reuses_only_the_matching_complete_plan(tmp_path):
    builds = []

    def build():
        builds.append(1)
        return b"payload"

    def fetch():
        return _plan(tmp_path, "key", "trunk", build)

    assert fetch()[1]["compiled"]
    assert not fetch()[1]["compiled"]
    (tmp_path / "trunk.plan").write_bytes(b"truncated")
    assert fetch()[1]["compiled"]
    receipt = tmp_path / "trunk.json"
    identity = json.loads(receipt.read_text())
    for field in ("component", "cache_key"):
        receipt.write_text(json.dumps(identity | {field: "other"}))
        assert fetch()[1]["compiled"]
    receipt.write_text("{")
    assert fetch()[1]["compiled"]
    assert len(builds) == 5


def test_cpu_rejects_tensorrt_without_optional_runtime(tmp_path):
    with pytest.raises(ValueError, match="CUDA"):
        prepare_tensorrt(
            torch.nn.Linear(2, 2), {}, tmp_path, tile=64, batch_size=2, precision="float16"
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_real_hwc8_dynamic_batches_and_streams():
    trt = pytest.importorskip("tensorrt")
    from demosaic.trt_graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    graph = Graph(logger)
    value = graph.input("x", 8, 32)
    graph.output(graph.cast(value, trt.float16), "y")
    device = torch.device("cuda", torch.cuda.current_device())
    engine = Engine(
        trt.Runtime(logger), graph.serialize(4, 0), device, 32, 4, ("x",), (("y", torch.float16),)
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for stream in (torch.cuda.current_stream(), torch.cuda.Stream()):
            with torch.cuda.stream(stream):
                for batch in (4, 1, 3):
                    x = torch.randn(batch, 8, 32, 32, device=device)
                    assert engine.accepts(x)
                    (y,) = engine(x)
                    torch.testing.assert_close(y, x.half(), atol=0, rtol=0)
                    with torch.autocast("cuda", enabled=False):
                        assert not engine.accepts(x)
    assert engine.tiles == 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_sparse_measurement_projection_preserves_fp32_order(layout):
    pytest.importorskip("triton")
    from demosaic.cfa import PATTERNS, color_indices
    from demosaic.precision import ieee_fp32
    from demosaic.projection_cuda import project_measurements

    # Use all Bayer patterns and tile-dependent photometry. The odd width
    # exercises masked lanes in the last Triton block.
    rng = torch.Generator().manual_seed(2711)
    batch, height, width = 4, 17, 19
    colors = torch.stack([color_indices(pattern) for pattern in PATTERNS])
    row, col = torch.arange(height)[:, None], torch.arange(width)[None, :]
    mask = torch.nn.functional.one_hot(colors[:, 2 * (row % 2) + col % 2], 3).permute(0, 3, 1, 2)
    signal = torch.randn(batch, 1, height, width, generator=rng)
    anchors = torch.randn(batch, 15, 1, 1, generator=rng)
    condition = torch.cat((signal * mask, mask, anchors.expand(-1, -1, height, width)), 1)
    condition = condition.cuda().contiguous(memory_format=layout)
    adapter = torch.nn.Conv2d(21, 64, 1, device="cuda")
    with torch.no_grad(), ieee_fp32():
        # Explicit channel order also tests the rounding at the CFA mask
        # addition, independent of cuDNN's selected device-specific algorithm.
        expected = torch.zeros(batch, 64, height, width, device="cuda")
        for channel in range(21):
            expected = torch.addcmul(
                expected, condition[:, channel : channel + 1], adapter.weight[None, :, channel]
            )
        expected += adapter.bias[None, :, None, None]
        actual = project_measurements(adapter, condition)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, adapter(condition), rtol=2e-5, atol=2e-6)
        assert actual.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("channels_last", [True, False])
def test_output_rgb_preserves_native_skip_and_ordered_fp32_taps(channels_last):
    pytest.importorskip("triton")
    from demosaic.drunet_cuda import output_rgb

    generator = torch.Generator().manual_seed(1331)
    layout = torch.channels_last if channels_last else torch.contiguous_format
    batch, height, width = 2, 13, 21
    shape = (batch, 64, height, width)
    hidden = torch.randn(shape, generator=generator).half().cuda().contiguous(memory_format=layout)
    skip = torch.randn(shape, generator=generator).cuda().contiguous(memory_format=layout)
    weights = torch.randn(3, 64, 3, 3, generator=generator).cuda().contiguous(memory_format=layout)
    features = torch.nn.functional.pad(hidden.float() + skip, (1, 1, 1, 1))
    expected = skip.new_zeros(batch, 3, height, width)
    for y in range(3):
        for x in range(3):
            for channel in range(64):
                expected.addcmul_(
                    features[:, channel : channel + 1, y : y + height, x : x + width],
                    weights[None, :, channel, y, x, None, None],
                )
    result = output_rgb(hidden, skip, weights)
    assert result.dtype == torch.float32 and result.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("channels_last", [False, True])
def test_combined_input_head_preserves_bayer_projection_and_fp32_rgb(channels_last):
    pytest.importorskip("triton")
    from demosaic.cfa import PATTERNS, color_indices
    from demosaic.projection_cuda import project_input_head, project_measurements

    layout = torch.channels_last if channels_last else torch.contiguous_format
    batch, height, width = 4, 13, 21
    generator = torch.Generator().manual_seed(7331)

    def tensor(channels, h=height, w=width):
        return torch.randn(batch, channels, h, w, generator=generator).cuda()

    colors = torch.stack([color_indices(p) for p in PATTERNS])
    phase = 2 * (torch.arange(height)[:, None] % 2) + torch.arange(width) % 2
    mask = torch.nn.functional.one_hot(colors[:, phase], 3).permute(0, 3, 1, 2).cuda()
    camera = tensor(15, 1, 1).expand(-1, -1, height, width)
    condition = torch.cat((tensor(1) * mask, mask, camera), dim=1).contiguous(memory_format=layout)
    adapter = torch.nn.Conv2d(21, 64, 1).cuda()
    weights = torch.randn(64, 4, 3, 3, generator=generator).cuda().contiguous(memory_format=layout)
    rgb = tensor(3).contiguous(memory_format=layout)
    noise = tensor(1, 1, 1).expand(-1, -1, height, width)
    padded = torch.nn.functional.pad(torch.cat((rgb, noise), dim=1), (1, 1, 1, 1))
    with torch.inference_mode():
        expected = rgb.new_zeros(batch, 64, height, width)
        for y in range(3):
            for x in range(3):
                for channel in range(4):
                    expected.addcmul_(
                        padded[:, channel : channel + 1, y : y + height, x : x + width],
                        weights[None, :, channel, y, x, None, None],
                    )
        expected += project_measurements(adapter, condition)
        result = project_input_head(adapter, condition, rgb, noise, weights)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert result.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_half_encoder_changes_only_first_stage_residual_sums():
    trt = pytest.importorskip("tensorrt")
    from demosaic.pretrained_rgb import RgbRestorationTrunk
    from demosaic.trt_graph import Graph
    from demosaic.trt_half_encoder import HalfEncoderGraph

    net = RgbRestorationTrunk()
    logger = trt.Logger(trt.Logger.ERROR)

    def sum_types(graph_class):
        graph = graph_class(logger)
        graph.trunk(net, 32)
        assert graph.network.get_input(0).dtype == trt.float32
        assert graph.network.get_output(0).dtype == trt.float16
        sums = []
        for i in range(graph.network.num_layers):
            layer = graph.network.get_layer(i)
            if layer.type == trt.LayerType.ELEMENTWISE:
                sums.append(layer.get_output(0).dtype)
        return sums

    base, half = sum_types(Graph), sum_types(HalfEncoderGraph)
    assert base[:4] == [trt.float32] * 4
    assert half[:4] == [trt.float16] * 4
    assert base[4:] == half[4:]


def test_half_encoder_requires_trt_cache():
    from demosaic.cli import configure_tensorrt, parser

    args = parser().parse_args(["infer", "model.pt", "raw.raf", "out.tif", "--trt-fp16-encoder"])
    with pytest.raises(ValueError, match="requires --tensorrt-cache"):
        configure_tensorrt(args, None, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_packed_projection_reproduces_dense_head_for_mixed_bayer_patterns(layout):
    pytest.importorskip("triton")
    from demosaic.cfa import PATTERNS, color_indices
    from demosaic.pretrained_rgb import physical_rgb_features
    from demosaic.projection_cuda import project_input_head, project_measurements

    gen = torch.Generator(device="cuda").manual_seed(26031)
    raw = torch.randn(4, 4, 13, 17, device="cuda", generator=gen).contiguous(memory_format=layout)
    colors = torch.stack([color_indices(p, device="cuda") for p in PATTERNS])
    wb = torch.rand(4, 3, device="cuda", generator=gen) + 1
    matrix = torch.randn(4, 3, 3, device="cuda", generator=gen)
    noise_proxy = raw.new_tensor([0, 1, 0, 1]).reshape(4, 1, 1, 1)
    profiles = [(None, 0.8 + i / 10, bool(i % 2)) for i in range(4)]
    opts = {"stabilized": True, "photometry_profiles": profiles}
    with torch.inference_mode():
        _, rgb, noise, dense, _, _ = physical_rgb_features(
            raw, noise_proxy.expand_as(raw).contiguous(), colors, wb, matrix, **opts
        )
        _, new_rgb, new_noise, compact, _, _ = physical_rgb_features(
            raw, noise_proxy, colors, wb, matrix, packed_condition=True, **opts
        )
        torch.testing.assert_close(new_rgb, rgb, rtol=0, atol=0)
        torch.testing.assert_close(new_noise, noise, rtol=0, atol=0)
        adapter = torch.nn.Conv2d(21, 64, 1).cuda()
        weight = torch.randn(64, 4, 3, 3, device="cuda", generator=gen)
        for prepare in [
            lambda cond: project_measurements(adapter, cond),
            lambda cond: project_input_head(adapter, cond, rgb, noise, weight),
        ]:
            torch.testing.assert_close(prepare(compact), prepare(dense), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("cells", [(2, 2), (7, 19), (128, 128), (256, 256)])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_fused_malvar_matches_reflected_fp32_filters(cells, layout):
    pytest.importorskip("triton")
    from demosaic.cfa import PATTERNS, color_indices, malvar
    from demosaic.malvar_cuda import malvar as fused_malvar

    gen = torch.Generator(device="cuda").manual_seed(26041)
    packed = torch.randn(4, 4, *cells, device="cuda", generator=gen).contiguous(
        memory_format=layout
    )
    colors = torch.stack([color_indices(pattern, device="cuda") for pattern in PATTERNS])
    gains = torch.rand(4, 3, device="cuda", generator=gen) + 0.4
    # Include mixed CFA batches, signed sensor values, distinct colour gains,
    # broadcast calibration and a strided packed view with a nonzero offset.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for samples, labels, wb in [
            (packed, colors, None),
            (packed, colors, gains),
            (packed[:, :, :, 1::2] if cells[1] >= 4 else packed, colors[0], gains[0]),
        ]:
            torch.testing.assert_close(
                fused_malvar(samples, labels, wb), malvar(samples, labels, wb), rtol=0, atol=0
            )


def test_adaptive_preview_requires_compiled_inference():
    from demosaic.cli import configure_tensorrt, parser

    args = parser().parse_args(
        ["infer", "model.pt", "raw.raf", "out.tif", "--trt-adaptive-preview"]
    )
    with pytest.raises(ValueError, match="requires --tensorrt-cache"):
        configure_tensorrt(args, None, None)
