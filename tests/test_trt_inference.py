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
