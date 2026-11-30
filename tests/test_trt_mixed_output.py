import pytest
import torch
from torch.nn import functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Uses the Triton RGB output kernel")
def test_mixed_output_accumulates_rounded_operands_in_float32():
    pytest.importorskip("triton")
    from demosaic.drunet_cuda import output_rgb
    from demosaic.precision import ieee_fp32

    generator = torch.Generator(device="cuda").manual_seed(83)
    hidden = torch.randn(2, 64, 17, 35, device="cuda", generator=generator).half()
    skip = torch.randn(hidden.shape, device="cuda", generator=generator) * 0.03
    weights = 0.01 * torch.randn(3, 64, 3, 3, device="cuda", generator=generator)
    with ieee_fp32():
        expected = F.conv2d(
            (hidden.float() + skip).half().float(), weights.half().float(), padding=1
        )
        result = output_rgb(hidden, skip, weights, fp16_inputs=True)
        ordered = output_rgb(hidden, skip, weights)
    assert result.dtype == torch.float32
    assert not torch.equal(result, ordered)
    torch.testing.assert_close(result, expected, rtol=2e-4, atol=2e-5)


def test_cli_mixed_output_requires_tensorrt():
    from demosaic.cli import configure_tensorrt, parser

    args = parser().parse_args(
        ["infer", "weights.pt", "input.raf", "output.tif", "--trt-mixed-output"]
    )
    with pytest.raises(ValueError, match="--trt-mixed-output requires"):
        configure_tensorrt(args, None, None)
