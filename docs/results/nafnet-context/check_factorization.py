"""Check a cheaper 96 px pooling expression on the feature grids used by the probes."""

import json

import torch
from torch.nn import functional as F


def factored(x, stride):
    cells = F.avg_pool2d(x, stride, stride)
    return F.avg_pool2d(cells, 3, 1, padding=1, count_include_pad=False)


def main():
    torch.manual_seed(29384)
    results = []
    for extent in (256, 320, 384):
        for level in range(5):
            size, stride = extent >> level, 32 >> level
            x = torch.randn(2, 8, size, size, dtype=torch.float64)
            x[0, 0].fill_(1)
            x[0, 1].zero_()
            x[0, 1, 0, 0] = 1
            reference = F.avg_pool2d(x, 3 * stride, stride, padding=stride, count_include_pad=False)
            candidate = factored(x, stride)
            torch.testing.assert_close(reference, candidate, rtol=0, atol=1e-12)
            results.append(
                {
                    "extent": extent,
                    "level": level,
                    "max_abs": (reference - candidate).abs().max().item(),
                }
            )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
