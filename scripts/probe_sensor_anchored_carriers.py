"""Measure tile invariance and runtime for a four-phase carrier component on a fixed sensor grid."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from fixed_qualitative import REGISTRY, checked, sha
from probe_optical_carriers import design_terms, discover, predictions, smooth

from demosaic.io import read_raw
from demosaic.lateral_ca import RadialCA


def estimate_window(raw, colors, origin, field, shape, noise):
    y, x = np.indices(raw.shape) + np.array(origin[::-1])[:, None, None]
    phase = y % 2 * 2 + x % 2
    offsets = [field.offset(x.mean(), y.mean(), shape, c) for c in colors]
    green = colors[phase] == 1
    guide = smooth(raw * green, 4) / smooth(green.astype(float), 4).clip(1e-8)
    pixel = np.ones_like(green)
    g = tuple(np.flatnonzero(colors == 1))
    peaks = discover(raw, phase, pixel, offsets, noise, g)
    terms = design_terms(peaks)
    out = predictions(raw, phase, colors, pixel, (y, x), offsets, noise, terms, len(peaks), guide)
    return out["guided"] - out["base"]


def component(raw, colors, field, roi, noise, *, anchor=(0, 0), cache=None):
    x, y, w, h = roi
    stride = 64
    side = 128
    win = np.outer(np.hanning(side + 2)[1:-1], np.hanning(side + 2)[1:-1])
    result = np.zeros((h, w))
    total = np.zeros((h, w))
    if cache is None:
        cache = {}

    def origins(q, n, offset, limit):
        wanted = range(((q - side - offset) // stride + 1) * stride + offset, q + n, stride)
        return np.unique(np.clip(list(wanted), 0, limit - side))

    for yy in origins(y, h, anchor[1], raw.shape[0]):
        for xx in origins(x, w, anchor[0], raw.shape[1]):
            k = int(xx), int(yy)
            if k not in cache:
                cache[k] = estimate_window(
                    raw[yy : yy + side, xx : xx + side], colors, k, field, raw.shape, noise
                )
            l, r = max(x, xx), min(x + w, xx + side)
            t, b = max(y, yy), min(y + h, yy + side)
            target = np.s_[t - y : b - y, l - x : r - x]
            src = np.s_[t - yy : b - yy, l - xx : r - xx]
            result[target] += cache[k][src] * win[src]
            total[target] += win[src]
    return result / total.clip(1e-12)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    fixed = Path("docs/results/ca-optical-inverse-v1/fixed-run.json")
    r = json.loads(fixed.read_text())
    cfg = json.loads(REGISTRY.read_text())
    rows = []
    for scene, key in [
        ("cab", "cab/iso6400/fine-green-mesh-left"),
        ("cab", "cab/iso6400/fine-green-mesh-right"),
        ("platform", "platform/station-fit/overcast-sky"),
    ]:
        record = r["cases"][key]
        source = cfg["sources"][cfg["scenes"][scene]["input"]]
        raw, meta = read_raw(checked(Path(source["path"]), source["sha256"]))
        field = RadialCA(**record["joint_ca"]["profile"])
        colors = np.array(["RGB".index(c) for c in meta.pattern])
        noise = tuple(record["noise"][k] for k in ("shot", "read"))
        roi = record["sensor_xywh"]
        x, y, w, h = roi
        start = time.monotonic()
        base = component(raw, colors, field, roi, noise)
        elapsed = time.monotonic() - start
        # Recompute fits from full sensor values. Neither request can reuse a prior map.
        overlapping = component(raw, colors, field, (x + 20, y + 16, w - 32, h - 32), noise)
        changed = component(raw, colors, field, roi, noise, anchor=(18, 10))
        rows.append(
            {
                "case": key,
                "source_sha256": source["sha256"],
                "sensor_xywh": roi,
                "seconds_cpu": elapsed,
                "component_rms_dn16": float(65535 * np.sqrt(np.mean(base**2))),
                "max_difference_cropped_request_dn16": float(
                    65535 * np.max(abs(overlapping - base[16 : 16 + h - 32, 20 : 20 + w - 32]))
                ),
                "reanchored_rms_dn16": float(65535 * np.sqrt(np.mean((changed - base) ** 2))),
            }
        )
    args.output.write_text(
        json.dumps(
            {
                "source_sha256": sha(Path(__file__)),
                "estimator_sha256": sha(Path(__file__).with_name("probe_optical_carriers.py")),
                "fixed_sha256": sha(fixed),
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
