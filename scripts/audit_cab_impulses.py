"""Check whether the compact network's dark specks coincide with exceptional detector readings."""

from pathlib import Path
import argparse, json
import numpy as np
from scipy.ndimage import median_filter, minimum_filter, maximum_filter
from fixed_qualitative import sha, read_raw, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", required=True, action="append")
    args = parser.parse_args()
    r = Path(".cache/fixed-qualitative")
    src = next((r / "sources").glob("*DSCF3842*.raf"))
    raw, meta = read_raw(src)
    raw = np.asarray(raw)
    labels = args.run
    receipts = {k: json.loads((r / "runs" / k / "receipt.json").read_text()) for k in labels}
    cases = {}
    for side in ["left", "right"]:
        k = "cab/iso6400/fine-green-mesh-" + side
        case = receipts[labels[-1]]["cases"][k]
        x, y, w, h = case["sensor_xywh"]
        shot, read = case["noise"]["shot"], case["noise"]["read"]
        t = raw[y - 8 : y + h + 8, x - 8 : x + w + 8].copy()
        z = np.empty_like(t)
        for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            phase = t[a::2, b::2]
            me = median_filter(phase, 5, mode="reflect")
            z[a::2, b::2] = (phase - me) / np.sqrt(shot * np.maximum(me, 0) + read)
        outliers = np.maximum(-minimum_filter(z, 5), maximum_filter(z, 5))[8:-8, 8:-8]
        cool = (-minimum_filter(z, 5))[8:-8, 8:-8]
        hot = maximum_filter(z, 5)[8:-8, 8:-8]
        val = {}
        for label in labels:
            p = r / "runs" / label / k / "linear.npy"
            rec = receipts[label]["cases"][k]
            assert rec["sensor_xywh"] == case["sensor_xywh"] and rec["noise"] == case["noise"]
            im = np.load(checked(p, rec["sensor_chw_sha256"]))
            assert im.shape == (3, h, w)
            # Dark isolated green spots are visually conspicuous even on weakly colored wire.
            low = (median_filter(im[1], 7) - im[1]) * 65535
            inner = np.zeros((h, w), dtype=bool)
            inner[8:-8, 8:-8] = True
            centers = inner & (low == maximum_filter(low, 7))
            yy, xx = np.where(centers)
            order = np.argsort(low[yy, xx])[-20:][::-1]
            yy, xx = yy[order], xx[order]
            d = {
                "interior_peak_dn16": float(np.max(low[inner])),
                "top20_median_dn16": float(np.median(low[yy, xx])),
                "top20_nearest_raw_abs_z_median": float(np.median(outliers[yy, xx])),
                "top20_cold_z_median": float(np.median(cool[yy, xx])),
                "top20_hot_z_median": float(np.median(hot[yy, xx])),
                "top20_near_over_five_sigma": int((outliers[yy, xx] > 5).sum()),
                "top20": [
                    [int(x + u), int(y + v), float(low[v, u]), float(cool[v, u]), float(hot[v, u])]
                    for u, v in zip(xx, yy)
                ],
            }
            val[label] = d
        cases[k] = {
            "noise": case["noise"],
            "roi": case["sensor_xywh"],
            "random_nearest_abs_z_median": float(np.median(outliers[inner])),
            "random_nearest_over_five_sigma_fraction": float(np.mean(outliers[inner] > 5)),
            "models": val,
        }
    res = {
        "source": sha(src),
        "program": sha(Path(__file__)),
        "checkpoints": {k: r["checkpoint_sha256"] for k, r in receipts.items()},
        "cases": cases,
    }
    args.output.write_text(json.dumps(res, indent=2) + "\n")
    for k, c in cases.items():
        print(
            k,
            c["random_nearest_abs_z_median"],
            [
                (
                    l,
                    round(t["top20_median_dn16"], 1),
                    t["top20_near_over_five_sigma"],
                    round(t["top20_cold_z_median"], 2),
                    round(t["top20_hot_z_median"], 2),
                )
                for l, t in c["models"].items()
            ],
        )


if __name__ == "__main__":
    main()
