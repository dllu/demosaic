"""Plot uncertainty in amplitude transfer across matched optical boundaries."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from fixed_qualitative import sha

ZONES = ("intact", "outside-6-12", "outside-12-24", "outside-24-48", "outside-48-96")
LABELS = {
    "Quality": "Quality",
    "spectral-ca-measured": "Released Spectral CA",
    "spectral-ca-supported": "Local support",
    "spectral-ca-context": "Spatial support",
    "spectral-ca-directional": "Directional model",
    "spectral-ca-chromatic": "Chromatic support",
    "spectral-ca-boundary": "Boundary model",
    "spectral-ca-optical": "Optical inverse",
    "spectral-ca-optical-joint": "Joint optical decoder",
}
COLORS = ("#425466", "#af542f", "#80649f", "#247e80", "#1464a5", "#527a38")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("finite", type=Path)
    parser.add_argument("crossing", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    receipts = {}
    for file, ax, title in zip(
        (args.finite, args.crossing), axes, ("Both wire families end", "One wire family continues")
    ):
        result = json.loads(file.read_text())
        rows = result["rows"]
        methods = tuple(rows[0]["methods"])
        if not result["coupled_photons"]:
            raise ValueError("Matched photons are required")
        rng = np.random.default_rng(691351)
        draws = rng.integers(len(rows), size=(5000, len(rows)))
        data = {}
        for i, method in enumerate(methods):
            values = np.array(
                [[r["methods"][method][zone]["signed_transfer"] for zone in ZONES] for r in rows]
            )
            control = np.array(
                [[r["methods"]["Quality"][zone]["signed_transfer"] for zone in ZONES] for r in rows]
            )
            mean = values.mean(0)
            interval = np.percentile(values[draws].mean(1), [2.5, 97.5], axis=0)
            difference = values - control
            data[method] = {
                "means": mean.tolist(),
                "paired_delta_vs_quality": difference.mean(0).tolist(),
                "95pct_of_mean": interval.T.tolist(),
                "95pct_paired_delta": np.percentile(
                    difference[draws].mean(1), [2.5, 97.5], axis=0
                ).T.tolist(),
            }
            offset = (i - (len(methods) - 1) / 2) * 0.055
            ax.errorbar(
                np.arange(4) + offset,
                100 * mean[1:],
                yerr=100
                * np.maximum(0, np.stack((mean[1:] - interval[0, 1:], interval[1, 1:] - mean[1:]))),
                fmt="o-",
                ms=4,
                lw=1.4,
                color=COLORS[i],
                label=LABELS[method],
                capsize=2,
            )
        receipts[title] = {"source_sha256": sha(file), "cases": len(rows), "scores": data}
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_title(title)
        ax.set_xticks(range(4), ["6–12", "12–24", "24–48", "48–96"])
        ax.set_xlabel("Native pixels beyond the boundary")
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Contrast transferred into unchanged RAW (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False
    )
    fig.savefig(args.output.with_suffix(".png"), dpi=150)
    plt.close(fig)
    args.output.write_text(
        json.dumps(
            {
                "code_sha256": sha(Path(__file__)),
                "zones": ZONES,
                "uncertainty": "percentile bootstrap of independent scenes; paired within scene",
                "scenarios": receipts,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
