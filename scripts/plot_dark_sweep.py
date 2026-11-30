"""Plot measured dark-field noise and the ISO100 shot/dark crossover."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(path):
    data = json.loads(path.read_text())
    rows = sorted(data["dark"], key=lambda r: r["iso"])
    scene = next(r for r in data["lit"] if r.get("same_iso_long_dark"))
    dark = next(r for r in rows if r["sha256"] in scene["dark_file_sha256"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    labels = ("R", "G on red row", "G on blue row", "B")
    colors = ("#9f343b", "#248354", "#387566", "#3967a1")
    x = np.array([r["iso"] for r in rows])
    levels = np.geomspace(1e-5, 0.5, 300)
    for i, (label, color) in enumerate(zip(labels, colors, strict=True)):
        linestyle = "--" if i == 2 else "-"
        y = [65535 * np.sqrt(r["phases"][i]["adjacent_spatial_variance"]) for r in rows]
        left.plot(x, y, "o", color=color, linestyle=linestyle, label=label, markersize=4)
        shot = scene["fit"]["shot"] * levels
        fraction = shot / (shot + dark["phases"][i]["adjacent_spatial_variance"])
        right.plot(levels, fraction * 100, color=color, linestyle=linestyle)
    left.set_xscale("log", base=2)
    left.set_xticks(x, labels=[str(k) for k in x])
    left.set_yscale("log")
    left.set_yticks([5, 10, 20, 40, 80, 160], labels=["5", "10", "20", "40", "80", "160"])
    left.set(
        xlabel="ISO", ylabel="Spatial dark RMS (DN16)", title="GFX100S, one 30-second dark per ISO"
    )
    left.legend(frameon=False, fontsize=8)
    right.set_xscale("log")
    right.set(
        xlabel="Mean linear signal (fraction of sensor white)",
        ylabel="Estimated shot share of variance (%)",
        title="GFX100S, 14-bit ISO100 illuminated sample",
        ylim=(0, 102),
    )
    right.axhline(50, linewidth=0.8, color=".45", linestyle=":")
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path.parent / "dark-and-shot.png", dpi=150)
    svg = path.parent / "dark-and-shot.svg"
    with plt.rc_context({"svg.hashsalt": "gfx100s-dark-sweep"}):
        fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    plot(p.parse_args().receipt)
