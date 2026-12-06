from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

d = Path("docs/results/unified-green-lattice-reference")
j = json.loads((d / "contrast.json").read_bytes())
colors = ["#143957", "#3c78a8", "#c87512", "#46794a"]
methods = ["observed", "plaque-v1-quality", "circular-pupil-576", "psf-initialized-32000"]
labels = ["Measured green sites", "Quality", "Circular-pupil decoder", "PSF decoder, 32k"]
markers = ["o", "s", "^", "D"]
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
for side, ax in zip(["left", "right"], axes):
    case = j["cases"]["cab/iso6400/fine-green-mesh-" + side]
    for k, (name, c, m) in enumerate(zip(methods, colors, markers)):
        for i, fold in enumerate(case["folds"]):
            a = np.asarray(fold["contrast"][name])
            x = np.array([0.0, 1.0]) + (k - 1.5) * 0.135 + (i - 0.5) * 0.036
            if name == "observed":
                err = fold["conditional_sensor_noise_interval"]
                ax.errorbar(
                    x,
                    a,
                    np.stack((a - err["lower"], err["upper"] - a)),
                    fmt="none",
                    color=c,
                    capsize=3,
                    linewidth=1,
                )
            ax.scatter(x, a, s=39, marker=m, color=c, facecolor="white" if i else c, zorder=4)
    ax.axhline(50, ls="--", color="#777777", lw=1)
    ax.set(
        xlim=(-0.4, 1.4),
        ylim=(0, 102),
        xticks=[0, 1],
        xticklabels=["First diagonal", "Second diagonal"],
    )
    ax.set_title(side.title() + " cab crop", loc="left")
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Modulation relative to the ISO 100 reference (%)")
fig.legend(
    [Line2D([0], [0], marker=m, color=c, ls="") for c, m in zip(colors, markers)],
    labels,
    loc="outside lower center",
    ncol=4,
    frameon=False,
    fontsize=9,
)
fig.suptitle("Ochanomizu at ISO 6400 · independently aligned green lattices", fontsize=13)
fig.savefig(d / "two-green-phases.png", dpi=145)
plt.close(fig)
