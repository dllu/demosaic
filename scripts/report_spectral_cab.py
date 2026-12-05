"""Native summary crops, signed star profiles and smooth-sky measurements from fixed runs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from fixed_qualitative import CACHE, REGISTRY, checked, sha
from PIL import Image
from report_fixed_qualitative import board
from review_ca_plaque import edge_metrics, residual_offsets
from scipy.ndimage import fourier_shift, gaussian_filter


def plot_wire_profiles(path, output, entries, sample, candidate):
    """Fold the actual green pixels by the local wire phase of the reference."""
    contrast = json.loads(path.read_text())
    source = (
        Path(__file__).resolve().parents[1]
        / "docs/results/spectral-ca-detail-v1/cab-observations.npz"
    )
    cross_sections = {}
    with np.load(checked(source, contrast["crop_bundle_sha256"])) as observations:
        fig, axes = plt.subplots(
            2, 2, figsize=(8.5, 5.5), layout="constrained", sharex=True, sharey=True
        )
        colors = {
            "ISO 100 reference": "#24272a",
            "Noisy ISO 6400": "#939ba5",
            "Quality": "#b64f34",
            "Direct CA": "#9b73a6",
            candidate: "#087c78",
        }
        result = {
            "contrast_receipt_sha256": sha(path),
            "reference_crops_sha256": sha(source),
            "cases": {},
        }
        bins = 24
        centers = (np.arange(bins) + 0.5) / bins - 0.5
        for col, side in enumerate(("left", "right")):
            name = f"fine-green-mesh-{side}"
            case = f"cab/iso6400/{name}"
            cfg = contrast["cases"][case]
            reference = observations[f"{name}_reference_rgb"]
            h, w = reference.shape
            window = np.outer(np.hanning(h), np.hanning(w))
            yy, xx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
            ref_spectrum = np.fft.fft2((reference - gaussian_filter(reference, 6)) * window)
            panels = {
                "ISO 100 reference": reference,
                "Noisy ISO 6400": observations[f"{name}_noisy_rgb"],
            }
            for label, run in entries.items():
                checked(
                    CACHE / "runs" / run / case / "linear.npy", cfg["models"][run]["sensor_sha256"]
                )
                panels[label] = sample(label, case, linear=True)[1]
            delta = -np.asarray(cfg["input_registration_xy"])[::-1]
            result["cases"][case] = []
            phases = []
            for row, (fx, fy) in enumerate(cfg["frequencies"]):
                analytic = np.fft.ifft2(
                    ref_spectrum * (np.hypot(xx - fx, yy - fy) < contrast["bands_radius"])
                )
                phase = np.angle(analytic) / (2 * np.pi)
                phases.append(phase)
                index = np.minimum(((phase + 0.5) * bins).astype(int), bins - 1)
                weights = np.bincount(index.ravel(), window.ravel(), minlength=bins)
                profiles = {}
                for label, image in panels.items():
                    detail = (image - gaussian_filter(image, 6)) / np.average(image, weights=window)
                    if label != "ISO 100 reference":
                        detail = np.fft.ifft2(fourier_shift(np.fft.fft2(detail), delta)).real
                    average = (
                        np.bincount(index.ravel(), (window * detail).ravel(), minlength=bins)
                        / weights
                    )
                    profiles[label] = average.tolist()
                    axes[row, col].plot(
                        centers,
                        average * 100,
                        label=label,
                        color=colors[label],
                        lw=1.9 if label in ("ISO 100 reference", candidate) else 1.1,
                        linestyle=":" if label == "Noisy ISO 6400" else "-",
                    )
                result["cases"][case].append(
                    {
                        "frequency_xy": [fx, fy],
                        "phase_cycles": centers.tolist(),
                        "profiles": profiles,
                    }
                )
                ax = axes[row, col]
                ax.set_title(
                    f"{side.capitalize()} cab mesh, direction {row + 1}", loc="left", fontsize=10
                )
                ax.axhline(0, color="#777777", lw=0.5)
            cross_sections[side] = crossing_profiles(panels, phases, window, delta)
        plot_crossings(cross_sections, path, output, candidate)
        fig.supxlabel("Local wire phase in the ISO 100 reference (cycles)")
        fig.supylabel("Green modulation (% of mean exposure)")
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="outside upper center",
            ncols=5,
            frameon=False,
        )
        fig.savefig(output / "wire-profiles.png", dpi=145)
        plt.close(fig)
        (output / "wire-profiles.json").write_text(json.dumps(result, indent=2) + "\n")


def crossing_profiles(panels, phases, window, delta, bins=12):
    """Fold the entire registered crop into cells of the two reference wire phases."""
    y, x = [np.minimum(((phase + 0.5) * bins).astype(int), bins - 1) for phase in phases]
    indices = (y * bins + x).ravel()
    weights = np.bincount(indices, window.ravel(), minlength=bins**2)
    if (weights <= 0).any():
        raise ValueError("Missing phase bin")
    labels = np.indices((bins, bins)).reshape(2, -1)
    # Use one intercept and one coefficient per non-reference row or column.
    design = np.column_stack((np.ones(len(weights)), *(np.eye(bins)[a, 1:] for a in labels)))
    profiles, interactions = {}, {}
    for label, image in panels.items():
        detail = (image - gaussian_filter(image, 6)) / np.average(image, weights=window)
        if label != "ISO 100 reference":
            detail = np.fft.ifft2(fourier_shift(np.fft.fft2(detail), delta)).real
        cell = np.bincount(indices, (window * detail).ravel(), minlength=bins**2) / weights
        additive = np.linalg.lstsq(
            design * np.sqrt(weights[:, None]), cell * np.sqrt(weights), rcond=None
        )[0]
        profiles[label] = cell
        interactions[label] = cell - design @ additive
    ref = profiles["ISO 100 reference"]
    ref_interaction = interactions["ISO 100 reference"]

    def rms(values):
        return np.sqrt(np.average(values**2, weights=weights))

    return {
        "bin_weight": weights.reshape(bins, bins).tolist(),
        "panels": {
            label: {
                "mean_green_contrast": cell.reshape(bins, bins).tolist(),
                "relative_cell_rmse": float(rms(cell - ref) / rms(ref)),
                "relative_crossing_interaction_rmse": float(
                    rms(interactions[label] - ref_interaction) / rms(ref_interaction)
                ),
                "interaction_fraction_of_reference_energy": float(
                    (rms(ref_interaction) / rms(ref)) ** 2
                ),
            }
            for label, cell in profiles.items()
        },
    }


def plot_crossings(rows, receipt, output, candidate):
    labels = ("Noisy ISO 6400", "Quality", candidate, "ISO 100 reference")
    fig, axes = plt.subplots(2, len(labels), figsize=(9.2, 4.65), layout="constrained")
    limit = max(
        abs(np.array(r["panels"]["ISO 100 reference"]["mean_green_contrast"])).max()
        for r in rows.values()
    )
    for i, (side, data) in enumerate(rows.items()):
        for j, label in enumerate(labels):
            ax = axes[i, j]
            z = np.array(data["panels"][label]["mean_green_contrast"])
            im = ax.imshow(
                z * 100,
                vmin=-limit * 100,
                vmax=limit * 100,
                cmap="BrBG",
                origin="lower",
                extent=(-0.5, 0.5, -0.5, 0.5),
                interpolation="nearest",
            )
            ax.set(xticks=[-0.5, 0, 0.5], yticks=[-0.5, 0, 0.5])
            ax.tick_params(labelbottom=i == 1, labelleft=j == 0, labelsize=8)
            if j == 0:
                ax.set_ylabel(f"{side.capitalize()} crop")
            if i == 0:
                ax.set_title(label, fontsize=10)
    fig.supxlabel("Wire phase in each direction (cycles)")
    fig.colorbar(im, ax=axes, label="Green modulation (% of mean exposure)", shrink=0.8)
    fig.savefig(output / "wire-crossings.png", dpi=145)
    plt.close(fig)
    result = {"contrast_receipt_sha256": sha(receipt), "cases": rows}
    (output / "wire-crossings.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--contrast",
        type=Path,
        help="Plot registered wire profiles from the signed contrast receipt",
    )
    p.add_argument("--candidate-label", default="Spectral CA")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ref = CACHE / "references" / sha(REGISTRY)
    refs = json.loads((ref / "hashes.json").read_text())
    entries = {
        "Quality": "plaque-v1-quality",
        "Direct CA": "direct-ca-v1-release",
        args.candidate_label: args.run,
    }
    runs = {k: CACHE / "runs" / r for k, r in entries.items()}
    receipts = {k: json.loads((r / "receipt.json").read_text()) for k, r in runs.items()}
    for rec in receipts.values():
        if rec["references_sha256"] != sha(ref / "hashes.json") or rec["registry_sha256"] != sha(
            REGISTRY
        ):
            raise ValueError("Mismatched fixed observation or display transform")

    def sample(label, case, linear=False):
        record = receipts[label]["cases"][case]
        if linear:
            return np.load(checked(runs[label] / case / "linear.npy", record["sensor_chw_sha256"]))
        with Image.open(checked(runs[label] / case / "restored.png", record["png_sha256"])) as im:
            return im.convert("RGB")

    if args.contrast:
        plot_wire_profiles(args.contrast, args.output, entries, sample, args.candidate_label)

    rows = []
    for side in ("left", "right"):
        name = f"fine-green-mesh-{side}"
        case = f"cab/iso6400/{name}"
        iso100 = f"cab/{name}/iso100-ahd.png"
        with Image.open(checked(ref / iso100, refs[iso100])) as im:
            panels = [(k, sample(k, case)) for k in runs] + [
                ("ISO 100 reference", im.convert("RGB"))
            ]
        rows.append((f"{side.capitalize()} cab mesh   ISO 6400   +4 EV", panels))
    board(args.output / "cab-native.png", rows)

    report = {"registry_sha256": sha(REGISTRY), "runs": entries, "models": {}}
    case = "plaque/plaque-fit/celebration"
    spec = json.loads(REGISTRY.read_text())["scenes"]["plaque"]["regions"]["celebration"][
        "star_profile"
    ]
    row = spec["row_in_crop"]
    fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(9, 5.5), layout="constrained")
    for (label, run), ax in zip(runs.items(), axes):
        plaque = sample(label, case, linear=True)
        measured = {
            str(y): [
                edge_metrics(plaque, y, c, s, sign)
                for c, spans in zip(spec["centers_in_crop"], spec["dark_window_distances"])
                for sign, s in zip((-1, 1), spans)
            ]
            for y in [row, *spec["verification_rows"]]
        }
        line = plaque[:, row, 178:301] * 65535
        for channel, color in enumerate(("#ba3228", "#25893c", "#3267ad")):
            ax.plot(np.arange(178, 301), line[channel], color=color, lw=1.2, label="RGB"[channel])
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_ylabel("DN16")
        skycase = "platform/station-fit/overcast-sky"
        sky = sample(label, skycase, linear=True)
        parent = sample("Quality", skycase, linear=True)
        png = np.asarray(sample(label, skycase)).astype(float)
        baseline = np.asarray(sample("Quality", skycase)).astype(float)
        sky_scores = {
            "parent_rgb_rms_dn16": float(np.mean((sky - parent) ** 2) ** 0.5 * 65535),
            "highpass_rgb_rms_dn16": float(
                np.mean((sky - gaussian_filter(sky, (0, 6, 6))) ** 2) ** 0.5 * 65535
            ),
            "display_rgb_rms_codes": float(np.mean((png - baseline) ** 2) ** 0.5),
        }
        report["models"][label] = {
            "checkpoint": receipts[label]["checkpoint_sha256"],
            "sky": sky_scores,
            "star_metrics": measured,
            "plaque_offsets": residual_offsets(plaque),
            "star_row_dn16": line.tolist(),
        }
    axes[0].legend(ncol=3, loc="upper right")
    axes[-1].set_xlabel("Sensor column within plaque crop (row 3601)")
    fig.savefig(args.output / "stars.png", dpi=145)
    plt.close(fig)
    (args.output / "native-checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
