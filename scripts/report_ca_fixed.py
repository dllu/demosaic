"""Native review of Fast, Quality and calibrated Quality on the standing scenes."""

import argparse
from pathlib import Path

import numpy as np
from fixed_qualitative import CACHE, REGISTRY, checked, load_json, sha, write_json
from PIL import Image
from report_fixed_qualitative import board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    for role in ("fast", "quality", "joint"):
        parser.add_argument("--" + role)
    parser.add_argument(
        "--compare",
        action="append",
        nargs=2,
        metavar=("LABEL", "RUN"),
        help="Add a caption and the corresponding fixed replay label",
    )
    parser.add_argument(
        "--scene", action="append", help="Include all registered profiles and regions of this scene"
    )
    parser.add_argument(
        "--direct", help="Native standalone CA run to compare with the previous joint fit"
    )
    parser.add_argument("--spectral", help="Calibrated spectral measurement run label")
    parser.add_argument("--previous-spectral", help="Matched spectral parent run label")
    parser.add_argument("--reference-label", default="Spectral parent")
    parser.add_argument("--candidate-label", default="Spectral CA")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    registry = load_json(REGISTRY)
    if args.scene and set(args.scene) - registry["scenes"].keys():
        parser.error("Unknown standing scene")
    digest = sha(REGISTRY)
    refs = CACHE / "references" / digest
    ref_hashes = load_json(refs / "hashes.json")
    runs = {
        name: CACHE / "runs" / key
        for name, key in (("Fast", args.fast), ("Quality", args.quality), ("Joint CFA", args.joint))
        if key
    }
    if args.direct:
        runs["Direct CA"] = CACHE / "runs" / args.direct
    if args.previous_spectral:
        runs[args.reference_label] = CACHE / "runs" / args.previous_spectral
    if args.spectral:
        runs[args.candidate_label] = CACHE / "runs" / args.spectral
    for name, key in args.compare or []:
        if name in runs:
            parser.error(f"Duplicate panel label: {name}")
        runs[name] = CACHE / "runs" / key
    if not runs:
        parser.error("Select at least one fixed replay")
    receipts = {name: load_json(path / "receipt.json") for name, path in runs.items()}
    for receipt in receipts.values():
        assert receipt["registry_sha256"] == digest and receipt["references_sha256"] == sha(
            refs / "hashes.json"
        )
    published = {
        "registry_sha256": digest,
        "reference_hashes": ref_hashes,
        "runs": {
            name: {
                "label": path.name,
                "receipt_sha256": sha(path / "receipt.json"),
                "checkpoint_sha256": receipts[name]["checkpoint_sha256"],
                "component_sha256": receipts[name].get("component_sha256"),
            }
            for name, path in runs.items()
        },
        "cases": {},
    }

    def reference(scene_name, name, label):
        filename = f"{scene_name}/{name}/{label}.png"
        with Image.open(checked(refs / filename, ref_hashes[filename])) as image:
            return image.convert("RGB")

    groups = {}
    for scene_name, scene in registry["scenes"].items():
        if args.scene and scene_name not in args.scene:
            continue
        for profile in scene["profiles"]:
            for name, reg in scene["regions"].items():
                key = f"{scene_name}/{profile}/{name}"

                panels = [("Noisy CFA", reference(scene_name, name, "noisy"))]
                record = {}
                for mode, path in runs.items():
                    sample = receipts[mode]["cases"][key]
                    with Image.open(
                        checked(path / key / "restored.png", sample["png_sha256"])
                    ) as im:
                        panels.append((mode, im.convert("RGB")))
                    record[mode] = sample
                    if name == "grid-shift":
                        base = np.load(
                            checked(path / key / "linear.npy", sample["sensor_chw_sha256"])
                        )
                        shifted = np.load(
                            checked(path / key / "shifted.npy", sample["shifted_sensor_chw_sha256"])
                        )
                        record[mode]["grid_shift_rms_dn16"] = float(
                            np.sqrt(np.mean((base - shifted) ** 2)) * 65535
                        )
                for ident, title in (
                    ("exact-target", "Exact GT"),
                    ("iso100-ahd", "ISO 100 reference"),
                    ("jpeg-6400", "JPEG ISO 6400"),
                    ("jpeg-100", "JPEG ISO 100"),
                ):
                    if ident in reg["panels"]:
                        panels.append((title, reference(scene_name, name, ident)))
                if "camera_jpeg" in reg:
                    panels.append(("Camera JPEG", reference(scene_name, name, "camera-jpeg")))
                group = (
                    scene_name if scene_name in ("platform", "cab", "plaque") else "exact-targets"
                )
                if scene_name == "ifc":
                    group = "ifc-" + profile
                    # Only trim the montage view. The verified saved panels and
                    # linear arrays cover the complete registered ROIs.
                    if name.startswith("open-sky-"):
                        ww, hh = panels[0][1].size
                        side = min(128, ww, hh)
                        l, t = (ww - side) // 2, (hh - side) // 2
                        record["board_display_xywh"] = [l, t, side, side]
                        panels = [
                            (label, im.crop((l, t, l + side, t + side))) for label, im in panels
                        ]
                groups.setdefault(group, []).append(
                    (f"{name}   {profile}   {scene['display_ev']:+d} EV", panels)
                )
                published["cases"][key] = record
    for group, rows in groups.items():
        board(output / (group + ".png"), rows)
    published["boards_sha256"] = {name: sha(output / (name + ".png")) for name in groups}
    write_json(output / "fixed.json", published)


if __name__ == "__main__":
    main()
