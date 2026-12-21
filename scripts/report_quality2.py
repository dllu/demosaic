"""Compare the frozen Stage 2 inference controls, interim detail EMA and Quality 2."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import tifffile
from audit_native_cab_specks import specks
from build_unified_gallery import (
    PLAQUE,
    REFERENCES,
    RUNS,
    check_case,
    make_board,
    read_panel,
    shifted_panels,
)
from fixed_qualitative import (
    CACHE,
    REGISTRY,
    ROOT,
    checked,
    ifc_sky_texture,
    load_json,
    native_crop,
    sha,
    write_json,
)
from PIL import Image
from report_fixed_qualitative import ifc_profile_metrics
from review_ca_plaque import edge_metrics, residual_offsets
from scipy.ndimage import median_filter

from demosaic.io import read_raw
from demosaic.release_models import QUALITY2_SHA256, mode_digest
from demosaic.unified_inference import QUALITY2_READ_TAIL

OUT = ROOT / "docs/results/quality2-preview"
DETAIL_SHA = "73bdc713d4444716d698386b27c27dc707fa27c53b7da9013ab58f5e5d996437"
S2, SENSOR, DETAIL, BOTH, Q2 = (
    "Stage 2",
    "Sensor only",
    "Detail 24k",
    "Detail 24k + fit",
    "Quality 2",
)
REPLAYS = {
    S2: ("s2", "s2-more"),
    SENSOR: ("control",),
    DETAIL: ("detail24",),
    BOTH: ("detail24-validated",),
    Q2: ("q2",),
    "Stage 2 refined": ("s2-refined",),
    "Detail 24k refined": ("detail24-refined",),
}


def stars(array, spec):
    results = {}
    for row in [spec["row_in_crop"], *spec["verification_rows"]]:
        edges = [
            edge_metrics(array, row, c, d, side)
            for c, pair in zip(spec["centers_in_crop"], spec["dark_window_distances"], strict=True)
            for side, d in zip((-1, 1), pair, strict=True)
        ]
        results[row] = {
            "median_width_px": float(np.median([e["width_rgb"] for e in edges])),
            "median_rgb_spread_px": float(np.median([e["midpoint_spread"] for e in edges])),
            "max_overshoot_pct": float(
                np.max([e["undershoot_overshoot_reversal"] for e in edges], axis=(0, 1))[1] * 100
            ),
            "edges": edges,
        }
    return {"rows": results, "registration": residual_offsets(array)}


def ornament(folder):
    source = ROOT / "docs/comparisons/unified-stage2/ornament-lights.json"
    baseline = load_json(source)
    cache = ROOT / ".cache/ornament-3929"
    jpeg = read_panel(cache / baseline["source"]["jpeg"], baseline["jpeg_sha256"])
    x, y, w, h = baseline["sensor_bounds_xywh"]
    samples = [(6032, 6045), (5948, 6082)]
    result = {"reference_sha256": sha(source), "sensor_xy": samples, "exports": {}}
    previews = {}
    for label, stem in ((Q2, "confirmed"), ("Clipped lights", "clipped")):
        record = load_json(folder / (stem + ".json"))
        checked(Path(record["input"]), baseline["source_sha256"])
        if (
            record["mode"] != "quality2"
            or record["checkpoint_sha256"] != QUALITY2_SHA256
            or record["sensor_roi"]["xywh"] != [x, y, w, h]
            or ("clipped_lights" in record) != (stem == "clipped")
        ):
            raise ValueError("Unexpected ornament export")
        preview = folder / (stem + "-preview.tiff")
        image = tifffile.imread(preview)
        pixels = np.rint(image / 257).astype("uint8")
        previews[label] = Image.fromarray(pixels)
        result["exports"][label] = {
            "sidecar": record,
            "preview_sha256": sha(preview),
            "linear_sha256": sha(folder / (stem + ".tiff")),
            "black_pixels": int((image.max(axis=2) == 0).sum()),
            "srgb8": [pixels[yy - y, xx - x].tolist() for xx, yy in samples],
        }
    rows = []
    for roi in baseline["regions"]:
        u, v, cw, ch = roi["sensor_xywh"]
        rect = [u - x, v - y, cw, ch]
        panels = {name: native_crop(im, rect) for name, im in previews.items()}
        panels["Camera JPEG"] = native_crop(jpeg, roi["jpeg_xywh"])
        rows.append(("DSCF3929", f"Sensor ({u}, {v})   ·   ISO 640   ·   0 EV", rect, panels))
    result["board"] = make_board(OUT / "lights.png", rows)
    write_json(OUT / "lights.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lights-dir", type=Path, help="Matched confirmed and clipped ornament exports"
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.lights_dir:
        ornament(args.lights_dir)
    registry = load_json(REGISTRY)
    refs = CACHE / "references" / sha(REGISTRY)
    hashes = load_json(refs / "hashes.json")
    report = {
        "program": sha(Path(__file__)),
        "registry": sha(REGISTRY),
        "runs": {},
        "stars": {},
        "specks_xy": {},
        "ifc": {},
        "boards": {},
    }
    models = {}
    for label, names in REPLAYS.items():
        cases = {}
        for name in names:
            folder = CACHE / "runs" / f"fringe-{name}-cpu"
            receipt = load_json(folder / "receipt.json")
            expected = DETAIL_SHA if label.startswith("Detail") else QUALITY2_SHA256
            if (
                receipt["registry_sha256"] != sha(REGISTRY)
                or receipt["references_sha256"] != sha(refs / "hashes.json")
                or receipt["checkpoint_sha256"] != expected
                or receipt["mode"] != ("quality2" if label in (SENSOR, Q2) else "unified")
                or receipt["policy"]
                != {
                    "device": "cpu",
                    "tile": 512,
                    "overlap": 128,
                    "batch_size": 2,
                    "precision": "float32",
                }
                or cases.keys() & receipt["cases"].keys()
            ):
                raise ValueError(f"Unmatched run {name}")
            if label in (Q2, SENSOR, BOTH) and receipt.get("read_likelihood") != QUALITY2_READ_TAIL:
                raise ValueError(f"Missing or different sensor correction in {name}")
            for key, record in receipt["cases"].items():
                if key.split("/")[0] in ("plaque", "cab", "platform", "ifc"):
                    fit = record["joint_ca"].get("residual_fit", {})
                    if ("spatial_validation" in fit) != (label in (Q2, BOTH)):
                        raise ValueError(f"Different lens validation policy in {name}")
                    if bool(fit) != (label in (Q2, BOTH) or name.endswith("-refined")):
                        raise ValueError(f"Different radial fit in {name}")
            report["runs"][name] = {"sha256": sha(folder / "receipt.json"), **receipt}
            cases.update({k: (folder, v) for k, v in receipt["cases"].items()})
        models[label] = cases

    for label in ("Fast", "Quality"):
        mode, name, digest = RUNS[label]
        folder = CACHE / "runs" / name
        receipt = load_json(checked(folder / "receipt.json", digest))
        if receipt["checkpoint_sha256"] != mode_digest(mode) or receipt["registry_sha256"] != sha(
            REGISTRY
        ):
            raise ValueError("Mismatched release")
        report["runs"][label] = {
            "sha256": digest,
            "checkpoint_sha256": mode_digest(mode),
            "policy": receipt["policy"],
        }
        models[label] = {k: (folder, v) for k, v in receipt["cases"].items()}

    ifc = registry["scenes"]["ifc"]
    src = registry["sources"][ifc["input"]]
    raw, _ = read_raw(checked(CACHE / "sources" / Path(src["path"]).name, src["sha256"]))
    x, y, w, h = ifc["regions"]["helipad"]["portrait_xywh"]
    measurement = np.rot90(raw)[y : y + h, x : x + w] * 65535
    del raw
    external = load_json(ROOT / "docs/comparisons/ifc/baselines/manifest.json")

    def linear(label, profile, name, shifted=False):
        key = f"ifc/{profile}/{name}"
        folder, data = models[label][key]
        f = "shifted" if shifted else "linear"
        digest = data["shifted_sensor_chw_sha256" if shifted else "sensor_chw_sha256"]
        return np.rot90(np.load(checked(folder / key / (f + ".npy"), digest)), axes=(1, 2)) * 65535

    for label in (S2, Q2, "Quality", "Fast"):
        for profile in ifc["profiles"]:
            report["ifc"][label + "/" + profile] = ifc_profile_metrics(
                ifc, measurement, partial(linear, label, profile)
            )

    src = registry["sources"][registry["scenes"]["cab"]["input"]]
    cab, _ = read_raw(checked(CACHE / "sources" / Path(src["path"]).name, src["sha256"]))
    report["cab_sites"] = {}
    boards = {}
    keys = [
        f"{s}/{p}/{n}"
        for s, v in registry["scenes"].items()
        for p in v["profiles"]
        for n in v["regions"]
    ]
    if any(set(models[label]) != set(keys) for label in (S2, Q2)):
        raise ValueError("Missing fixed cases")
    for key in keys:
        scene_name, profile, region = key.split("/")
        scene = registry["scenes"][scene_name]
        roi = scene["regions"][region]
        panels = {}
        for name, label in REFERENCES.items():
            rel = f"{scene_name}/{region}/{name}.png"
            if rel in hashes:
                panels[label] = read_panel(refs / rel, hashes[rel])
        runs = {}
        for label, cases in models.items():
            if key not in cases:
                continue
            folder, data = cases[key]
            check_case(data, scene, roi, registry["profiles"][profile])
            panels[label] = read_panel(folder / key / "restored.png", data["png_sha256"])
            array = checked(folder / key / "linear.npy", data["sensor_chw_sha256"])
            if key == PLAQUE:
                report["stars"][label] = stars(np.load(array), roi["star_profile"])
            if region.startswith("open-sky-") and label in (S2, Q2):
                green = np.asarray(panels[label])[:, :, 1].astype(np.int16)
                delta = green - median_filter(green, 5)
                report["ifc"][label + "/" + profile].setdefault("green8_local_extrema", {})[
                    region
                ] = {"dark": int(-delta.min()), "bright": int(delta.max())}
            if scene_name == "cab":
                x, y, *_ = data["sensor_xywh"]
                report["specks_xy"].setdefault(key, {})[label] = [
                    [x + dx, y + dy] for dy, dx in specks(panels[label])
                ]
            if region == "grid-shift" and label in (S2, Q2):
                runs[label] = (folder, cases)

        if scene_name == "cab":
            x, y, *_ = roi["sensor_xywh"]
            read = registry["profiles"][profile]["read"]
            report["cab_sites"][key] = [
                {
                    "sensor_xy": [xx, yy],
                    "raw_over_read_sigma": float(cab[yy, xx] / np.sqrt(read)),
                    "green8": {
                        label: panels[label].getpixel((xx - x, yy - y))[1]
                        for label in (S2, SENSOR, Q2, DETAIL, BOTH)
                    },
                }
                for xx, yy in report["specks_xy"][key][S2]
            ]

        def add(board, title, labels, crop=None, *, key=key, panels=panels):
            crop = crop or [0, 0, *panels[Q2].size]
            group = {label: native_crop(panels[label], crop) for label in labels}
            boards.setdefault(board, []).append((key, title, crop, group))

        short = region.replace("-", " ").capitalize()
        if key == PLAQUE:
            add("stars", "DSCF3689   ·   +2 EV", ["Noisy", Q2, "Camera JPEG"], [164, 26, 146, 78])
            for labels in (["Noisy", "Camera JPEG"], [S2, Q2], [DETAIL, BOTH], ["Fast", "Quality"]):
                add("plaque", "Union Pacific   ·   +2 EV", labels)
        elif scene_name in ("bark", "fur", "commons-sheet"):
            labels = ["Noisy", "Fast", "Quality", S2]
            if DETAIL in panels:
                labels.append(DETAIL)
                add("bark-fur", short + "   ·   ISO 12800", ["Noisy", Q2, "Exact target"])
            add(
                "targets",
                short + "   ·   +" + str(scene["display_ev"]) + " EV",
                [*labels, Q2, "Exact target"],
            )
        elif scene_name == "platform":
            add(
                "platform",
                short + "   ·   +2 EV",
                ["Noisy", "Fast", "Quality", S2, Q2, "ISO 100 · AHD"],
            )
            if region == "chain-link-fence":
                add("fences", "DSCF3879   ·   +2 EV", ["Noisy", Q2, "ISO 100 · AHD"])
        elif scene_name == "cab":
            title = short + "   ·   " + profile + "   ·   +4 EV"
            add("cab", title, ["Noisy", S2, SENSOR, Q2, DETAIL, BOTH, "ISO 100 · AHD"])
            add(
                "cab-references",
                title,
                ["JPEG · 6400", "Fast", "Quality", Q2, "ISO 100 · AHD", "JPEG · 100"],
            )
            if profile == "iso6400":
                add(
                    "fences",
                    "DSCF3842   ·   " + short + "   ·   +4 EV",
                    ["Noisy", Q2, "ISO 100 · AHD"],
                )
        else:
            title = short + "   ·   +4 EV"
            if region.startswith("open-sky-"):
                for label in (Q2, S2):
                    panels[label + " residual"] = ifc_sky_texture(
                        linear(label, profile, region)[1]
                    ).convert("RGB")
                add(
                    "sky-" + profile,
                    title,
                    [S2, Q2, S2 + " residual", Q2 + " residual"],
                    [128, 128, 256, 256],
                )
            elif region == "grid-shift":
                shifted = shifted_panels(key, runs, panels, external)
                for label, im in shifted.items():
                    panels[label + " shifted"] = im
                add("ifc-" + profile, title, [S2, S2 + " shifted", Q2, Q2 + " shifted"])
            else:
                labels = ["Fast", "Quality", S2, Q2]
                if region == "helipad":
                    labels.append("Camera JPEG")
                    if profile == "iso700":
                        add(
                            "night",
                            "DSCF5964   ·   ISO 700 prior   ·   +4 EV",
                            ["Noisy", Q2, "Camera JPEG"],
                        )
                add("ifc-" + profile, title, labels)

    for name, rows in boards.items():
        report["boards"][name] = make_board(OUT / (name + ".png"), rows)
    write_json(OUT / "review.json", report)


if __name__ == "__main__":
    main()
