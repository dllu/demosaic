"""Assemble the Stage 2 comparison from immutable fixed-grid runs, without inference."""

import argparse
from pathlib import Path

import numpy as np
import torch
from fixed_qualitative import (
    CACHE,
    REGISTRY,
    ROOT,
    checked,
    display,
    ifc_sky_texture,
    load_json,
    native_crop,
    sha,
    write_json,
)
from PIL import Image, ImageDraw, ImageFont

from demosaic.release_models import mode_digest

OUT = ROOT / "docs/comparisons/unified-stage2"
STAGE = "native-nafnet-corpus-v2-optics-024000"
RESULT = ROOT / "docs/results" / STAGE
STAGE_HASH = "36fd164291490f62a4ec40cfef9bd8be32599b8e46761066fdec4fdca1ef8853"
PLAQUE = "plaque/plaque-fit/celebration"
BUNDLED, S2, REFINED, GEO = "Unified V7", "Unified S2", "S2 · refined CA", "Quality + CA"
# Bind the actual policies and rendered pixels, including the CA and blur in each case.
RUNS = {
    "Fast": (
        "fast",
        "plaque-v1-fast",
        "698af0627308f7b6d704df110df150a08c27fe49e5e950669b23fb406de4010a",
    ),
    "Quality": (
        "quality",
        "plaque-v1-quality",
        "7eacbec02f18acb0ae28053da742d8ca62474702e101bee809b0164c15145bad",
    ),
    "Direct CA": (
        "direct-ca",
        "direct-ca-v1-release",
        "72aeb89b06901103ff688408f3bed118fb733f5b2dcdeb12ab8d84c4484a0c9e",
    ),
    "Spectral CA": (
        "spectral-ca",
        "spectral-ca-measured-release",
        "c4fc4e7538dcd9a0aa039a8a862a0324ca9650a332fde187f516e1457b6b374b",
    ),
    BUNDLED: (
        "unified",
        "unified-frame-v7",
        "5e061dfe9b1ebd7720a9389fda0dd4aa7e8dbf150b8778ba639defbe2448fa23",
    ),
    S2: ("unified", STAGE, "e854b330199c0461b4697ebdb9af2b2c2e01e50d02ea155d7e27bbec9a6c86b3"),
}
REFERENCES = {
    "noisy": "Noisy",
    "exact-target": "Exact target",
    "camera-jpeg": "Camera JPEG",
    "iso100-ahd": "ISO 100 · AHD",
    "jpeg-6400": "JPEG · 6400",
    "jpeg-100": "JPEG · 100",
    "darktable": "darktable",
    "rawnind": "RawNIND",
}
IFC = ROOT / "docs/comparisons/ifc/baselines"


def read_panel(path, digest):
    with Image.open(checked(path, digest)) as im:
        return im.convert("RGB")


def check_case(record, scene, region, noise):
    if (
        record["sensor_xywh"] != region["sensor_xywh"]
        or record["noise"] != noise
        or record["display_ev"] != scene["display_ev"]
    ):
        raise ValueError("Mismatched sensor ROI, noise or display exposure")


def make_board(path, rows):
    """Each row holds (case, title, display crop, named native RGB panels)."""
    gap = 5
    font = ImageFont.load_default(size=14)
    title_font = ImageFont.load_default(size=16)
    width = max(len(group) * (crop[2] + gap) + gap for _, _, crop, group in rows)
    height = gap + sum(crop[3] + 30 + (29 if title else 0) for _, title, crop, _ in rows)
    canvas = Image.new("RGB", (width, height), "#f3f6f8")
    pen = ImageDraw.Draw(canvas)
    y = gap
    cells = []
    for number, (key, title, crop, group) in enumerate(rows, start=1):
        w, h = crop[2:]
        if title:
            pen.text((gap + 3, y + 13), title, font=title_font, fill="#172f42", anchor="lm")
            y += 29
        for i, (label, image) in enumerate(group.items()):
            if image.size != (w, h) or image.mode != "RGB":
                raise ValueError(f"Different native dimensions or color mode in {key}")
            x = (width - len(group) * (w + gap) + gap) // 2 + i * (w + gap)
            if pen.textlength(label, font=font) > w - 6:
                raise ValueError(f"Long label {label}")
            ink = "#00615c" if label in (S2, REFINED) else "#304457"
            pen.rectangle((x, y, x + w - 1, y + 24), fill=ink)
            pen.text((x + w // 2, y + 12), label, font=font, anchor="mm", fill="white")
            canvas.paste(image, (x, y + 25))
            cells.append(
                {
                    "case": key,
                    "row": number,
                    "panel": label,
                    "display_crop_xywh": crop,
                    "board_xywh": [x, y + 25, w, h],
                }
            )
        y += h + 30
    canvas.save(path)
    # Compare the saved PNG, including every edge pixel, to the individual source panels.
    with Image.open(path) as saved:
        images = (image for *_, group in rows for image in group.values())
        for cell, image in zip(cells, images, strict=True):
            if native_crop(saved, cell["board_xywh"]).tobytes() != image.tobytes():
                raise ValueError(f"Board altered {cell}")
    return {"sha256": sha(path), "cells": cells}


def plaque_panels(registry, images):
    # replay_native_backbone_plaque.py wrote a four-row native board. Its third
    # image is identified by the checkpoint hash, not the stale learner string.
    path = RESULT / "calibrated-plaque.json"
    data = load_json(
        checked(path, "11b523aa3b541ab5715025273b1bb48e4334c33b3098a7ef09a1d2e874a12733")
    )
    scene = registry["scenes"]["plaque"]
    check_case(
        dict(data, display_ev=data["raw_display_ev"]),
        scene,
        scene["regions"]["celebration"],
        registry["profiles"]["plaque-fit"],
    )
    if (
        data["checkpoint"] != STAGE_HASH
        or data["source_sha256"] != registry["sources"][scene["input"]]["sha256"]
    ):
        raise ValueError("Unmatched calibrated plaque")
    checked(RESULT / "calibrated-plaque-linear.npy", data["linear_sha256"])
    board = read_panel(RESULT / "calibrated-plaque.png", data["board_sha256"])
    boxes = {
        label: [8, 43 + 292 * i, 475, 244]
        for i, label in [(0, GEO), (2, REFINED), (3, "Camera JPEG")]
    }
    if native_crop(board, boxes["Camera JPEG"]).tobytes() != images["Camera JPEG"].tobytes():
        raise ValueError("Plaque registration changed")
    for label in (GEO, REFINED):
        images[label] = native_crop(board, boxes[label])
    return {
        "receipt_sha256": sha(path),
        "board_sha256": data["board_sha256"],
        "board_xywh": boxes,
        "linear_sha256": data["linear_sha256"],
        "sigma_rgb_px": data["supplied_sigma_rgb_px"],
    }


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    reg = load_json(REGISTRY)
    refs = CACHE / "references" / sha(REGISTRY)
    hashes = load_json(refs / "hashes.json")
    cases = {
        f"{s}/{p}/{name}": (scene, region)
        for s, scene in reg["scenes"].items()
        for p in scene["profiles"]
        for name, region in scene["regions"].items()
    }
    report = {
        "registry_sha256": sha(REGISTRY),
        "references_sha256": sha(refs / "hashes.json"),
        "sources": {k: v["sha256"] for k, v in reg["sources"].items()},
        "runs": {},
        "cases": {},
        "boards": {},
    }
    runs = {}
    for label, (mode, run, digest) in RUNS.items():
        folder = CACHE / "runs" / run
        rec = load_json(checked(folder / "receipt.json", digest))
        expected = STAGE_HASH if label == S2 else mode_digest(mode)
        if (
            rec["mode"] != mode
            or rec["checkpoint_sha256"] != expected
            or rec["cases"].keys() != cases.keys()
            or any(rec[k] != report[k] for k in ("registry_sha256", "references_sha256"))
        ):
            raise ValueError(f"Unmatched run {run}")
        runs[label] = (folder, rec["cases"])
        report["runs"][label] = {
            "run": run,
            "receipt_sha256": digest,
            "mode": mode,
            "checkpoint_sha256": expected,
            "policy": rec["policy"],
            "implementation_sha256": rec["implementation_sha256"],
        }
    external = load_json(
        checked(
            IFC / "manifest.json",
            "c23732ce805832d6b027264748cedaf6fc99fe081748bde296bcb28e51b51bb5",
        )
    )
    ifc = reg["scenes"]["ifc"]
    if external["raw_sha256"] != report["sources"][ifc["input"]] or any(
        external[k] != ifc[k] for k in ("rotation_ccw", "display_ev")
    ):
        raise ValueError("Mismatched IFC baselines")
    report["ifc_baselines_sha256"] = sha(IFC / "manifest.json")
    return render(output, reg, refs, hashes, cases, runs, external, report)


def shifted_panels(key, runs, panels, external):
    """Require an exact display round trip before rendering the shifted grid."""

    def render_file(path):
        return display(
            torch.from_numpy(np.load(path)),
            external["white_balance"],
            external["camera_to_srgb"],
            external["display_ev"],
            external["rotation_ccw"],
        )

    result = {}
    for label, (folder, _) in runs.items():
        path = folder / key
        if render_file(path / "linear.npy").tobytes() != panels[label].tobytes():
            raise ValueError(f"IFC rendering changed for {label}")
        result[label] = render_file(path / "shifted.npy")
    return result


def render(output, reg, refs, hashes, cases, runs, external, report):
    def save(name, rows):
        report["boards"][name] = make_board(output / f"{name}.png", rows)

    exact, fences, night, controls, texture = [], [], [], [], []
    for key, (scene, region) in cases.items():
        s, p, name = key.split("/")
        rotation = scene.get("rotation_ccw", 0)
        noise = reg["profiles"][p]
        size = region["sensor_xywh"][2:]
        if rotation:
            size = size[::-1]
        meta = {
            "sensor_xywh": region["sensor_xywh"],
            "noise": noise,
            "display_ev": scene["display_ev"],
            "rotation_ccw": rotation,
            "input": scene["input"],
            "models": {},
            "references": {},
        }
        report["cases"][key] = meta
        panels = {}
        for ref, title in REFERENCES.items():
            rel = f"{s}/{name}/{ref}.png"
            if rel in hashes:
                panels[title] = read_panel(refs / rel, hashes[rel])
                meta["references"][title] = {"path": rel, "sha256": hashes[rel]}
        for label, (folder, records) in runs.items():
            record = records[key]
            check_case(record, scene, region, noise)
            path = folder / key
            panels[label] = read_panel(path / "restored.png", record["png_sha256"])
            checked(path / "linear.npy", record["sensor_chw_sha256"])
            info = {k: v for k, v in record.items() if k.endswith("_sha256")}
            meta["models"][label] = info
            if label in (BUNDLED, S2):
                optics = record["joint_ca"]
                info.update(prior=optics["prior"], blur=optics["blur"])
            if name == "grid-shift":
                checked(path / "shifted.npy", record["shifted_sensor_chw_sha256"])
        if any(list(im.size) != size for im in panels.values()):
            raise ValueError(f"Native dimensions disagree for {key}")

        if "Exact target" in panels:
            target = np.asarray(panels["Exact target"], dtype=np.float64)
            meta["display_rgb8_psnr_db"] = {
                label: float(10 * np.log10(255**2 / np.mean((target - np.asarray(im)) ** 2)))
                for label, im in panels.items()
                if label != "Exact target"
            }

        def row(title, labels, crop=None, *, key=key, panels=panels, size=size):
            area = crop or [0, 0, *size]
            return key, title, area, {k: native_crop(panels[k], area) for k in labels}

        profile = "station fit" if p == "station-fit" else "ISO " + p.removeprefix("iso")
        if key == PLAQUE:
            report["plaque"] = plaque_panels(reg, panels)
            x, y, *_ = region["sensor_xywh"]
            save(
                "stars",
                [
                    row(
                        "Union Pacific   /   DSCF3689    ·    +2 EV",
                        [GEO, "Direct CA", BUNDLED, REFINED, "Camera JPEG"],
                        [8944 - x, 3567 - y, 146, 78],
                    )
                ],
            )
            save(
                "plaque",
                [
                    row("DSCF3689    ·    +2 EV" if i == 0 else "", labels)
                    for i, labels in enumerate(
                        [
                            ["Noisy", "Camera JPEG"],
                            ["Fast", "Quality"],
                            ["Direct CA", "Spectral CA"],
                            [BUNDLED, S2],
                            [GEO, REFINED],
                        ]
                    )
                ],
            )
        elif s == "ifc":
            title = (
                f"DSCF5964   /   {name.replace('-', ' ').title()}    ·    {profile}    ·    +4 EV"
            )
            if name == "halo":
                title = f"Tower edge   /   {profile}"
            group = [
                row(title, ["Fast", "Quality", "Direct CA"]),
                row("", ["Spectral CA", BUNDLED, S2]),
            ]
            if name == "helipad":
                group.insert(0, row("DSCF5964    ·    +4 EV", ["Noisy", "Camera JPEG"]))
            if name == "grid-shift":
                shifted = shifted_panels(key, runs, panels, external)
                for i, labels in enumerate(
                    (["Fast", "Quality", "Direct CA"], ["Spectral CA", BUNDLED, S2])
                ):
                    group.append(
                        row(
                            f"Tile grid shifted by {region['shift_sensor_columns']} sensor columns"
                            if i == 0
                            else "",
                            labels,
                            panels=shifted,
                        )
                    )
                meta["shift_sensor_columns"] = region["shift_sensor_columns"]
                meta["shifted_from_board_row"] = 3
            save(f"{p}-{name}", group)
            if p == "iso700" and name in external["regions"]:
                baseline = external["regions"][name]
                if baseline["sensor_xywh"] != region["sensor_xywh"]:
                    raise ValueError("IFC registration changed")
                area = baseline["display_crop_xywh"]
                title = "Helipad" if name == "helipad" else "Open sky"
                reference = "Camera JPEG" if name == "helipad" else "Noisy"

                def external_panel(item, baseline=baseline):
                    data = baseline["panels"][item]
                    return read_panel(IFC / data["file"], data["sha256"])

                night.append(
                    row(
                        title + "   /   DSCF5964    ·    ISO 700    ·    +4 EV",
                        [BUNDLED, S2, reference],
                        area,
                    )
                )
                first = row(title, [reference], area)
                first[-1].update(
                    {"darktable": external_panel("darktable"), "RawNIND": external_panel("rawnind")}
                )
                controls.extend(
                    [
                        first,
                        row("", ["Fast", "Quality", "Direct CA"], area),
                        row("", ["Spectral CA", BUNDLED, S2], area),
                    ]
                )
                if name == "open-sky-east":
                    texture.append(
                        (
                            key,
                            "Open sky   /   Green residual    ·    ISO 700",
                            area,
                            {
                                REFERENCES[k]: external_panel(k + "-texture")
                                for k in ("darktable", "rawnind")
                            },
                        )
                    )
                    for labels in (["Fast", "Quality", "Direct CA"], ["Spectral CA", BUNDLED, S2]):
                        views = {}
                        for label in labels:
                            a = np.load(runs[label][0] / key / "linear.npy")
                            sky = ifc_sky_texture(np.rot90(a[1]) * 65535)
                            views[label] = native_crop(sky, area).convert("RGB")
                        texture.append((key, "", area, views))
        else:
            subject = {
                "chain-link-fence": "Platform fence",
                "fine-green-mesh-left": "Cab mesh, left",
                "fine-green-mesh-right": "Cab mesh, right",
                "handorf-facade": "Handorf brickwork",
                "almaty-rooftops": "Almaty rooftops",
            }.get(name, name.replace("-", " ").capitalize())
            title = f"{subject}    ·    {profile}    ·    {scene['display_ev']:+d} EV"
            ref = "Exact target" if "Exact target" in panels else "ISO 100 · AHD"
            if s in ("bark", "fur"):
                exact.append(row(title, ["Noisy", "Fast", BUNDLED, S2, ref]))
            if name == "chain-link-fence" or (s == "cab" and p == "iso6400"):
                fences.append(row(title, ["Quality", "Spectral CA", BUNDLED, S2, ref]))
            labels = ["Noisy", "Fast", "Quality", "Direct CA", "Spectral CA", BUNDLED, S2, ref]
            if s == "cab":
                labels = ["Noisy", "darktable", "RawNIND", "JPEG · 6400", *RUNS, ref, "JPEG · 100"]
            elif "darktable" in panels:
                labels = [
                    "Noisy",
                    "darktable",
                    "RawNIND",
                    "Fast",
                    "Quality",
                    "Direct CA",
                    "Spectral CA",
                    BUNDLED,
                    S2,
                    ref,
                ]
            elif "RawNIND" in panels:
                labels = [
                    "Noisy",
                    "RawNIND",
                    "Fast",
                    "Quality",
                    "Direct CA",
                    "Spectral CA",
                    BUNDLED,
                    S2,
                    ref,
                ]
            cols = {8: 4, 9: 3, 10: 5, 12: 4}[len(labels)]
            save(
                f"{name}-{p}",
                [
                    row(title if i == 0 else "", labels[i : i + cols])
                    for i in range(0, len(labels), cols)
                ],
            )
    for name, rows in [
        ("bark-fur", exact),
        ("fences", fences),
        ("night", night),
        ("ifc-methods", controls),
        ("ifc-texture", texture),
    ]:
        save(name, rows)
    write_json(output / "gallery.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    result = build(parser.parse_args().output)
    print(
        f"{len(result['boards'])} boards, {len(result['cases'])} cases, {len(result['runs'])} runs"
    )
