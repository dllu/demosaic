"""Prime a TensorRT plan and time fresh CLI processes from RAW decode through RGB16 TIFF close."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import tifffile

from demosaic.cli import linear_headroom_arg
from demosaic.experiments.artifacts import reference
from demosaic.safety import writable_path


def main(args):

    work = writable_path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    if args.native_grid and not args.native_rgb:
        raise ValueError("A custom native grid requires --native-rgb")
    shapes = {}
    if args.source_manifest:
        inventory = json.loads(args.source_manifest.read_text())
        sources = []
        if not inventory:
            raise ValueError("The RAW benchmark inventory is empty")
        for item in inventory:
            name = item["id"]
            path = Path(item["cache"])
            if not name or Path(name).name != name or name in shapes:
                raise ValueError(f"Invalid or duplicate RAW benchmark case: {name}")
            if reference(path)["sha256"] != item["sha256"]:
                raise ValueError(f"Public RAW identity mismatch: {name}")
            shapes[name] = (*item["output_hw"], 3)
            sources.append((name, path, item["shot"], item["read"]))
    else:
        main_scene = json.loads(Path("configs/gfx-qualitative-20231231.json").read_text())
        cab = json.loads(Path("configs/gfx-green-mesh-20231231.json").read_text())
        sources = [
            ("platform", Path(main_scene["noisy"]), 0.00128, 6.5536e-6),
            ("cab", Path(cab["sources"]["noisy"]["path"]), 0.00128, 6.5536e-6),
            ("low-iso", Path(main_scene["reference"]), 0.00002, 1.6e-9),
        ]
        if "daylight" in args.sources:
            directory = Path("docs/results/packed-unfolded-v1/dark")
            public = json.loads((directory / "public-sources.json").read_text())
            item = next(row for row in public if row["id"] == "4496")
            path = Path(item["cache"])
            lit = json.loads((directory / "gfx100s.json").read_text())["lit"]
            noise = next(row["fit"] for row in lit if row["sha256"] == item["sha256"])
            if reference(path)["sha256"] != item["sha256"] or not noise["reliable"]:
                raise ValueError("Daylight RAW and fitted noise prior must match their receipts")
            sources.append(("daylight", path, noise["shot"], noise["read"]))
        sources = [next(row for row in sources if row[0] == name) for name in args.sources]
        shapes = dict.fromkeys(args.sources, (8746, 11662, 3))
    cli = str(Path(sys.executable).with_name("demosaic"))
    rows = []
    bindings = {name: reference(p) for name, p, _, _ in sources}
    for index, (name, path, shot, read) in enumerate([sources[0]] + sources * args.repeats):
        stem = "prime" if index == 0 else f"{name}-{(index - 1) // len(sources) + 1}"
        image = work / (stem + ".tif")
        cmd = [
            cli,
            "infer",
            str(args.checkpoint),
            str(path),
            str(image),
            "--shot",
            str(shot),
            "--read",
            str(read),
            "--tensorrt-cache",
            str(args.plans),
        ]
        if args.linear_headroom is not None:
            cmd += ["--linear-headroom", str(args.linear_headroom)]
        if args.native_rgb:
            cmd += ["--native-speed"]
            if args.native_grid:
                tile, overlap = args.native_grid
                cmd += ["--tile", str(tile), "--overlap", str(overlap)]
        else:
            cmd += [
                "--precision",
                "float16",
                "--tile",
                "1024",
                "--overlap",
                "32",
                "--batch-size",
                "1",
            ]
        if args.flow is not None:
            cmd += ["--detail-flow", str(args.flow), "--flow-strength", "1", "--flow-steps", "2"]
        if args.mesh_carriers:
            cmd += ["--mesh-carriers"]
        if args.residual_grain:
            cmd += ["--residual-grain"]
        if args.feather_overlap:
            cmd += ["--feather-overlap"]
        if args.trt_mixed_output:
            cmd += ["--trt-mixed-output"]
        if args.trt_preview_limit is not None:
            cmd += ["--trt-preview-limit", str(args.trt_preview_limit)]
        if args.flat_shading:
            cmd += ["--flat-shading"]
        if index == 0:
            cmd += ["--roi", "3200", "3200", "160", "160"]
        start = time.monotonic()
        with (work / (stem + ".log")).open("wb") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        wall = time.monotonic() - start
        sidecar = image.with_suffix(".json")
        side = json.loads(sidecar.read_text())
        with tifffile.TiffFile(image) as file:
            shape = file.pages[0].shape
            if str(file.pages[0].dtype) != "uint16" or shape != (
                shapes[name] if index else (160, 160, 3)
            ):
                raise ValueError("Unexpected output geometry or precision")
        rows.append(
            {
                "case": name,
                "priming": index == 0,
                "command": cmd,
                "source": bindings[name],
                "wall_seconds": wall,
                "tiled_seconds": side["seconds"],
                "rgb16_shape": shape,
                "linear_headroom": side["linear_headroom"],
                "checkpoint_sha256": side["checkpoint_sha256"],
                "engine": side["tensorrt" if args.native_rgb else "packed_tensorrt"],
                **(
                    {"trt_preview_budget": side["trt_preview_budget"]}
                    if "trt_preview_budget" in side
                    else {}
                ),
                "flow": side.get("detail_flow"),
                "sidecar": reference(sidecar),
            }
        )
        args.output.write_text(json.dumps({"rows": rows}, indent=2) + "\n")
        print(stem, wall, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plans", type=Path, default=Path(".cache/unfolded-research/plans"))
    parser.add_argument("--linear-headroom", type=linear_headroom_arg)
    parser.add_argument("--flow", type=Path)
    parser.add_argument("--flat-shading", action="store_true")
    parser.add_argument("--trt-preview-limit", type=int, metavar="TILES")
    parser.add_argument("--trt-mixed-output", action="store_true")
    parser.add_argument("--mesh-carriers", action="store_true")
    parser.add_argument("--residual-grain", action="store_true")
    parser.add_argument("--feather-overlap", action="store_true")
    parser.add_argument("--native-grid", nargs=2, type=int, metavar=("TILE", "OVERLAP"))
    parser.add_argument("--repeats", type=int, default=2)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--source-manifest",
        type=Path,
        help="Use hashed RAWs with known output shapes and explicit noise coefficients",
    )
    inputs.add_argument(
        "--sources",
        nargs="+",
        choices=("platform", "cab", "low-iso", "daylight"),
        default=("platform", "cab", "low-iso"),
    )
    parser.add_argument(
        "--native-rgb", action="store_true", help="Use the native 1152/64 DRUNet profile"
    )
    main(parser.parse_args())
