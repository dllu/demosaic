"""Assemble native comparison boards and measure the fixed IFC sky and helipad crops."""

import argparse
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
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
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from demosaic.io import read_raw


def board(path, rows):
    """Paste native pixels under their labels. All panels in each row have equal dimensions."""
    labels = ImageFont.load_default(size=13)
    titles = ImageFont.load_default(size=15)
    width = max(8 + len(panels) * (panels[0][1].width + 8) for _, panels in rows)
    height = 8 + sum(panels[0][1].height + 48 for _, panels in rows)
    canvas = Image.new("RGB", (width, height), "#f3f5f6")
    pen = ImageDraw.Draw(canvas)
    y = 6
    for title, panels in rows:
        pen.text((8, y), title, font=titles, fill="#152631")
        x = 8
        for label, image in panels:
            if image.size != panels[0][1].size:
                raise ValueError("Native panels have different dimensions")
            pen.text((x, y + 18), label, font=labels, fill="#283e4f")
            canvas.paste(image, (x, y + 37))
            x += image.width + 8
        y += image.height + 48
    canvas.save(path)


def gray(values):
    return Image.fromarray(np.uint8(np.clip(values, 0, 1) * 255 + 0.5))


def rms(array):
    return float(np.sqrt(np.square(array, dtype="float64").mean()))


def case(scene, profile, name):
    return f"{scene}/{profile}/{name}"


def ifc_green_sites(a):
    # Native RGGB rotated CCW is GB/RG. The fixed portrait crops start on even coordinates.
    return (a[::2, ::2] + a[1::2, 1::2]) / 2


def ifc_profile_metrics(ifc, measured_helipad, linear):
    """Measure native, portrait-oriented green values in 16-bit linear camera units."""

    def band(a):
        return (
            (gaussian_filter(a, 1.5) - gaussian_filter(a, 5))[6:-6, 6:-6].ravel().astype("float64")
        )

    # Inner rim away from the lettering, same native sites as the historical audit.
    rim_slice = np.s_[64:224, 32:176]
    roof = measured_helipad[rim_slice]
    g1, g2 = band(roof[::2, ::2]), band(roof[1::2, 1::2])
    u, v, w, h = ifc["regions"]["grid-shift"]["sky_probe_in_portrait_crop_xywh"]
    window = np.s_[v : v + h, u : u + w]
    rms_sky = {}
    for name in ifc["regions"]:
        if name.startswith("open-sky-"):
            green = linear(name)[1]
            rms_sky[name] = rms((green - gaussian_filter(green, 12))[24:-24, 24:-24])
    diff = (linear("grid-shift", True)[1] - linear("grid-shift")[1])[window]
    rim = band(ifc_green_sites(linear("helipad")[1][rim_slice]))
    return {
        "mean_halo_green_dn16": float(ifc_green_sites(linear("halo")[1]).mean()),
        "grid_shift_green_rms_dn16": rms(diff),
        "grid_shift_abs_p95_dn16": float(np.percentile(abs(diff), 95)),
        "open_sky_highpass_green_rms_dn16": rms_sky,
        "rim_response": float(rim @ ((g1 + g2) / 2) / (g1 @ g2)),
    }


def ifc_gallery(output, registry, receipts, ref, restored, linear):
    """Build current-only README panels against the two frozen external methods."""
    folder = ROOT / "docs/comparisons/ifc/baselines"
    manifest = load_json(folder / "manifest.json")
    scene = registry["scenes"]["ifc"]
    if (
        manifest["raw_sha256"] != registry["sources"][scene["input"]]["sha256"]
        or manifest["display_ev"] != scene["display_ev"]
        or manifest["rotation_ccw"] != scene["rotation_ccw"]
    ):
        raise ValueError("IFC baselines use a different RAW or display")
    labels = {"darktable": "darktable · AMaZE + wavelets", "rawnind": "RawNIND"}

    def baseline_panel(region, key):
        source = region["panels"][key]
        with Image.open(checked(folder / source["file"], source["sha256"])) as im:
            return im.copy()

    rows, texture = [], []
    receipt = {
        "registry_sha256": sha(REGISTRY),
        "baselines_sha256": sha(folder / "manifest.json"),
        "noise_profile": registry["profiles"]["iso700"],
        "modes": {
            mode: {
                k: receipts[mode][k]
                for k in ("checkpoint_sha256", "implementation_sha256", "policy")
            }
            for mode in ("fast", "quality")
        },
        "regions": {},
    }
    for name, title in (("helipad", "Helipad"), ("open-sky-east", "Open sky")):
        region = manifest["regions"][name]
        if region["sensor_xywh"] != scene["regions"][name]["sensor_xywh"]:
            raise ValueError(f"IFC baseline coordinates differ for {name}")
        crop = region["display_crop_xywh"]
        ref_label, ref_key = (
            ("Camera JPEG", "camera-jpeg") if name == "helipad" else ("Noisy RAW · Malvar", "noisy")
        )
        panels = [(ref_label, native_crop(ref("ifc", name, ref_key), crop))]
        for key, method in labels.items():
            panels.append((method, baseline_panel(region, key)))
            if name == "open-sky-east":
                texture.append((method, baseline_panel(region, key + "-texture")))
        sample = case("ifc", "iso700", name)
        for mode in ("fast", "quality"):
            panel = native_crop(restored(mode, sample), crop)
            panels.append((mode.title() + " · ISO 700", panel))
            if name == "open-sky-east":
                view = ifc_sky_texture(linear(mode, "iso700", name)[1])
                texture.append((mode.title() + " · ISO 700", native_crop(view, crop)))
        rows.append((title, panels))
        receipt["regions"][name] = {
            mode: receipts[mode]["cases"][sample] for mode in ("fast", "quality")
        }
    board(output / "ifc-methods.png", rows)
    board(output / "ifc-sky-texture.png", [("Open sky · magnified green residual", texture)])
    receipt["boards_sha256"] = {
        name: sha(output / name) for name in ("ifc-methods.png", "ifc-sky-texture.png")
    }
    write_json(output / "ifc-methods.json", receipt)


def report(args, output):
    registry = load_json(REGISTRY)
    refs = CACHE / "references" / sha(REGISTRY)
    ref_hashes = load_json(refs / "hashes.json")
    runs = {
        key: CACHE / "runs" / getattr(args, key)
        for key in ("fast", "quality", "previous_fast", "previous_quality")
        if getattr(args, key) is not None
    }
    receipts = {key: load_json(path / "receipt.json") for key, path in runs.items()}
    for key, receipt in receipts.items():
        if (
            receipt["mode"] != key.split("_")[-1]
            or receipt["registry_sha256"] != sha(REGISTRY)
            or receipt["references_sha256"] != sha(refs / "hashes.json")
        ):
            raise ValueError(f"Unmatched registry, reference crops or mode for {key}")

    def ref(scene, name, label):
        name = f"{scene}/{name}/{label}.png"
        with Image.open(checked(refs / name, ref_hashes[name])) as im:
            return im.convert("RGB")

    def restored(key, sample):
        path = checked(
            runs[key] / sample / "restored.png", receipts[key]["cases"][sample]["png_sha256"]
        )
        with Image.open(path) as im:
            return im.convert("RGB")

    def linear(key, profile, name, shifted=False):
        sample = case("ifc", profile, name)
        stem, field = (
            ("shifted", "shifted_sensor_chw_sha256") if shifted else ("linear", "sensor_chw_sha256")
        )
        path = checked(runs[key] / sample / (stem + ".npy"), receipts[key]["cases"][sample][field])
        return (
            np.rot90(np.load(path), axes=(1, 2)) * 65535
        )  # Portrait-oriented, linear camera DN16.

    ifc_gallery(output, registry, receipts, ref, restored, linear)

    def pair(sample):
        return [(m.title(), restored(m, sample)) for m in ("fast", "quality")]

    plaque = registry["scenes"]["plaque"]
    plaque_rows = []
    for profile in plaque["profiles"]:
        for name in plaque["regions"]:
            panels = [("Noisy CFA", ref("plaque", name, "noisy"))]
            panels.extend(pair(case("plaque", profile, name)))
            panels.append(("Camera JPEG", ref("plaque", name, "camera-jpeg")))
            plaque_rows.append((f"Union Pacific plaque   RAW {plaque['display_ev']:+d} EV", panels))
    board(output / "plaque.png", plaque_rows)

    def fence(scene, profile, name):
        return (
            [
                ("AMaZE + wavelets", ref(scene, name, "darktable")),
                ("RawNIND", ref(scene, name, "rawnind")),
            ]
            + pair(case(scene, profile, name))
            + [("ISO 100 reference", ref(scene, name, "iso100-ahd"))]
        )

    board(
        output / "fences.png",
        [
            (
                "Ochanomizu platform fence  |  ISO 6400, +2 EV",
                fence("platform", "station-fit", "chain-link-fence"),
            ),
            (
                "Cab mesh, right  |  ISO 6400, +4 EV",
                fence("cab", "iso6400", "fine-green-mesh-right"),
            ),
        ],
    )
    for filename, names in (
        ("bark-fur", ("bark", "fur")),
        ("architecture", ("almaty-rooftops", "handorf-facade")),
    ):
        rows = []
        for name in names:
            scene, profile = (
                (name, "iso12800") if filename == "bark-fur" else ("commons-sheet", "iso6400")
            )
            panels = [("Noisy (Malvar)", ref(scene, name, "noisy"))]
            if filename == "bark-fur":
                panels.append(("RawNIND", ref(scene, name, "rawnind")))
            panels += pair(case(scene, profile, name)) + [
                ("Exact target", ref(scene, name, "exact-target"))
            ]
            rows.append((name.replace("-", " ").capitalize(), panels))
        board(output / (filename + ".png"), rows)
    rows = []
    for name in registry["scenes"]["platform"]["regions"]:
        panels = [("Noisy (Malvar)", ref("platform", name, "noisy"))] + pair(
            case("platform", "station-fit", name)
        )
        rows.append(
            (
                name.replace("-", " ").capitalize(),
                panels + [("ISO 100 reference", ref("platform", name, "iso100-ahd"))],
            )
        )
    board(output / "platform.png", rows)
    rows = []
    for profile in registry["scenes"]["cab"]["profiles"]:
        for name in registry["scenes"]["cab"]["regions"]:
            panels = [("Noisy (Malvar)", ref("cab", name, "noisy"))] + pair(
                case("cab", profile, name)
            )
            panels += [
                (title, ref("cab", name, field))
                for title, field in [
                    ("ISO 100 AHD", "iso100-ahd"),
                    ("Camera JPEG 6400", "jpeg-6400"),
                    ("Camera JPEG 100", "jpeg-100"),
                ]
            ]
            rows.append((f"{name.replace('-', ' ').capitalize()}  |  {profile}", panels))
    board(output / "cab.png", rows)

    if args.previous_fast is None:
        return

    ifc = registry["scenes"]["ifc"]
    source = registry["sources"][ifc["input"]]
    raw, _ = read_raw(checked(CACHE / "sources" / Path(source["path"]).name, source["sha256"]))
    raw = np.rot90(raw)

    def measurement(name):
        x, y, w, h = ifc["regions"][name]["portrait_xywh"]
        return raw[y : y + h, x : x + w] * 65535

    def shadow(a):
        mask = np.indices(a.shape).sum(0) % 2 == 0
        measured = gaussian_filter(a * mask, 3) / gaussian_filter(mask.astype("float32"), 3)
        return gray((measured - 240) / 125)

    measured_helipad = measurement("helipad")
    metrics = {
        "registry_sha256": sha(REGISTRY),
        "runs": {},
        "measured_halo_green_dn16": float(ifc_green_sites(measurement("halo")).mean()),
        "ifc": {},
    }
    for key, path in runs.items():
        receipt = receipts[key]
        metrics["runs"][key] = {"label": path.name, **receipt}
        for profile in ifc["profiles"]:
            read_linear = partial(linear, key, profile)

            metrics["ifc"][key + "/" + profile] = ifc_profile_metrics(
                ifc, measured_helipad, read_linear
            )

    choose = [("fast", "iso2500"), ("quality", "iso1600"), ("quality", "iso700")]
    rows = []
    for mode, profile in choose:
        name = "tower-sky"
        rows.append(
            (
                f"{mode.title()}  |  {profile.upper()}  |  same physical green sites",
                [
                    ("Measured Bayer green", shadow(measurement(name))),
                    ("Previous", shadow(linear("previous_" + mode, profile, name)[1])),
                    ("Current", shadow(linear(mode, profile, name)[1])),
                ],
            )
        )
    board(output / "tower-sky.png", rows)
    board(
        output / "helipad.png",
        [
            (
                "Helipad  |  +4 EV camera RGB",
                [
                    ("Camera JPEG", ref("ifc", "helipad", "camera-jpeg")),
                    ("Noisy (Malvar)", ref("ifc", "helipad", "noisy")),
                    (
                        "Previous Quality, ISO 700",
                        restored("previous_quality", "ifc/iso700/helipad"),
                    ),
                    ("Current Quality, ISO 700", restored("quality", "ifc/iso700/helipad")),
                ],
            ),
            (
                "Conditioning ISO at the same native pixels",
                [
                    ("Fast, ISO 2500", restored("fast", "ifc/iso2500/helipad")),
                    ("Quality, ISO 2500", restored("quality", "ifc/iso2500/helipad")),
                    ("Quality, ISO 1600", restored("quality", "ifc/iso1600/helipad")),
                    ("Quality, ISO 700", restored("quality", "ifc/iso700/helipad")),
                ],
            ),
        ],
    )
    name = "open-sky-east"
    rows = []
    for kind in ("RGB at +4 EV", "Green residual, shared ±4 DN16 scale"):
        panels = []
        for p in ("iso700", "iso1600"):
            for key, label in (("previous_quality", "Previous"), ("quality", "Current")):
                sample = case("ifc", p, name)
                if kind.startswith("RGB"):
                    im = restored(key, sample)
                else:
                    a = linear(key, p, name)[1]
                    im = gray(0.5 + (a - gaussian_filter(a, 12)) / 8)
                panels.append((f"{label}, {p.upper()}", native_crop(im, (128, 128, 256, 256))))
        rows.append((kind, panels))
    board(output / "open-sky.png", rows)
    metrics["boards_sha256"] = {p.name: sha(p) for p in sorted(output.glob("*.png"))}
    write_json(output / "measurements.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fast", "quality"):
        parser.add_argument("--" + name, required=True)
    for name in ("previous-fast", "previous-quality"):
        parser.add_argument("--" + name, help="Parent run label for a matched historical review")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.previous_fast is None) != (args.previous_quality is None):
        parser.error("Supply --previous-fast and --previous-quality together for a matched review")
    if args.output.exists():
        parser.error("Choose a fresh output directory to preserve existing comparisons")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as stage:
        out = Path(stage) / "report"
        out.mkdir()
        report(args, out)
        out.rename(args.output)
