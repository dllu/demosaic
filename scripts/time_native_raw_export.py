"""Time repeated full-frame RGB16 exports on the same cached GFX100S RAW as Quality."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

import tifffile
from benchmark_sensor_backbones import ROOT, digest
from fixed_qualitative import CACHE, REGISTRY, checked

from demosaic.naf_engine import NARROW_SIZES, narrow_directory, native_precision_ok, trial_name
from demosaic.release_models import MODES, QUALITY2_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--eager", action="store_true", help="Use the checkpoint's default PyTorch inference policy"
    )
    parser.add_argument("--scene", choices=("cab", "platform"), default="cab")
    parser.add_argument("--single-pass", action="store_true")
    parser.add_argument("--local-pass", action="store_true")
    parser.add_argument("--local-size", type=int, choices=NARROW_SIZES, default=384)
    parser.add_argument("--narrow-overlap", action="store_true")
    parser.add_argument("--deep-fp8", action="store_true")
    parser.add_argument("--trial-size", type=int, choices=(384, 512))
    parser.add_argument("--batch-size", type=int, choices=(1, 4, 8), default=1)
    parser.add_argument("--builder-level", type=int, choices=(2, 4, 5), default=2)
    parser.add_argument("--trunk-replay", action="store_true")
    parser.add_argument("--native-optical-graph", action="store_true")
    parser.add_argument(
        "--both-controls",
        action="store_true",
        help="Interleave both public quality modes with the research engine",
    )
    a = parser.parse_args()
    if a.deep_fp8 and not (a.narrow_overlap and a.local_size in (384, 416)):
        parser.error("Deep FP8 requires a matched narrow tile")
    if a.native_optical_graph and (not a.local_pass or a.trunk_replay or a.batch_size != 1):
        parser.error("Full optical capture requires --local-pass and a batch-one engine")
    if a.local_size != 384 and not (a.local_pass and a.narrow_overlap):
        parser.error("Larger local tiles require --local-pass --narrow-overlap")
    if a.trial_size and (a.single_pass or a.local_pass or a.narrow_overlap):
        parser.error("Use the trial geometry alone")
    if not a.trial_size and (a.batch_size != 1 or a.builder_level != 2 or a.trunk_replay):
        parser.error("Batch and graph options require a trial geometry")
    if a.trial_size:
        a.local_pass = True
    if a.narrow_overlap and not a.local_pass:
        parser.error("The 32-pixel overlap trial requires --local-pass")
    if a.local_pass and a.single_pass:
        parser.error("Choose one accelerated tile size")
    a.single_pass = a.single_pass or a.local_pass
    if a.single_pass and a.eager:
        parser.error("Single pass requires the corresponding accelerated engine")
    binding = digest(a.checkpoint)
    directory = ROOT / "trt" / binding
    if a.single_pass:
        directory /= "local-pass" if a.local_pass else "single-pass"
        if a.narrow_overlap:
            directory = directory.with_name(narrow_directory(a.local_size, deep_fp8=a.deep_fp8))
        if a.trial_size:
            directory = directory.with_name(
                trial_name(a.trial_size, a.batch_size, a.builder_level, a.trunk_replay)
            )
    evidence = directory / "benchmark.json"
    registry = json.loads(REGISTRY.read_text())
    src = registry["sources"][registry["scenes"][a.scene]["input"]]
    raw = checked(CACHE / "sources" / Path(src["path"]).name, src["sha256"])
    report = {
        "checkpoint": binding,
        "source_sha256": src["sha256"],
        "source": str(raw),
        "backend": "eager" if a.eager else "TensorRT",
        "scene": a.scene,
        "timer_sha256": digest(__file__),
        "exports": [],
    }
    precision_ok = True
    if not a.eager:
        validation = json.loads(evidence.read_text())
        if bool(validation.get("deep_fp8")) != a.deep_fp8:
            raise ValueError("Wrong quantization experiment")
        if validation.get("single_pass", False) != a.single_pass:
            raise ValueError("Engine layout mismatch")
        report["single_pass"] = a.single_pass
        if validation.get("narrow_overlap", False) != a.narrow_overlap:
            raise ValueError("Wrong overlap experiment")
        if a.single_pass:
            expected = 32 if a.narrow_overlap else 64 if a.local_pass else 128
            if validation["overlap"] != expected:
                raise ValueError("Wrong single-pass overlap")
            report["overlap"] = expected
        if a.trial_size and any(
            validation[k] != getattr(a, k) for k in ("batch_size", "builder_level", "trunk_replay")
        ):
            raise ValueError("Wrong batch or TensorRT policy")
        if validation["checkpoint_sha256"] != binding or validation["size"] != (
            a.trial_size or (a.local_size if a.local_pass else 1024)
        ):
            raise ValueError("No matched whole-tile benchmark")
        report["benchmark_sha256"] = digest(evidence)
        precision_ok = native_precision_ok(validation, fp8_benchmark=a.deep_fp8)
        if a.deep_fp8:
            report["research_fp8"] = True
            report["within_fp16_tolerance"] = all(
                row["engine"]["rms"] <= 0.001 for row in validation["rows"]
            )
        if a.batch_size > 1:
            precision_ok &= 0 <= validation["singleton_rms"] <= 0.001
    if not precision_ok:
        report["status"] = "Precision target missed. No whole-image time measured."
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            controls = ["quality", "quality2"] if a.both_controls else ["quality"]
            for i, mode in enumerate([*controls, "unified", "unified", *reversed(controls)]):
                image = Path(temporary) / f"{mode}-{i}.tiff"
                argv = [
                    str(Path(sys.executable).parent / "demosaic"),
                    "infer",
                    str(raw),
                    str(image),
                    "--mode",
                    mode,
                ]
                if mode == "unified":
                    argv.extend(["--checkpoint", str(a.checkpoint)])
                    if a.deep_fp8:
                        argv.append("--benchmark-deep-fp8")
                    if a.native_optical_graph:
                        argv.append("--native-optical-graph")
                    if not a.eager:
                        argv.extend(["--unified-engine-dir", str(directory)])
                start = monotonic()
                subprocess.run(argv, check=True)
                elapsed = monotonic() - start
                meta = json.loads(image.with_suffix(".json").read_text())
                expected = {
                    "unified": binding,
                    "quality": MODES["quality"].sha256,
                    "quality2": QUALITY2_SHA256,
                }[mode]
                if meta["checkpoint_sha256"] != expected:
                    raise ValueError("The CLI restored the wrong model")
                if mode == "unified" and not a.eager:
                    if a.native_optical_graph and meta["cuda_tile_graphs"] != 1:
                        raise ValueError("Missing native optical graph")
                    use = meta["unified_neural_engine"]
                    if use["sha256"] != digest(evidence) or use["tiles"] != meta["tiles"] * (
                        1 if a.single_pass else 16
                    ):
                        raise ValueError("Some of the full-frame native patches bypassed TensorRT")
                with tifffile.TiffFile(image) as tiff:
                    shape = tiff.pages[0].shape
                    if (
                        tuple(sorted(shape[:2])) != (8746, 11662)
                        or shape[2] != 3
                        or tiff.pages[0].dtype.name != "uint16"
                    ):
                        raise ValueError("Expected full native 102 MP RGB16 TIFF")
                report["exports"].append(
                    {
                        "mode": mode,
                        "checkpoint": expected,
                        "tiff_sha256": digest(image),
                        "shape": shape,
                        "wall_seconds": elapsed,
                        "end_to_end_seconds": meta["end_to_end_seconds"],
                        "receipt": meta,
                    }
                )
                image.unlink()
        for mode in (*controls, "unified"):
            if len({r["tiff_sha256"] for r in report["exports"] if r["mode"] == mode}) != 1:
                raise ValueError(f"Repeated full-frame TIFFs differ for {mode}")
        report["status"] = "completed paired full-frame exports"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.output)


if __name__ == "__main__":
    main()
