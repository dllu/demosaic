"""Compare a validated native-backbone TensorRT export with Quality on the same cab RAF."""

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

from demosaic.release_models import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    binding = digest(a.checkpoint)
    directory = ROOT / "trt" / binding
    evidence = directory / "benchmark.json"
    validation = json.loads(evidence.read_text())
    if validation["checkpoint_sha256"] != binding or validation["size"] != 1024:
        raise ValueError("No matched whole-tile benchmark")
    registry = json.loads(REGISTRY.read_text())
    src = registry["sources"][registry["scenes"]["cab"]["input"]]
    raw = checked(CACHE / "sources" / Path(src["path"]).name, src["sha256"])
    report = {
        "checkpoint": binding,
        "source_sha256": src["sha256"],
        "source": str(raw),
        "benchmark_sha256": digest(evidence),
        "timer_sha256": digest(__file__),
        "exports": [],
    }
    if any(not 0 <= row["engine"]["rms"] <= 0.001 for row in validation["rows"]):
        report["status"] = "FP16 precision target missed; no whole-image time measured"
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            for i, mode in enumerate(("quality", "unified", "unified", "quality")):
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
                    argv.extend(
                        ["--checkpoint", str(a.checkpoint), "--unified-engine-dir", str(directory)]
                    )
                start = monotonic()
                subprocess.run(argv, check=True)
                elapsed = monotonic() - start
                meta = json.loads(image.with_suffix(".json").read_text())
                expected = binding if mode == "unified" else MODES["quality"].sha256
                if meta["checkpoint_sha256"] != expected:
                    raise ValueError("The CLI restored the wrong model")
                if mode == "unified":
                    use = meta["unified_neural_engine"]
                    if use["sha256"] != digest(evidence) or use["tiles"] != meta["tiles"] * 16:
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
        for mode in ("quality", "unified"):
            if len({r["tiff_sha256"] for r in report["exports"] if r["mode"] == mode}) != 1:
                raise ValueError(f"Repeated full-frame TIFFs differ for {mode}")
        report["status"] = "completed paired full-frame exports"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.output)


if __name__ == "__main__":
    main()
