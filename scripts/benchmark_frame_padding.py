"""Check an optimized frame restorer against its archived training source and time native tiles."""

import argparse
import importlib.util
import json
import tarfile
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from demosaic.cfa import color_indices
from demosaic.frame_geometry import sensor_frame
from demosaic.precision import ieee_fp32
from demosaic.unified_frame import FrameUnifiedGAT
from fixed_qualitative import sha


def evaluate(checkpoint, frozen_model):
    torch.manual_seed(962124)
    torch.set_num_threads(2)
    weights = load_file(checkpoint)
    times = {"frozen": [], "optimized": []}
    rows = []
    for device in ("cpu", "cuda"):
        models = {}
        for name, cls in (("frozen", frozen_model), ("optimized", FrameUnifiedGAT)):
            model = cls().to(device=device, memory_format=torch.channels_last).eval()
            model.load_state_dict(weights)
            model.set_noise(0.00018, 5e-8)
            models[name] = model
        shapes = [(48, 72), (60, 68), (96, 96), (160, 176)]
        if device == "cuda":
            shapes.append((512, 512))
        for i, (h, w) in enumerate(shapes):
            raw = torch.rand(2, 4, h // 2, w // 2, device=device).contiguous(
                memory_format=torch.channels_last
            )
            colors = color_indices(("RGGB", "BGGR", "GBRG", "GRBG")[i % 4], device=device)[
                None
            ].expand(2, -1)
            wb = raw.new_tensor([[1.8, 1, 1.5]]).expand(2, -1)
            matrix = torch.eye(3, device=device)[None].expand(2, -1, -1)
            field = torch.randn(2, 4, h, w, device=device) * 0.3
            frame = sensor_frame([(220, 501), (1510, 2400)], (8700, 11600), device=device)
            args = (raw, None, colors, wb, matrix)
            for policy, options in [
                ("embedded", {"lens_offsets": field}),
                ("blind", {"shared_frame": True}),
            ]:
                options.update(blur_sigma=(0.23, 0.2, 0.15), sensor_frame=frame)
                with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                    outputs = {k: m(*args, **options) for k, m in models.items()}
                    error = float((outputs["frozen"] - outputs["optimized"]).abs().max())
                    if error != 0:
                        raise ValueError(f"Output differs at {h}×{w}, {device}, {policy}: {error}")
                    rows.append(
                        dict(device=device, shape=[h, w], ca=policy, max_absolute_difference=error)
                    )
                    if h == 512 and policy == "embedded":
                        for order in [
                            ("frozen", "optimized"),
                            ("optimized", "frozen"),
                            ("frozen", "optimized"),
                        ]:
                            for key in order:
                                model = models[key]
                                model(*args, **options)
                                torch.cuda.synchronize()
                                start = time.monotonic()
                                for _ in range(20):
                                    model(*args, **options)
                                torch.cuda.synchronize()
                                times[key].append((time.monotonic() - start) * 50)
    return rows, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    relative = "src/demosaic/unified_frame.py"
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "frozen.py"
        with tarfile.open(args.source_archive) as archive:
            source.write_bytes(archive.extractfile(relative).read())
        spec = importlib.util.spec_from_file_location("demosaic._frozen_frame", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with torch.inference_mode(), ieee_fp32():
            rows, times = evaluate(args.checkpoint, module.FrameUnifiedGAT)
        result = dict(
            weights_sha256=sha(args.checkpoint),
            frozen_source_sha256=sha(source),
            optimized_source_sha256=sha(Path(relative)),
            program_sha256=sha(Path(__file__)),
            replays=rows,
            milliseconds_per_two_512_tiles=times,
            rounds=3,
            forwards_per_round=20,
            device=torch.cuda.get_device_name(),
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
