"""Measure a joint DINO/FPN/DRUNet hidden engine on one real native camera tile."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import tensorrt as trt
import torch

from demosaic.cfa import color_indices, pack
from demosaic.experiments.artifacts import reference
from demosaic.inference import load_checkpoint
from demosaic.io import read_raw
from demosaic.trt_half_encoder import HalfEncoderGraph
from demosaic.trt_inference import Engine, prepare_tensorrt
from demosaic.trt_pyramid import PyramidGraph


class JointGraph(PyramidGraph, HalfEncoderGraph):
    def __init__(self, logger, half_dino):
        super().__init__(logger)
        self.offsets = {}
        self.half_dino = half_dino
        self.in_dino = True

    def input(self, name, channels, tile):
        if name in self.offsets:
            return self.offsets[name]
        return super().input(name, channels, tile)

    def output(self, value, name):
        if name.startswith("offset_"):
            context = ("context_half", "context_quarter", "context_eighth")[int(name[-1])]
            self.offsets[context] = value
        else:
            super().output(value, name)

    def sum(self, lhs, rhs, dtype):
        if self.in_dino and self.half_dino and dtype == trt.float32:
            dtype = trt.float16
        return super().sum(lhs, rhs, dtype)

    def build(self, model, tile, aux):
        self.dino(model.context, tile)
        self.in_dino = False
        self.trunk(model.pretrained_rgb.network, tile)
        opts = self.builder.create_builder_config()
        opts.clear_flag(trt.BuilderFlag.TF32)
        opts.builder_optimization_level = 4
        opts.max_aux_streams = aux
        opts.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        profile = self.builder.create_optimization_profile()
        for index in range(self.network.num_inputs):
            x = self.network.get_input(index)
            shape = (1, *tuple(x.shape)[1:])
            profile.set_shape(x.name, shape, shape, shape)
        opts.add_optimization_profile(profile)
        blob = self.builder.build_serialized_network(self.network, opts)
        if blob is None:
            raise RuntimeError("Joint engine failed to compile")
        return bytes(blob)


class CaptureInputs:
    def __init__(self, engine):
        self.engine = engine
        self.inputs = None

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def __call__(self, *inputs):
        self.inputs = inputs
        return self.engine(*inputs)


def run(args):
    tile = args.tile
    raw, meta = read_raw(args.input)
    x, y = 3200, 3200
    raw = pack(torch.from_numpy(raw[y : y + tile, x : x + tile]).cuda()[None, None])
    colors = color_indices(meta.pattern, device="cuda")[None]
    wb = torch.tensor(meta.white_balance, device="cuda", dtype=torch.float32)[None]
    mat = torch.tensor(meta.camera_to_srgb, device="cuda", dtype=torch.float32)[None]
    model, state = load_checkpoint(args.checkpoint, "cuda")
    model.eval().set_noise(0.00128, 6.5536e-6)
    receipt = prepare_tensorrt(
        model,
        state,
        args.plans,
        tile=tile,
        batch_size=1,
        precision="float16",
        fp16_encoder=True,
        fused_pyramid=True,
        pyramid_level=4,
    )
    ck = state["loaded_sha256"]
    del state
    trunk, dino = model.pretrained_rgb.network.trt_engine, model.context.trt_engine
    model.context.trt_engine = capture_dino = CaptureInputs(dino)
    model.pretrained_rgb.network.trt_engine = capture_head = CaptureInputs(trunk)
    model(raw, raw.clamp_min(0) * 0.00128 + 6.5536e-6, colors, wb, mat)
    torch.cuda.synchronize()
    pixel, head = capture_dino.inputs[0], capture_head.inputs[0]
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    rows = []
    ref = None
    for name, aux, half in (
        ("separate", 0, False),
        ("joint", 0, False),
        ("joint-aux", 2, False),
        ("joint-aux-half-dino", 2, True),
    ):

        def separate():
            return trunk(head, *dino(pixel))[0]

        plan = None
        if name == "separate":
            call = separate
            realized_aux = None
        else:
            graph = JointGraph(logger, half)
            blob = graph.build(model, tile, aux)
            plan = hashlib.sha256(blob).hexdigest()
            engine = Engine(
                runtime,
                blob,
                head.device,
                tile,
                1,
                ("preview", "head"),
                (("hidden", torch.float16),),
            )
            realized_aux = engine.engine.num_aux_streams

            def call(engine=engine):
                return engine(pixel, head)[0]

        out = call()
        torch.cuda.synchronize()
        if ref is None:
            ref = out.clone()
        times = []
        for _ in range(9):
            t = time.perf_counter()
            out = call()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        diff = (ref.float() - out.float()).abs()
        rows.append(
            {
                "arm": name,
                "aux_requested": aux,
                "aux_actual": realized_aux,
                "fp16_dino_residual": half,
                "seconds": times,
                "median_seconds": statistics.median(times),
                "max_hidden_delta": float(diff.max()),
                "mean_hidden_delta": float(diff.mean()),
                "plan_sha256": plan,
            }
        )
        args.out.write_text(
            json.dumps(
                {
                    "checkpoint_sha256": ck,
                    "capture": reference(args.input),
                    "roi": [x, y, tile, tile],
                    "policy": "Native DINO and FP16 encoder; same captured head and normalized preview. Hidden inference only.",
                    "control": receipt,
                    "rows": rows,
                },
                indent=2,
            )
            + "\n"
        )
        print(name, rows[-1]["median_seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--plans", type=Path, default=Path(".cache/v120-trt-v1/plans"))
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        run(p.parse_args())
