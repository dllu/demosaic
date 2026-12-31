"""Frame-scoped CUDA Graph for an inference policy with constant tile geometry."""

import torch


class TileGraph:
    def __init__(self, predict, args):
        device = args[0].device
        self.stream = torch.cuda.Stream(device=device)
        self.caller = torch.cuda.current_stream(device)
        self.stream.wait_stream(self.caller)
        with torch.cuda.stream(self.stream):
            self.args = tuple(x.clone() if x is not None else None for x in args)
            # Warm lazy plans, Triton kernels and cuDNN before capture.
            predict(*self.args)
            self.stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.output = predict(*self.args)
        self.caller.wait_stream(self.stream)

    def __call__(self, *args):
        self.stream.wait_stream(self.caller)
        with torch.cuda.stream(self.stream):
            for dest, src in zip(self.args, args, strict=True):
                if src is not None:
                    dest.copy_(src)
                    src.record_stream(self.stream)
            self.graph.replay()
        self.caller.wait_stream(self.stream)
        return self.output


class FrameScalars(torch.overrides.TorchFunctionMode):
    """Reuse only immutable scalar constants during eager capture and its warmup."""

    def __init__(self):
        super().__init__()
        self.constants = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.as_tensor and len(args) == 1 and type(args[0]) in (int, float):
            key = (type(args[0]), args[0], tuple(sorted(kwargs.items())))
            if key not in self.constants:
                self.constants[key] = func(*args, **kwargs)
            return self.constants[key]
        return func(*args, **kwargs)


class NativeOpticalReplay:
    """Replay one frame's native NAFNet path, including the moving lens field."""

    def __init__(self, model):
        from .directional_nafnet import DirectionalNAFNet
        from .naf_engine import NARROW_SIZES, NativePatchEngines

        engine = getattr(model, "neural_engine", None)
        if (
            not isinstance(model, DirectionalNAFNet)
            or not isinstance(engine, NativePatchEngines)
            or engine.replay
            or engine.batch_size != 1
            or not any(set(engine.plans) == {(s, s)} for s in NARROW_SIZES)
            or model.shot == model.read == 0
        ):
            raise ValueError("Expected noisy Directional NAFNet with one local TensorRT patch")
        self.model = model
        self.size = next(iter(engine.plans))[0]
        self.plan = engine.plans[self.size, self.size]
        self.scalars = FrameScalars()
        self.graph = None

    def __call__(self, samples, variance, colors, wb, matrix, *, lens_offsets):
        s = self.size
        if samples.shape != (1, 4, s // 2, s // 2) or lens_offsets.shape != (1, 4, s, s):
            raise ValueError(f"Expected a {s} px optical tile")
        args = (samples, variance, colors, wb, matrix, lens_offsets)
        if self.graph is None:
            model = self.model
            # Both are immutable within this frame and prepared outside capture.
            self.cutoff = torch.as_tensor(model.saturation_cutoff, device=samples.device)
            self.sigma = (
                None
                if model.optical_sigma is None
                else torch.as_tensor(model.optical_sigma, device=samples.device)
            )

            def predict(raw, var, cfa, balance, transform, offsets):
                return model(
                    raw,
                    var,
                    cfa,
                    balance,
                    transform,
                    lens_offsets=offsets,
                    saturation_cutoff=self.cutoff,
                    blur_sigma=self.sigma,
                )

            before = self.plan.tiles
            with self.scalars:
                self.graph = TileGraph(predict, args)
            # One warmup and one capture. Only replays contribute to frame usage.
            calls = self.plan.tiles - before
            self.plan.counts.tiles = before
            if calls != 2:
                raise RuntimeError("Native graph did not capture exactly one patch per tile")
        result = self.graph(*args)
        self.plan.counts.tiles = self.plan.tiles + 1
        return result
