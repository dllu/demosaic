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
