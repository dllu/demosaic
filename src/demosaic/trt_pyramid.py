"""TensorRT ConvNeXt and trained top-down pyramid in one engine."""

import tensorrt as trt

from .trt_graph import Graph


class PyramidGraph(Graph):
    def dino(self, context, tile):
        stages = []
        self.output = lambda value, name: stages.append(value)
        super().dino(context.backbone, tile)
        del self.output
        pyramid = [self.conv(value, layer) for value, layer in zip(stages, context.laterals)]
        for i in range(2, -1, -1):
            pyramid[i] = self.sum(pyramid[i], self.upsample(pyramid[i + 1]), trt.float16)
        for i, (smooth, projection, gate) in enumerate(
            zip(context.smooth, context.projections, context.gates)
        ):
            offset = self.upsample(self.conv(self.conv(pyramid[i], smooth), projection))
            offset = self.network.add_elementwise(
                self.cast(offset, trt.float32),
                self.channel_constant(gate),
                trt.ElementWiseOperation.PROD,
            ).get_output(0)
            self.output(offset, f"offset_{i}")

    def upsample(self, value):
        layer = self.network.add_resize(value)
        layer.resize_mode = trt.InterpolationMode.LINEAR
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
        layer.scales = (1.0, 1.0, 2.0, 2.0)
        return layer.get_output(0)
