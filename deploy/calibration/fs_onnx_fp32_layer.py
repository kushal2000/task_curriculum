"""Run one fp16 layer of a strongly typed FoundationStereo ONNX in fp32, so TensorRT can build it on a GPU
without an fp16 kernel for it.

The RTX 3090 Ti (computer B, Ampere), TensorRT 10.16 and 11.4: "Could not find any implementation for node
/cost_agg/conv_patch/conv_patch.0/Conv" (a depthwise Conv3d, 28 groups, kernel = stride = 4, fp16). The 5090
builds it as is. This casts the layer's input to fp32, its weights / bias to fp32, its output back to fp16;
the rest of the network stays as exported. Dec 3: the left camera's 416 x 256 engine built this way on B is
within 0.28 mm median / 1.7 mm p99 of A's unpatched one on the same frames (box pixels), and the layer is not
among the slowest.

In ~/FoundationStereo, after trt/build_engine.py exported <name>.onnx and failed to build:
    mv pretrained_models/trt/<name>.onnx pretrained_models/trt/<name>.fp16conv.onnx
    python ~/task_curriculum/deploy/calibration/fs_onnx_fp32_layer.py pretrained_models/trt/<name>.fp16conv.onnx \
        pretrained_models/trt/<name>.onnx /cost_agg/conv_patch/conv_patch.0/Conv
    python trt/build_engine.py <the same arguments>      # finds <name>.onnx: builds the engine from it
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main() -> None:
    src, dst, name = sys.argv[1:4]
    m = onnx.load(src)
    g = m.graph
    conv = next(n for n in g.node if n.name == name)
    inits = {i.name: i for i in g.initializer}
    for w in conv.input[1:]:
        t = inits[w]
        t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), w))
    x_in, y_out = conv.input[0], conv.output[0]
    x32, y32 = x_in + "_fp32", y_out + "_fp32"
    up = helper.make_node("Cast", [x_in], [x32], name=name + "_to_fp32", to=TensorProto.FLOAT)
    down = helper.make_node("Cast", [y32], [y_out], name=name + "_to_fp16", to=TensorProto.FLOAT16)
    conv.input[0], conv.output[0] = x32, y32
    i = list(g.node).index(conv)
    g.node.insert(i + 1, down)
    g.node.insert(i, up)
    onnx.save(m, dst)
    print("patched", name, "->", dst)


if __name__ == "__main__":
    main()
