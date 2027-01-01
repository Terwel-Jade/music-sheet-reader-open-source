"""Makes the changed models that ship with the app from homr's own ones. See docs/models.md.

    python make_models.py staff-finder <segnet.onnx> <folder with .npy patches> <staff_finder_int8.onnx>
    python make_models.py decoder <decoder.onnx> <app/src/main/assets>

Needs the packages onnx, onnxruntime and numpy.
"""

import glob
import hashlib
import os
import struct
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper


def staff_finder(source, patches, target):
    """Stores the weights and the intermediate results of the staff finder in 8 bits instead of 32.

    The patches are parts of page images as homr cuts them, with the shape (n, 3, height, width). They show which
    range of values the model works with.
    """
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    images = np.concatenate([np.load(file) for file in sorted(glob.glob(os.path.join(patches, "*.npy")))])

    class Patches(CalibrationDataReader):
        def __init__(self):
            self.batches = iter([images[i : i + 4].astype(np.float32) for i in range(0, len(images), 4)])

        def get_next(self):
            batch = next(self.batches, None)
            return None if batch is None else {"input": batch}

    prepared = target + ".tmp"
    quant_pre_process(source, prepared, skip_symbolic_shape=True)
    quantize_static(
        prepared,
        target,
        Patches(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "Concat", "Add", "Resize", "MaxPool", "Relu"],
    )
    os.remove(prepared)


def _looks_at_image(node):
    # The layers take turns: caches 0 and 1 hold the symbols written so far, 2 and 3 the image, and so on.
    return node.op_type == "MultiHeadAttention" and int(node.input[6].removeprefix("cache_in")) % 4 == 2


def _prune(graph):
    """Removes everything that no output needs."""
    needed = {output.name for output in graph.output}
    nodes = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            nodes.insert(0, node)
            needed.update(node.input)
    initializers = [value for value in graph.initializer if value.name in needed]
    inputs = [value for value in graph.input if value.name in needed]
    for field, values in ((graph.node, nodes), (graph.initializer, initializers), (graph.input, inputs)):
        del field[:]
        field.extend(values)
    del graph.value_info[:]


def split_decoder(model):
    """Splits homr's decoder into what is done once for a staff and what is done for each symbol."""
    start, step = onnx.ModelProto(), onnx.ModelProto()
    start.CopyFrom(model)
    step.CopyFrom(model)

    image = {}  # cache name: the tensor it is made of
    for node in step.graph.node:
        if node.op_type == "MultiHeadAttention" and _looks_at_image(node):
            query, key, value, *_, key_cache, value_cache = node.input
            image[key_cache], image[value_cache] = key, value
            del node.input[:]
            node.input.extend([query, key_cache, value_cache])
            del node.output[1:]
        else:
            for i, name in enumerate(node.input):
                if name.startswith("cache_out"):
                    node.input[i] = name.replace("out", "in")
    outputs = [value for value in step.graph.output if value.name.replace("out", "in") not in image]
    del step.graph.output[:]
    step.graph.output.extend(outputs)
    _prune(step.graph)

    heads, width = 8, 64
    del start.graph.output[:]
    start.graph.initializer.append(helper.make_tensor("split_heads", TensorProto.INT64, [4], [1, -1, heads, width]))
    for node in start.graph.node:
        for i, name in enumerate(node.output):
            if name.startswith("cache_out"):
                node.output[i] = "unused_" + name
    for cache, source in image.items():
        output = cache.replace("in", "out")
        start.graph.node.append(helper.make_node("Reshape", [source, "split_heads"], [cache + "_split"]))
        start.graph.node.append(helper.make_node("Transpose", [cache + "_split"], [output], perm=[0, 2, 1, 3]))
        start.graph.output.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, [1, heads, None, width]))
    _prune(start.graph)
    return start, step


def make_patch(old, new, chunks):
    """Describes new as pieces of old and new bytes, in the format that Patch.kt reads."""
    out = [hashlib.sha256(new).digest()]
    done = 0

    def add(length_and_offset, data=b""):
        out.append(struct.pack(">qi", *length_and_offset) + data)

    def literal(end):
        if end > done:
            add((-1, end - done), new[done:end])

    for chunk in chunks:
        at, source = new.find(chunk, done), old.find(chunk)
        if at < 0 or source < 0:
            continue
        literal(at)
        add((source, len(chunk)))
        done = at + len(chunk)
    literal(len(new))
    return b"".join(out)


def decoder(source, assets):
    with open(source, "rb") as file:
        old = file.read()
    for name, model in zip(("decoder_start", "decoder_step"), split_decoder(onnx.load_from_string(old)), strict=True):
        new = model.SerializeToString(deterministic=True)
        chunks = [value.raw_data for value in model.graph.initializer if len(value.raw_data) > 1000]
        patch = make_patch(old, new, chunks)
        with open(os.path.join(assets, name + ".patch"), "wb") as file:
            file.write(patch)
        print(name, len(new), "bytes, patch", len(patch))


if __name__ == "__main__":
    {"staff-finder": staff_finder, "decoder": decoder}[sys.argv[1]](*sys.argv[2:])
