# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under AGPL-3.0 with the additional permission of homr (https://github.com/liebharc/homr), see agpl-3.0.txt and
# homr-exception.md in src/main/assets/licenses.

"""Stand-in for the onnxruntime package, which has no Android build for Python.

It offers the part of the API that homr calls and runs the models with ONNX Runtime's Android library, through
OnnxBridge.kt and HomrDecoder.kt. Models are looked up by file name in the folder given to set_model_dir().
"""

import os

import numpy as np
from app.musicsheet.reader import HomrDecoder, OnnxBridge
from java import jarray, jbyte, jlong
from java.lang import String

_model_dir = ""


def set_model_dir(path):
    global _model_dir
    _model_dir = path


def get_available_providers():
    return ["CPUExecutionProvider"]


def set_default_logger_severity(level):
    pass


class OrtValue:
    """A tensor that stays on the Java side, so the decoder's cache is not copied through Python at every step."""

    def __init__(self, tensor):
        self.tensor = tensor

    @staticmethod
    def ortvalue_from_numpy(array, device="cpu", device_id=0):
        array = np.ascontiguousarray(array)
        return OrtValue(
            OnnxBridge.tensor(jarray(jbyte)(array.tobytes()), str(array.dtype), jarray(jlong)(array.shape))
        )

    def numpy(self):
        dtype = np.dtype(str(OnnxBridge.dtype(self.tensor)))
        shape = [int(n) for n in OnnxBridge.shape(self.tensor)]
        return np.frombuffer(bytes(OnnxBridge.bytes(self.tensor)), dtype=dtype).reshape(shape).copy()

    def __del__(self):
        self.tensor.close()


class IOBinding:
    def __init__(self):
        self.inputs = {}
        self.output_names = []
        self.outputs = []

    def bind_cpu_input(self, name, array):
        self.inputs[name] = OrtValue.ortvalue_from_numpy(array)

    def bind_ortvalue_input(self, name, value):
        self.inputs[name] = value

    def bind_output(self, name, device="cpu", device_id=0):
        if name not in self.output_names:
            self.output_names.append(name)

    def get_outputs(self):
        return self.outputs


class InferenceSession:
    def __init__(self, path, providers=None):
        name = os.path.basename(path)
        # Several staffs are read at the same time, each on one core. The other models get all fast cores.
        threads = 1 if name.startswith(("encoder", "decoder")) else 4
        if name.startswith("decoder"):
            # The app works with two parts of this model, see docs/models.md.
            self._start = OnnxBridge.open(os.path.join(_model_dir, "decoder_start.onnx"), threads)
            name = "decoder_step.onnx"
        self._session = OnnxBridge.open(os.path.join(_model_dir, name), threads)

    def get_providers(self):
        return get_available_providers()

    def io_binding(self):
        return IOBinding()

    def run_with_iobinding(self, iobinding):
        iobinding.outputs = self._run(iobinding.output_names, iobinding.inputs)

    def run(self, output_names, inputs):
        names = output_names or [str(name) for name in OnnxBridge.outputNames(self._session)]
        values = {name: OrtValue.ortvalue_from_numpy(array) for name, array in inputs.items()}
        return [value.numpy() for value in self._run(names, values)]

    def _run(self, output_names, inputs):
        results = OnnxBridge.run(
            self._session,
            jarray(String)(list(inputs)),
            [value.tensor for value in inputs.values()],
            jarray(String)(output_names),
        )
        return [OrtValue(tensor) for tensor in results]

    def decode(self, context, max_length, end_token):
        """Runs homr's decoder until the end of the staff. Returns the tokens and the attention of each step."""
        result = HomrDecoder.decode(
            self._start,
            self._session,
            jarray(jbyte)(np.ascontiguousarray(context).tobytes()),
            jarray(jlong)(context.shape),
            max_length,
            end_token,
        )
        tokens = np.array(list(result.getTokens()), dtype=np.int64).reshape(-1, 6)
        attention = np.array(list(result.getAttention()), dtype=np.float32).reshape(-1, 2)
        return tokens, attention
