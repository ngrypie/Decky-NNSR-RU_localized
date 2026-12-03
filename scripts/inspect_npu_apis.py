#!/usr/bin/env python3
"""Inspect installed amd-quark 0.13 and mlir-aie 1.4.5 IRON APIs."""
import inspect
import quark.onnx as qo
from quark.onnx.quantization.config.custom_config import get_default_config
import aie.iron as iron
from aie.iron.device import NPU2

print("Quark default XINT8:", get_default_config("XINT8"))
print("Quark ModelQuantizer sig:", inspect.signature(qo.ModelQuantizer.quantize_model))
print("IRON symbols:", [x for x in dir(iron) if not x.startswith("_")])
print("NPU2:", NPU2, [x for x in dir(NPU2) if not x.startswith("_")][:15])
try:
    import aie.iron.compile as ic
    print("iron.compile:", [x for x in dir(ic) if not x.startswith("_")])
except Exception as e:
    print("iron.compile err:", e)
try:
    import aie.compiler.aiecc.main as aiecc_main
    print("aiecc_main:", aiecc_main.__file__)
except Exception as e:
    print("aiecc_main err:", e)
