#!/usr/bin/env python3
"""Strip outer FP32<->UINT8 QuantizeLinear & DequantizeLinear boundary nodes from AMD Quark XINT8 ONNX models.

Why: Live ORT profiling on ROG Xbox Ally X (Ryzen AI Z2 Extreme) revealed:
  - Actual XDNA 2 NPU subgraph (vitis_ai_ep_1):  6.00 ms
  - Outer QuantizeLinear (FP32->UINT8 on CPU):  18.21 ms  (71% overhead!)
  - Outer DequantizeLinear (UINT8->FP32 on CPU): 1.61 ms

By moving those two trivial scalar scale/zero-point conversions into our Radeon 890M Vulkan
compute shaders (cs_autosr_pre_s2d & cs_autosr_composite_v3, which ALREADY touch every pixel!),
the XDNA 2 NPU graph accepts native UINT8/INT8 directly with ZERO CPU quant/dequant overhead!
"""

import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def get_init_val(graph, name: str):
    for init in graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    for node in graph.node:
        if node.op_type == "Constant" and node.output[0] == name:
            for attr in node.attribute:
                if attr.name == "value":
                    return numpy_helper.to_array(attr.t)
    return None


def _permute_shape_nchw_to_nhwc(tensor_type) -> None:
    dims = list(tensor_type.shape.dim)
    if len(dims) != 4:
        return
    order = (0, 2, 3, 1)
    saved = [(d.dim_value, d.dim_param) for d in dims]
    for dst_i, src_i in enumerate(order):
        val, param = saved[src_i]
        dims[dst_i].ClearField("dim_value")
        dims[dst_i].ClearField("dim_param")
        if param:
            dims[dst_i].dim_param = param
        else:
            dims[dst_i].dim_value = val


def _is_nhwc_u8io(model: onnx.ModelProto) -> bool:
    graph = model.graph
    if not graph.input or not graph.output:
        return False
    g_in = graph.input[0]
    g_out = graph.output[0]
    in_dims = [d.dim_value for d in g_in.type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in g_out.type.tensor_type.shape.dim]
    if len(in_dims) != 4 or len(out_dims) != 4:
        return False
    in_consumers = [n for n in graph.node if g_in.name in n.input]
    out_producers = [n for n in graph.node if g_out.name in n.output]
    has_in_tr = (
        len(in_consumers) == 1
        and in_consumers[0].op_type == "Transpose"
        and any(a.name == "perm" and list(a.ints) == [0, 3, 1, 2] for a in in_consumers[0].attribute)
    )
    has_out_tr = (
        len(out_producers) == 1
        and out_producers[0].op_type == "Transpose"
        and any(a.name == "perm" and list(a.ints) == [0, 2, 3, 1] for a in out_producers[0].attribute)
    )
    if has_in_tr and has_out_tr:
        return True
    return in_dims[3] in (4, 12, 16, 48, 75, 108) and in_dims[1] > in_dims[3] and in_dims[2] > in_dims[3]


def convert_u8io_to_nhwc(model: onnx.ModelProto, meta: dict | None = None) -> tuple[onnx.ModelProto, bool]:
    """Idempotently wrap NCHW u8io ONNX I/O with boundary Transpose nodes to expose native NHWC [1,H,W,C]."""
    if _is_nhwc_u8io(model):
        if meta is not None:
            meta["layout"] = "NHWC"
        return model, False

    graph = model.graph
    g_in = graph.input[0]
    g_out = graph.output[0]
    in_dims = [d.dim_value for d in g_in.type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in g_out.type.tensor_type.shape.dim]
    if len(in_dims) != 4 or len(out_dims) != 4:
        raise ValueError(f"Expected 4D tensors for NHWC conversion, got in={in_dims}, out={out_dims}")

    in_nchw_name = g_in.name + "_nchw"
    for n in graph.node:
        for idx, inp in enumerate(n.input):
            if inp == g_in.name:
                n.input[idx] = in_nchw_name
    in_tr = helper.make_node("Transpose", [g_in.name], [in_nchw_name], name="nhwc_to_nchw", perm=[0, 3, 1, 2])
    graph.node.insert(0, in_tr)

    out_nchw_name = g_out.name + "_nchw"
    for n in graph.node:
        for idx, outp in enumerate(n.output):
            if outp == g_out.name:
                n.output[idx] = out_nchw_name
    out_tr = helper.make_node("Transpose", [out_nchw_name], [g_out.name], name="nchw_to_nhwc", perm=[0, 2, 3, 1])
    graph.node.append(out_tr)

    _permute_shape_nchw_to_nhwc(g_in.type.tensor_type)
    _permute_shape_nchw_to_nhwc(g_out.type.tensor_type)
    del graph.value_info[:]
    onnx.checker.check_model(model)
    if meta is not None:
        meta["layout"] = "NHWC"
    return model, True


def strip_outer_qdq(in_onnx: Path, out_onnx: Path, nhwc: bool = True) -> dict:
    model = onnx.load(str(in_onnx))
    graph = model.graph

    meta = {
        "source_onnx": str(in_onnx),
        "stripped_onnx": str(out_onnx),
        "input_quant": None,
        "output_quant": None,
    }

    # 1. Strip leading QuantizeLinear directly consuming graph.input[0]
    g_in = graph.input[0]
    in_consumers = [n for n in graph.node if g_in.name in n.input]
    if len(in_consumers) == 1 and in_consumers[0].op_type == "QuantizeLinear":
        qnode = in_consumers[0]
        scale = float(np.array(get_init_val(graph, qnode.input[1])).reshape(-1)[0])
        zp_arr = get_init_val(graph, qnode.input[2]) if len(qnode.input) > 2 else np.array(0, dtype=np.uint8)
        zp = int(np.array(zp_arr).reshape(-1)[0])
        q_dtype = TensorProto.UINT8 if np.array(zp_arr).dtype == np.uint8 else TensorProto.INT8
        q_out_name = qnode.output[0]

        # Rewire all consumers of q_out_name to read directly from g_in.name, and change g_in type to UINT8/INT8
        for n in graph.node:
            for idx, inp in enumerate(n.input):
                if inp == q_out_name:
                    n.input[idx] = g_in.name
        g_in.type.tensor_type.elem_type = q_dtype
        graph.node.remove(qnode)
        meta["input_quant"] = {
            "scale": scale,
            "inv_scale": 1.0 / scale,
            "zero_point": zp,
            "dtype": "uint8" if q_dtype == TensorProto.UINT8 else "int8",
        }

    # 2. Strip trailing DequantizeLinear directly producing graph.output[0]
    g_out = graph.output[0]
    out_producers = [n for n in graph.node if g_out.name in n.output]
    if len(out_producers) == 1 and out_producers[0].op_type == "DequantizeLinear":
        dqnode = out_producers[0]
        scale = float(np.array(get_init_val(graph, dqnode.input[1])).reshape(-1)[0])
        zp_arr = get_init_val(graph, dqnode.input[2]) if len(dqnode.input) > 2 else np.array(0, dtype=np.uint8)
        zp = int(np.array(zp_arr).reshape(-1)[0])
        dq_dtype = TensorProto.UINT8 if np.array(zp_arr).dtype == np.uint8 else TensorProto.INT8
        dq_in_name = dqnode.input[0]

        # Rewire producer of dq_in_name to output directly to g_out.name
        for n in graph.node:
            for idx, outp in enumerate(n.output):
                if outp == dq_in_name:
                    n.output[idx] = g_out.name
        g_out.type.tensor_type.elem_type = dq_dtype
        graph.node.remove(dqnode)
        meta["output_quant"] = {
            "scale": scale,
            "zero_point": zp,
            "dtype": "uint8" if dq_dtype == TensorProto.UINT8 else "int8",
        }

    # 2b. CRITICAL SILICON FIX (Verified on AMD Ryzen AI 1.9.0 VAIP [AMD_AIE2P_4x8_CMC_Overlay]):
    # VAIP 1.9.0 silently zeroes outputs of quantized Clip(min < 0, max > 0) (e.g. Clip(-0.5, +0.5))!
    # When the tail is Conv -> QL_head -> DQL -> Clip -> QL_tail, remove redundant (DQL -> Clip -> QL_tail)
    # because UINT8 saturation already bounds the residual, and record QL_head's exact scale/zero_point.
    tail_nodes = [n for n in graph.node if g_out.name in n.output]
    if len(tail_nodes) == 1 and tail_nodes[0].op_type == "QuantizeLinear":
        tail_ql = tail_nodes[0]
        prev_nodes = [n for n in graph.node if tail_ql.input[0] in n.output]
        if len(prev_nodes) == 1 and prev_nodes[0].op_type == "Clip":
            clip_node = prev_nodes[0]
            pre_clip = [n for n in graph.node if clip_node.input[0] in n.output]
            if len(pre_clip) == 1 and pre_clip[0].op_type == "DequantizeLinear":
                dql_pre = pre_clip[0]
                head_qls = [n for n in graph.node if dql_pre.input[0] in n.output]
                if len(head_qls) == 1 and head_qls[0].op_type == "QuantizeLinear":
                    head_ql = head_qls[0]
                    h_scale = float(np.array(get_init_val(graph, head_ql.input[1])).reshape(-1)[0])
                    h_zp_arr = get_init_val(graph, head_ql.input[2]) if len(head_ql.input) > 2 else np.array(0, dtype=np.uint8)
                    h_zp = int(np.array(h_zp_arr).reshape(-1)[0])
                    h_dtype = TensorProto.UINT8 if np.array(h_zp_arr).dtype == np.uint8 else TensorProto.INT8
                    graph.node.remove(tail_ql)
                    graph.node.remove(clip_node)
                    graph.node.remove(dql_pre)
                    head_ql.output[0] = g_out.name
                    g_out.type.tensor_type.elem_type = h_dtype
                    meta["output_quant"] = {
                        "scale": h_scale,
                        "zero_point": h_zp,
                        "dtype": "uint8" if h_dtype == TensorProto.UINT8 else "int8",
                        "vaip_neg_clip_stripped": True,
                    }

    # Prune dead Constant nodes and orphaned initializers so ORT emits zero CleanUnusedInitializers warnings
    changed = True
    while changed:
        changed = False
        used_inputs = set()
        for n in graph.node:
            for inp in n.input:
                if inp:
                    used_inputs.add(inp)
        for o in graph.output:
            used_inputs.add(o.name)
        dead_consts = [n for n in graph.node if n.op_type == "Constant" and all(o not in used_inputs for o in n.output)]
        if dead_consts:
            for dc in dead_consts:
                graph.node.remove(dc)
            changed = True

    used_inputs = set()
    for n in graph.node:
        for inp in n.input:
            if inp:
                used_inputs.add(inp)
    for o in graph.output:
        used_inputs.add(o.name)
    keep_inits = [init for init in graph.initializer if init.name in used_inputs]
    del graph.initializer[:]
    graph.initializer.extend(keep_inits)

    # Remove stale value_info entries matching input/output names or dead tensors so shape inference stays clean
    keep_vi = [vi for vi in graph.value_info if vi.name in used_inputs and vi.name not in (g_in.name, g_out.name)]
    del graph.value_info[:]
    graph.value_info.extend(keep_vi)

    if nhwc:
        model, _ = convert_u8io_to_nhwc(model, meta)
    else:
        meta["layout"] = "NCHW"

    onnx.checker.check_model(model)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_onnx))
    meta_path = out_onnx.with_suffix(".io_quant.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[stripped] {out_onnx.name} | layout={meta['layout']} | in={meta['input_quant']} | out={meta['output_quant']}")
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--nchw", action="store_true", help="Keep NCHW layout instead of converting u8io I/O to native NHWC")
    args = parser.parse_args()
    nhwc = not args.nchw
    for p in args.inputs:
        if p.stem.endswith("_u8io") and nhwc:
            model = onnx.load(str(p))
            meta_path = p.with_suffix(".io_quant.json")
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            model, changed = convert_u8io_to_nhwc(model, meta)
            onnx.save(model, str(p))
            if meta:
                meta_path.write_text(json.dumps(meta, indent=2) + "\n")
            print(f"[converted-u8io] {p.name} | layout={meta.get('layout', 'NHWC')} | changed={changed}")
        else:
            out = p.with_name(p.stem + "_u8io.onnx")
            strip_outer_qdq(p, out, nhwc=nhwc)


if __name__ == "__main__":
    main()
