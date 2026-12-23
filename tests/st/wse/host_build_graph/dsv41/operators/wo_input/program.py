# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, Tensor, TensorArgType
from simpler.wse import SramOperand

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import encode_bf16, physical_core_words, preparation
from ...common.rotation import RotationReplica
from ...common.tensor_transfer import Endpoint
from ...common.topology import single_device_ids, physical_core_id, placement_override
from .kernels.orchestration import deploy as binder
from .kernels.orchestration import layout as L


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    """Compile the shared arithmetic with the complete-source entry ABI."""
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 17 + [D.SCALAR] * 2,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def _encode(value, name):
    if isinstance(value, dict):
        value = value["endpoints"]
    if isinstance(value, (Tensor, SramOperand, Endpoint)):
        return (value,)
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], (Tensor, SramOperand, Endpoint)):
        return tuple(value)
    data = value if isinstance(value, np.ndarray) else getattr(value, "data", value)
    if name == "attention":
        return np.asarray(data).reshape(8, 64, 512)
    return np.asarray(data, dtype="<f4").reshape(8, 32, 2).tobytes()


def prepare(worker, inputs, *, device_ids=None, placement=None, batch=None, group_id=0):
    """Bind resident sources or encode the Host fields directly for their consumers."""
    device_ids = single_device_ids(worker, device_ids)
    placement = placement_override(placement)
    attention = _encode(inputs["attention"], "attention")
    rotation = inputs["rotation"]
    with preparation(worker, batch) as active:
        if isinstance(rotation, dict) and "host" in rotation:
            coefficients = _encode(rotation["host"], "rotation")
            replicas = rotation["endpoints"]
            if not all(isinstance(value, RotationReplica) for value in replicas):
                raise ValueError("static rotation replicas require producer provenance")
            replicas = tuple(value.source(active, coefficients) for value in replicas)
        else:
            value = _encode(rotation, "rotation")
            coefficients = value if isinstance(value, bytes) else None
            replicas = value if isinstance(value, tuple) else ()
        binding = binder.prepare(
            active,
            device_ids=tuple(device_ids),
            placement=placement,
            sources=attention if isinstance(attention, tuple) else (),
            heads=None if isinstance(attention, tuple) else tuple(encode_bf16(attention[:, r]) for r in range(64)),
            replicas=replicas,
            coefficients=coefficients,
        )
        binding["group_id"] = group_id
        return binding


def arguments(binding, *, group_id, local_packets=False, explicit_placement=False):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO input requires its actual 64-owner Group ID")
    if type(local_packets) is not bool or (
        local_packets and (len(binding["attention"]) != 16 or any(binding["remote"]))
    ):
        raise ValueError("local WO packet groups require synchronized attention roots and local rotation")
    result = []
    for child, row in enumerate(binding["windows"]):
        args = TaskArgs()
        for address in row:
            args.add_tensor(address.tensor((L.ARENA,), DataType.UINT8), TensorArgType.INOUT)
        for source in (*binding["rotation"][child], *binding["attention"]):
            args.add_tensor(source.tensor, TensorArgType.INPUT)
        transfers = binding["remote"][child] | (int(local_packets) << 16)
        baseline = tuple(physical_core_id(30 * child + i) for i in range(16))
        cores = tuple(binding["cores"][child][:16])
        words = physical_core_words(cores) if explicit_placement or cores != baseline else ()
        for value in (group_id, len(binding["attention"]), transfers, *words):
            args.add_scalar(value)
        result.append(args)
    return result


def build(platform="wsesim", *, build_dir, pto_isa_root=None, attention_count=0):
    if attention_count not in (0, 1, 16):
        raise ValueError("WO input requires local heads, a complete source or 16 roots")
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        signature=[D.INOUT] * 64 + [D.IN] * (64 + attention_count) + [D.SCALAR] * 14,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=[(26, build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root))],
    )


def output_bindings(worker, binding):
    if worker is not binding["worker"]:
        raise ValueError("WO input belongs to another Worker")
    return binding["outputs"]


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, operands=binding["operands"][name], completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }


def launch_device(worker, handle, binding, config=None):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    root = TaskArgs()
    for row in binding["windows"]:
        for address in row:
            root.add_tensor(address.tensor((L.ARENA,), DataType.UINT8), TensorArgType.INOUT)
    for row in binding["rotation"]:
        for tensor in row:
            root.add_tensor(tensor.tensor, TensorArgType.INPUT)
    for tensor in binding["attention"]:
        root.add_tensor(tensor.tensor, TensorArgType.INPUT)
    root.add_scalar(binding["group_id"])
    root.add_scalar(len(binding["attention"]))
    for remote in binding["remote"]:
        root.add_scalar(remote | (int(binding.get("local_packets", False)) << 16))
    for cores in binding["cores"]:
        for word in physical_core_words(cores[:16]):
            root.add_scalar(word)
    return binding["batch"].launch(handle, root, config)
