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
from simpler.task_interface import CoreCallable, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import physical_core_words, preparation
from ...common.orchestration.native_arguments import NativeBindings
from ...common.tensor_transfer import Endpoint
from ...common.topology import CORES, direct_device_ids, physical_core_id, placement_override
from ..wo_input import program as input_program
from .kernels.orchestration import deploy as N


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 7 + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def prepare(worker, inputs, *, device_ids=None, placement=None, pending=None, batch=None, group_id=0):
    """Pack NZ weights by projection rank and join the producer's SRAM plan."""
    device_ids = direct_device_ids(worker, device_ids)
    placement = placement_override(placement)
    raw = {name: np.asarray(inputs[name], dtype="u1") for name in ("wa", "sa", "wb", "sb")}
    weights = dict(
        wa=raw["wa"].reshape(64, 4, 4096, 32).transpose(0, 2, 1, 3),
        sa=raw["sa"].transpose(0, 2, 1, 3).reshape(64, 128, 128),
        wb=raw["wb"].transpose(1, 0, 2).reshape(64, 128, 5120),
        sb=raw["sb"].reshape(64, 2, 5120, 2).transpose(0, 2, 1, 3),
    )
    sources = activations = None
    if pending is not None:
        if pending["worker"] is not worker or tuple(device_ids) != pending["device_ids"]:
            raise ValueError("WO producer mapping mismatch")
        sources = (
            input_program.resident_outputs(pending)
            if pending["batch"] is batch
            else {
                name: dict(endpoints=values) for name, values in input_program.output_bindings(worker, pending).items()
            }
        )
    elif isinstance(inputs["codes"], dict):
        sources = inputs
    elif isinstance(inputs["codes"], (list, tuple)) and isinstance(inputs["codes"][0], Endpoint):
        sources = {name: dict(endpoints=inputs[name]) for name in ("codes", "scales")}
    else:
        activations = tuple(
            np.asarray(inputs[name], dtype="u1").reshape(8, 8, width).transpose(1, 0, 2)
            for name, width in (("codes", 4096), ("scales", 128))
        )
    with preparation(worker, batch, pending) as active:
        binding = N.prepare(active, weights, activations, device_ids=device_ids, placement=placement, sources=sources)
        if batch is None:
            physical = tuple(physical_core_id(owner, placement) for owner in range(CORES))
            source_cores = (
                ()
                if sources is None
                else (endpoint.core for name in ("codes", "scales") for endpoint in sources[name]["endpoints"])
            )
            abi = NativeBindings(worker, device_ids, core_ids=tuple(dict.fromkeys((*physical, *source_cores))))
            for shard, args in enumerate(arguments(binding, group_id=group_id)):
                abi.add(f"panel{shard}", (args,))
            binding["bindings"], binding["root_args"] = abi, abi.seal(active)
        return binding


def _panel_scalars(args, binding, child, ranks, mask, group_id, *, direct):
    args.add_scalar(group_id)
    args.add_scalar((mask << 1) | int(binding["exchange"]))
    for word in physical_core_words(ranks):
        args.add_scalar(word)
    cores = binding["cores"][child]
    baseline = tuple(physical_core_id(30 * child + i) for i in range(20))
    if cores != baseline:
        for word in physical_core_words(cores):
            args.add_scalar(word)


def arguments(binding, *, group_id):
    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("WO projection requires its 80-owner Group ID")
    if len(binding["projections"]) != 80 or sorted(r for r in binding["projections"] if r is not None) != list(
        range(64)
    ):
        raise ValueError("WO requires each ordered projection shard exactly once")
    result = []
    direct = binding["worker"].level == 2
    for child in range(4):
        args = TaskArgs()
        for tensor in binding["arenas"][child::4]:
            args.add_tensor(tensor, TensorArgType.INOUT)
        for tensor in binding["tables"][child::4]:
            args.add_tensor(tensor, TensorArgType.INPUT)
        mask, ranks = 0, []
        for block, (rank, fields) in enumerate(
            zip(binding["projections"][child::4], binding["operands"][child::4], strict=True)
        ):
            if (rank is None) != (fields is None):
                raise ValueError("WO projection and operand roles differ")
            if rank is None:
                continue
            mask |= 1 << block
            ranks.append(rank)
            for tensor in fields:
                args.add_tensor(tensor, TensorArgType.INPUT)
        if mask >> 20:
            raise ValueError("WO requires sixteen projection Blocks per Device")
        _panel_scalars(args, binding, child, ranks, mask, group_id, direct=direct)
        result.append(args)
    return result


def build(binding, *, build_dir, pto_isa_root=None):
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    return binding["bindings"].compile_callable(
        "wsesim", source, build_dir, [(101, build_core(build_dir=build_dir, pto_isa_root=pto_isa_root))]
    )


def launch(worker, handle, binding, config=None):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    abi, batch, args = binding["bindings"], binding["batch"], binding["root_args"]
    abi.require_live(batch, args)
    abi.require_callable(handle)
    return batch.launch(handle, args[0], config)


def output_bindings(worker, binding):
    if worker is not binding["worker"]:
        raise ValueError("WO outputs belong to another Worker")
    return {
        "attention_out": tuple(Endpoint(v.address, v.nbytes, v.child, v.core, v.device) for v in binding["outputs"])
    }


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, operands=tuple(binding["outputs"]), completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }
