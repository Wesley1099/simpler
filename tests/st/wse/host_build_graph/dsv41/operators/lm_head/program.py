# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation and registration interface."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common.host_binding import encode_bf16, preparation
from ...common.orchestration.native_arguments import NativeBindings
from ...common.topology import CORES, direct_device_ids, physical_core_id, placement_override
from .kernels.orchestration import deploy


class Compiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
        ]


@dataclass
class Program:
    platform: str
    source: Path
    build_dir: Path
    children: tuple

    def register_device(self, binding, build_dir=None):
        chip = binding.abi.compile_callable(self.platform, self.source, build_dir or self.build_dir, self.children)
        return binding.batch.worker.register(chip)


@dataclass(frozen=True)
class Binding:
    batch: object
    arguments: tuple
    fields: dict
    placement: tuple
    images: tuple
    original: tuple
    abi: NativeBindings | None = None
    root_args: tuple | None = None
    widths = deploy.WIDTHS

    def launch(self, handles, config):
        worker = self.batch.worker
        for image in self.images:
            image.require(worker, 0)
        if tuple(storage.arguments(args) for args in self.arguments) != self.original:
            raise ValueError("LM operands changed after preparation")

        self.abi.require_live(self.batch, self.root_args)
        self.abi.require_callable(handles)
        return self.batch.launch(handles, self.root_args[0], config)


def prepare(worker, inputs, *, device_ids=None, placement=None):
    device_ids = direct_device_ids(worker, device_ids)
    placement = placement_override(placement)
    memories, sites = deploy.positions(worker, device_ids, placement)
    source = deploy.weight_source(worker, inputs, sites)
    if np.asarray(inputs["x"]).shape != (8, deploy.HIDDEN):
        raise ValueError("expected X[8,5120]")
    x = encode_bf16(inputs["x"])
    payloads = ()
    if source is None:
        weight = np.asarray(inputs["w"])
        if weight.shape != (deploy.VOCAB, deploy.HIDDEN):
            raise ValueError("expected BF16 [vocab,hidden] weight")
        boundaries = deploy.BOUNDARIES
        payloads = (encode_bf16(weight[a:b]) for a, b in zip(boundaries[:-1], boundaries[1:], strict=True))
    with ExitStack() as pending:
        if source is not None:
            # An initialized but unlaunched batch cannot be replaced implicitly.
            # Retire its temporary frame while transferring just the W allocation.
            weights = source["cleanup"].pop_all()
            try:
                source["batch"].close()
            except BaseException:
                source["cleanup"].callback(weights.close)
                raise
            source["cleanup"] = weights
            pending.callback(weights.close)
        with preparation(worker, None, source) as batch:
            pending.pop_all()
            fields, arguments, images = deploy.prepare(batch, memories, sites, x, payloads, source)
            original = tuple(storage.arguments(args) for args in arguments)
            abi = root_args = None
            core_ids = tuple(physical_core_id(owner, placement) for owner in range(CORES))
            abi = NativeBindings(worker, device_ids, core_ids=core_ids)
            for shard, args in enumerate(arguments):
                abi.add(f"panel{shard}", (args,))
            root_args = abi.seal(batch)
    return Binding(batch, arguments, fields, sites, images, original, abi, root_args)


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = Compiler(platform)
    binaries = []
    binaries.append(
        CoreCallable.build(
            signature=[D.IN, D.INOUT, D.IN, D.IN] + [D.SCALAR] * 2,
            binary=compiler.compile_incore(
                str(root / "incore/kernel.cpp"),
                core_type="",
                build_dir=str(build_dir),
                pto_isa_root=pto_isa_root,
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            ),
        )
    )
    return Program(platform, root / "orchestration/orchestration.cpp", Path(build_dir), tuple(CHILDREN(binaries)))


def CHILDREN(cores):
    return [(2, cores[0])]


__all__ = ["prepare", "build"]
