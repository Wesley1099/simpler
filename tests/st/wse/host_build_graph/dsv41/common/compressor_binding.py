# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ordered K64 projection sites, producer bindings and disjoint per-role allocations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.callable_identity import CallableHandle, build_chip_callable_descriptor, compute_callable_hashid
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramOperand

from simpler_setup.kernel_compiler import KernelCompiler

from ..operators.hc_qa.kernels.orchestration.norm import NormPublication
from . import fixed_global_regions as storage
from . import host_binding
from .deployment import allocate_frames
from .orchestration.native_arguments import NativeBindings
from .tensor_transfer import Endpoint
from .topology import CORES, single_device_ids, physical_core_id, placement_override


def activation(source, worker, batch):
    if isinstance(source, tuple) and source and isinstance(source[0], SramOperand):
        if batch is None or len(source) != 80:
            raise ValueError("pending norm must belong to this SRAM batch")
        for v in source:
            if (
                v.address is None
                or not v.contiguous
                or tuple(v.tensor.shapes) != (8, 64)
                or v.tensor.dtype != DataType.BFLOAT16.value
            ):
                raise ValueError("requires eighty native BF16 [8,64] shards")
            batch.indirect_input(v)
        return tuple((Endpoint(v.address, 1024, v.child, v.core, v.device), 128) for v in source)
    if isinstance(source, dict):
        publication = source.get("publication")
        if not isinstance(publication, NormPublication):
            raise ValueError("resident activation requires an actual HC norm publication")
        return publication.inputs(worker, source)
    if np.asarray(source).shape != (8, 5120):
        raise ValueError("activation requires [8,5120]")
    return ()


def deployment_sites(worker, device_ids, placement, members):
    devices = single_device_ids(worker, device_ids)
    placement = placement_override(placement)
    sites, ranks = positions(members, placement)
    return devices, (worker.device_memory(),), sites, ranks, placement


def positions(members, rows):
    """Map logical owners directly to physical Cores and rank order."""
    if len(members) != 80 or len(set(members)) != 80 or any(type(i) is not int or not 0 <= i < 120 for i in members):
        raise ValueError("requires eighty distinct source logical owners")
    sites = tuple((0, physical_core_id(30 * (owner % 4) + owner // 4, rows)) for owner in members)
    return sites, tuple(tuple(range(i, i + 20)) for i in range(0, 80, 20))


def frames(worker, memories, devices, sites, ranks, sizes, batch, offset, activations):
    for memory, device in zip(memories, devices, strict=True):
        local = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=device)
        if local.identity != declared.identity or local.base != declared.base:
            raise ValueError("compressor physical Device differs from the selected Device")
    ranks = (tuple(range(len(sites))),)
    rows = tuple(tuple(sites[r][1] for r in row) for row in ranks)
    if batch is not None:
        requests = tuple(tuple(sizes[r] for r in row) for row in ranks)
        allocated, _ = allocate_frames(batch, memories, rows, requests)
    else:
        if type(offset) is not int or offset < 0 or offset % 64:
            raise ValueError("compressor arena offset must be nonnegative and 64-byte aligned")
        allocated = tuple(
            tuple(memories[c].get_base_addr(coreid=k) + offset for k in row) for c, row in enumerate(rows)
        )
    frames = [None] * 80
    for c, row in enumerate(ranks):
        for r, address in zip(row, allocated[c], strict=True):
            frames[r] = Endpoint(address, sizes[r], c, sites[r][1], devices[c])
    host_binding.validate(
        memories,
        devices,
        live=[(f"batch_{b}.hidden_{r}", e) for b, act in enumerate(activations) for r, (e, _) in enumerate(act)],
        writes=[(f"arena_{r}", e) for r, e in enumerate(frames)],
    )
    storage.preflight(worker, (storage.region("compressor arena", e.address, e.nbytes) for e in frames), disjoint=True)
    return tuple(frames)


def prefixes(batch, targets, devices, rows, batches):
    """One writable K prefix per ordered column shard and batch."""
    if batch is None or len(targets) != 8 * batches:
        raise ValueError("one K projection needs eight ordered prefixes per batch")
    seen = set()
    sites = []
    for v in targets:
        if (
            not isinstance(v, SramOperand)
            or v.child != 0
            or v.device != devices[0]
            or v.address is None
            or not v.contiguous
            or tuple(v.tensor.shapes) != (rows, 64)
            or v.tensor.dtype != DataType.BFLOAT16.value
            or v.nbytes != 128 * rows
            or v.base in seen
        ):
            raise ValueError("invalid or repeated K64 destination")
        seen.add(v.base)
        sites.append((v.child, v.core))
        batch.indirect_input(v)
    if len(set(sites[:8])) != 8 or any(site != sites[i % 8] for i, site in enumerate(sites)):
        raise ValueError("K prefixes must have eight distinct, stable physical owners")
    return tuple(sites[:8])


def _view(batch, endpoint):
    return batch.view(endpoint.tensor(), address=endpoint.address, child=endpoint.child, core=endpoint.core)


def direct_bindings(binding, placement, targets):
    operands = [_view(binding.batch, frame) for frame in binding.frames]
    sources = tuple(_view(binding.batch, endpoint) for parts in binding.source_bindings for endpoint, _ in parts)
    writers = tuple(
        dict.fromkeys(
            (*(physical_core_id(owner, placement) for owner in range(CORES)), *(target.core for target in targets))
        )
    )
    abi = NativeBindings(
        binding.worker,
        binding.device_ids,
        core_ids=writers,
        reader_core_ids=sorted({source.core for source in sources} - set(writers)),
    )
    abi.bind_operands(binding.batch, (*operands, *sources, *targets))
    return abi


def arguments(binding, frames, operands, targets, group, value, batches, prefixes, writers):
    """Build rank-ordered arguments, collapsing standalone calls to one Root."""
    result = []
    for ranks in binding.ranks:
        args = TaskArgs()
        for rank in ranks:
            args.add_tensor(frames[rank], TensorArgType.INOUT)
            for n in range(batches):
                args.add_tensor(operands[n, rank], TensorArgType.INPUT)
        prefix_mask = pool_mask = 0
        for block, rank in enumerate(ranks):
            if rank in prefixes:
                prefix_mask |= 1 << block
                args.add_tensor(targets[prefixes[rank]].tensor, TensorArgType.INOUT)
            if rank in writers:
                pool_mask |= 1 << block
        cores = tuple(binding.placement[rank][1] for rank in ranks)
        default = tuple(physical_core_id(30 * (rank % 4) + rank // 4) for rank in ranks)
        words = () if cores == default else host_binding.physical_core_words(cores)
        for word in (group, value, batches, ranks[0], prefix_mask, pool_mask, *words):
            args.add_scalar(word)
        result.append(args)
    if binding.cache is not None or any(binding.source_bindings) or targets:
        return tuple(result)
    root = TaskArgs()
    for segment in result:
        for index in range(segment.tensor_count()):
            root.add_tensor(segment.tensor(index), segment.tag(index), transfer=segment.transfer(index))
    root.add_scalar(group, value, batches)
    for word in host_binding.physical_core_words(binding.placement[rank][1] for ranks in binding.ranks for rank in ranks):
        root.add_scalar(word)
    return (root,)


def seal_direct(abi, binding):
    for index, arguments in enumerate(binding.arguments):
        name = f"segment{index}" if len(binding.arguments) > 1 else f"root{index}"
        abi.add(name, (arguments,))
    pool = TaskArgs()
    if binding.cache is not None:
        homes = binding.cache["pool"]["home_tensors"]
        abi.bind_home(binding.batch, homes, writer_children=(0,))
        pool.add_tensor(homes[0], TensorArgType.INOUT)
    abi.add("pool", (pool,))
    binding.metadata["abi"] = abi
    binding.metadata["root_args"] = abi.seal(binding.batch, reader_children=() if binding.cache is not None else None)


@dataclass(frozen=True)
class Program:
    orchestration: bytes
    children: tuple
    platform: str
    source: Path
    build_dir: Path | None
    def chip(self, batches):
        if batches not in (1, 2):
            raise ValueError("expected one or two compressor batches")
        chip = ChipCallable.build(
            signature=[D.INOUT, *([D.IN] * batches)] * 80 + [D.SCALAR] * 13,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=self.orchestration,
            children=self.children,
        )
        return chip

    def register(self, worker, *, batches=1):
        return worker.register(self.chip(batches))

    def register_device(self, binding, *, build_dir=None):
        abi, args = binding.metadata["abi"], binding.metadata["root_args"]
        if binding._direct_batches is not None:
            descriptor = build_chip_callable_descriptor(
                target=self.chip(binding._direct_batches), platform=self.platform, runtime="host_build_graph"
            )
            binding.metadata["callable_hash"] = compute_callable_hashid(descriptor)
            return self.register(binding.worker, batches=binding._direct_batches)
        abi.require_live(binding.batch, args)
        directory = build_dir or self.build_dir
        if directory is None:
            raise ValueError("compressed resident operands require a binding build directory")
        chip = abi.compile_callable(self.platform, self.source, directory, self.children)
        return binding.worker.register(chip)


def build_program(platform, source, build_dir, children):
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return Program(binary, tuple(children), platform, source, build_dir)


def _root_arguments(binding):
    """Return the single Root checked during preparation."""
    if len(binding.arguments) != 1:
        raise ValueError("standalone compressor requires one Root argument")
    return binding.arguments[0]


def select_standalone_abi(binding):
    if binding.cache is None and not any(binding.source_bindings):
        binding._direct_batches = binding.arguments[0].scalar(2)
        binding.metadata["direct_root_snapshot"] = storage.arguments(_root_arguments(binding))


def launch_direct(binding, entry, config, before_submit):
    abi, args = binding.metadata["abi"], binding.metadata["root_args"]
    abi.require_live(binding.batch, args)
    if (batches := binding._direct_batches) is not None:
        if (
            not isinstance(entry, CallableHandle)
            or entry.hashid != binding.metadata.get("callable_hash")
        ):
            raise ValueError("Chip callable does not match the standalone compressor and batch count")
        binding.worker._resolve_handle(entry, expected_namespace="LOCAL_CHIP")
        root = _root_arguments(binding)
        if storage.arguments(root) != binding.metadata.get("direct_root_snapshot"):
            raise ValueError("standalone compressor arguments changed after preparation")
    else:
        abi.require_callable(entry)
        root = args[0]
    return binding.batch.launch(entry, root, config, before_submit=before_submit)
