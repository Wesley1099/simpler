# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the 64 head owners and their local packet and gathered output storage."""

from math import prod

from simpler.task_interface import DataType, get_element_size
from simpler.wse import SramOperand

from .....common.deployment import FrameInputs, allocate_frames
from .....common.fixed_global_regions import native_span
from .....common.tensor_transfer import Endpoint
from .....common.topology import CORES, physical_core_id
from . import layout as L


def _source(batch, value, shape, dtype, devices, windows):
    if isinstance(value, SramOperand):
        batch.indirect_input(value)
        view = value
    elif isinstance(value, Endpoint):
        if value.device_id != devices[value.child] or value.nbytes != prod(shape) * get_element_size(dtype):
            raise ValueError("WO input endpoint owner or length mismatch")
        view = batch.input(value.address.tensor(shape, dtype), child=value.child, core=value.core)
    else:
        start, size = native_span(value)
        for child, core, window in windows:
            if window.base <= start and start + size <= window.base + window.nbytes:
                view = batch.input(value, child=child, core=core)
                break
        else:
            raise ValueError("WO input requires resident SRAM")
    if tuple(view.tensor.shapes) != shape or view.tensor.dtype != dtype.value or not view.contiguous:
        raise ValueError(f"expected contiguous {dtype} {shape}")
    return view


def prepare(batch, *, device_ids, placement, sources, heads, replicas, coefficients):
    cores = tuple(physical_core_id(owner, placement) for owner in range(CORES))
    rows = tuple(cores[first : first + 30] for first in range(0, CORES, 30))
    memories = (batch.worker.device_memory(),)
    physical = tuple((0, core, memories[0].get_base_addr(coreid=core)) for core in cores)
    for child, core, window in physical:
        if memories[child].get_base_addr(coreid=core, deviceid=device_ids[child]).identity != window.identity:
            raise ValueError("physical Device differs from the Worker's selected Device")
    if len(sources) not in (0, 1, 16) or (not replicas and coefficients is None):
        raise ValueError("expected complete attention or 16 roots and at least one rotation source")
    shape = (16, 32, 512) if len(sources) == 1 else (32, 512)
    attention = tuple(_source(batch, v, shape, DataType.BFLOAT16, device_ids, physical) for v in sources)
    rotation = tuple(_source(batch, v, (8, 32, 2), DataType.FLOAT32, device_ids, physical) for v in replicas)
    local = {}
    for view in rotation:
        existing = local.setdefault((view.child, view.core), view)
        if existing.base != view.base or existing.tensor.buffer != view.tensor.buffer:
            raise ValueError("conflicting rotation replicas on one Core")
    active = tuple(row[:16] for row in rows)
    sizes = tuple(
        tuple(L.ARENA + (2048 if coefficients is not None and ((0), core) not in local else 0) for core in row)
        for shard, row in enumerate(active)
    )
    flat, cleanup = allocate_frames(
        batch, memories, (tuple(k for row in active for k in row),), (tuple(n for row in sizes for n in row),)
    )
    windows = tuple(flat[0][i : i + 16] for i in range(0, 64, 16))
    initial = FrameInputs(batch)
    placement = tuple(
        (child, row[block]) for start in (0, 8) for child, row in enumerate(rows) for block in range(start, start + 8)
    ) + tuple((child, row[block]) for block in range(16, 30) for child, row in enumerate(rows))
    tables = [[] for _ in rows]
    remote = [0] * 4
    outputs = dict(codes=[], scales=[])
    operands = dict(codes=[], scales=[])
    for rank, (shard, core) in enumerate(placement[:64]):
        child = 0
        block = len(tables[shard])
        address = windows[shard][block]
        owner = dict(child=child, core=core)
        if heads is not None:
            view = batch.view(address.tensor((8, 512), DataType.BFLOAT16), address=address, **owner)
            initial.write(view, heads[rank])
        start = L.PACKET if heads is not None else L.HEADS
        runtime = address + start
        batch.workspace(batch.view(runtime.tensor((L.ARENA - start,), DataType.UINT8), address=runtime, **owner))
        table = local.get((child, core))
        if table is None and coefficients is not None:
            target = address + L.ARENA
            table = batch.view(target.tensor((8, 32, 2), DataType.FLOAT32), address=target, **owner)
            initial.write(table, coefficients)
        if table is None:
            table = rotation[rank % len(rotation)]
            remote[shard] |= 1 << block
        tables[shard].append(table)
        for name, offset, size in (("codes", L.CODES, 32768), ("scales", L.SCALES, 1024)):
            target = address + offset
            operands[name].append(batch.view(target.tensor((8, size // 8), DataType.UINT8), address=target, **owner))
            outputs[name].append(Endpoint(address + offset, size, child, core, device_ids[child]))
    initial.retain(cleanup)
    return dict(
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        device_ids=device_ids,
        cores=rows,
        placement=(tuple((0, core) for _, core in placement)),
        windows=windows,
        attention=attention,
        rotation=tables,
        remote=remote,
        operands={name: tuple(values) for name, values in operands.items()},
        outputs={name: tuple(values) for name, values in outputs.items()},
    )
