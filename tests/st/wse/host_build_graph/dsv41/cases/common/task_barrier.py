# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check actual DSv4.1 producer and consumer boundaries in native WSE recordings."""

import json
import os
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files

from ...operators.retrieval.kernels.orchestration import layout as scan_layout
from .graph_dependencies import assert_front_branch_independence


def _members(devices, cores):
    return {(device, core, pe) for device in devices for core in cores for pe in range(4)}


def _bounds(records):
    return min(start["monotonic_ns"] for start, _ in records), max(end["monotonic_ns"] for _, end in records)


def _ordered(stages):
    previous = None
    for name, (begin, end) in stages:
        if previous is not None:
            assert previous[1] <= begin, f"{name} began before all {previous[0]} PEs returned"
        previous = name, end


def check_projection(path, devices, *, binding, entry):
    from .indexer_checks import inspect_projection  # noqa: PLC0415

    return inspect_projection(path, devices, binding, entry)


def _host_orders(binding, layer, combine):
    """Return the planned physical Core of every Block in submission order."""
    stages = binding.stages
    front = stages["front"]
    dense = front["hc"]["cores"]
    kv = front["qkv"]["kv_cores"]
    cache = front["cache"]
    qa = front["qa"]
    orders = {
        201: tuple(chain.from_iterable(dense)),
        229: tuple(chain.from_iterable(hc + local_kv for hc, local_kv in zip(dense, kv, strict=True))),
        18: tuple(chain.from_iterable(kv)),
        20: tuple(chain.from_iterable(cache["cores"])),
        1: tuple(chain.from_iterable(dense)),
        14: tuple(core for _, core in qa.sites()),
        226: tuple(chain.from_iterable(front["qr_cores"])),
        17: tuple(chain.from_iterable(front["qkv"]["query_cores"])),
        216: front["physical_cores"],
        221: front["physical_cores"],
        134: tuple(chain.from_iterable(stages["attention"]["cores"])),
        26: tuple(chain.from_iterable(row[:16] for row in stages["wo_input"]["cores"])),
        101: tuple(chain.from_iterable(stages["wo_projection"]["cores"])),
        234: tuple(stages["hc_ffn"]["placement"][r][1] for row in stages["hc_ffn"]["ranks"] for r in row),
        238: tuple(stages["gate"]["owners"]),
        244: tuple(stages["ffn"]["owners"]),
    }
    if "engram0" in binding.bindings.records:
        orders[104] = tuple(row[local] for local in range(20) for row in dense)
    if layer in (2, 14, 20, 24):
        producer = binding.scan_producer if layer in (2, 14) else binding.indexed
        index = producer.index
        scan = stages["retrieval"] if layer in (2, 14) else producer.scan
        orders[131] = tuple(core for _, core in index.delivery.placement)
        orders["qb"] = tuple(payload.core for payload, _ in index.projection.inputs)
        posts = index.scan_inputs["scan_q"]
        orders["post"] = tuple(posts[key].core for key in sorted(posts))
        orders[138] = tuple(scan.frames[key].site[1] for key in sorted(scan.frames))
    if layer in (2, 14, 20):
        compressor = stages["compressor"] if layer in (2, 14) else binding.indexed.cache.compressor
        key = stages["key"] if layer in (2, 14) else binding.indexed.cache.key
        orders[60 if layer == 20 else 61] = tuple(
            compressor.placement[rank][1] for row in compressor.ranks for rank in row
        )
        orders[132] = tuple(key.cores)
    if combine:
        orders[136] = tuple(ep.core for ep in binding.outputs["x"])
    return orders


def _layer_groups(binding, orders):
    """Layer 2 Group memberships and rendezvous counts from the prepared roles."""
    stages, devices = binding.stages, binding.device_ids
    front = stages["front"]
    groups = {}

    def add(kernel, group, rounds, cores=None):
        if rounds:
            cores = orders[kernel] if cores is None else cores
            groups[kernel, group] = (_members(devices, cores), rounds)

    def scalar(name, i=0):
        return binding.bindings.records[name][0]["scalars"][i]

    hc, die, kv = front["group_ids"]
    add(201, hc, 3 + 2 * bool(front["hc"]["mask"]))
    add(1, hc, 3)
    add(229, die, 2)
    add(18, kv, 3)
    add(61, 3, 4)
    add(132, 0, 5)
    add(131, 3, 3)
    add(226, hc, 2)
    add(216, die, 2)
    add(221, die, 2)
    add(138, 24, 2)
    scan = stages["retrieval"]
    attention = stages["attention"]
    for token in range(8):
        flags = scan.frames[token, 0].flags
        rounds = 2 * bool(flags & scan_layout.GATHER) + 2 * bool(flags & scan_layout.RETURN)
        add(138, 8 + token, rounds, orders[138][15 * token : 15 * (token + 1)])
        roles = attention["plans"].roles[token // 2]
        paired = [orders[134][token * 10 + lane] for lane in range(10) if roles & (1 << (10 * (token % 2) + lane))]
        if paired:
            add(134, 16 + token, 2, paired)
    add(134, 2, 20)
    packet_group = scalar("wo_input0")
    if scalar("wo_input0", 2) & (1 << 16):
        for panel in range(4):
            add(26, packet_group + panel, 3, orders[26][16 * panel : 16 * (panel + 1)])
    else:
        add(26, packet_group, 3)
    add(101, scalar("wo0"), 2 + 2 * stages["wo_projection"]["exchange"])
    add(234, scalar("hc_ffn0"), 9)
    gate = stages["gate"]
    add(238, scalar("gate0") & 255, 7, tuple(gate["owners"][rank] for rank in gate["scores"]))
    add(238, scalar("gate0") >> 8, 5)
    add(244, scalar("ffn0"), 5 + stages["ffn"]["keep_down_shards"])
    if 104 in orders:
        add(104, scalar("engram0"), 4)
    if 136 in orders:
        add(136, scalar("combine0"), 2)
    return groups


def _paged_graph(layer, folder, expected):
    """Resolve real task IDs, including both K130 submissions, from each physical dispatch."""
    doc = json.loads((folder / "deps.json").read_bytes())
    assert_front_branch_independence(folder / "deps.json")
    edges = {(str(e["pred"]), str(e["succ"])) for e in doc["edges"] if e["source"] == "explicit"}
    ids, projected = {}, []
    orders = defaultdict(dict)
    calendar = json.loads((folder / "calendar.json").read_bytes())
    for core, row in enumerate(calendar["cores"]):
        for job in row:
            task = orders[str(job["task"])]
            assert job["block"] not in task
            task[job["block"]] = core
    for task in doc["tasks"]:
        (k,) = (k for k in task["kernel_ids"] if k >= 0)
        tid = str(task["task_id"])
        if k == 130:
            projected.append(tid)
        else:
            k = 17 if k == 137 else k
            assert k not in ids
            ids[k] = tid
    required = [
        (201, 229),
        (229, 1),
        (1, 14),
        (14, 226),
        (226, 17),
        (17, 216),
        (229, 18),
        (18, 20),
        (20, 221),
        (216, 134),
        (221, 134),
        (134, 26),
        (26, 101),
        (101, 234),
        (234, 238),
        (238, 244),
    ]
    if layer in (2, 14, 20, 24):
        assert len(projected) == 2
        (ids["qb"],) = (t for t in projected if (t, ids[216]) in edges)
        (ids["post"],) = (t for t in projected if (ids[216], t) in edges)
        required.extend([(201, 131), (226, "qb"), (131, 216), ("qb", 216), ("post", 138), (138, 134)])
    if layer == 20:
        required.extend([(201, 60)])
        required.extend([(60, 132), (132, 138)])
    if layer in (2, 14):
        required.extend([(201, 61), (61, 132), (132, 138)])
    if 104 in expected:
        required.append((104, 201))
    if 136 in expected:
        required.append((244, 136))
    assert set(ids) == expected.keys(), (set(ids), expected.keys())
    assert set(ids.values()) == set(orders) and len(ids) == len(doc["tasks"])
    for a, b in required:
        assert (ids[a], ids[b]) in edges, (a, b)
    for kernel, tid in ids.items():
        row = orders[tid]
        placement = expected[kernel]
        assert row == dict(enumerate(placement)), (kernel, row, placement)
    assert {str(task["task_id"]): task["block_num"] for task in doc["tasks"]} == {
        tid: len(expected[kernel]) for kernel, tid in ids.items()
    }
    return {tid: (kernel, expected[kernel]) for kernel, tid in ids.items()}


def _check_dispatch(binding, layer, path, expected):
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
    if not folders and (path / "calendar.json").is_file():
        folders = [path]
    (folder,) = folders
    (device,) = binding.device_ids
    tasks = _paged_graph(layer, folder, expected)
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return None
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1 and kernels and rounds, issues
    actual = Counter()
    records = defaultdict(list)
    for begin, end in kernels.values():
        assert begin["device_id"] == device
        task, cores = tasks[str(begin["task_id"])]
        assert cores[begin["block_idx"]] == begin["core_id"]
        assert endpoint(begin) == endpoint(end)
        actual[task, begin["core_id"], begin["pe_id"]] += 1
        records[task].append((begin, end))
    assert actual == Counter((task, core, pe) for task, cores in tasks.values() for core in cores for pe in range(4))
    groups = _layer_groups(binding, expected) if layer in (2, 14) else None
    epochs = defaultdict(set)
    for barrier in rounds:
        assert barrier["complete"]
        arrivals = barrier["arrivals"]
        labels = {tasks[str(event["task_id"])][0] for event in arrivals.values()}
        assert len(labels) == 1
        if groups is not None and arrivals[0]["kind"] == "group":
            sample = arrivals[0]
            label = labels.pop(), sample["group_id"]
            assert label in groups, label
            assert {endpoint(event) for event in arrivals.values()} == groups[label][0], label
            assert sample["epoch"] not in epochs[label]
            epochs[label].add(sample["epoch"])
            for rank, arrival in arrivals.items():
                release = barrier["releases"][rank]
                assert endpoint(arrival) == endpoint(release) and arrival["task_id"] == release["task_id"]
    if groups is not None:
        assert epochs.keys() == groups.keys(), (epochs.keys(), groups.keys())
        for label, found in epochs.items():
            assert len(found) == groups[label][1] == max(found) - min(found) + 1, (label, found)
    if 138 in records:
        _ordered([(task, _bounds(records[task])) for task in (138, 134, 26)])
    return _bounds(kernels.values())


def check_layer(binding, layer, *, combine=False, replay=None):
    sync = os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
    if sync:
        assert binding.capture_prefix, "sync capture requires a layer trace prefix"
    if binding.capture_prefix:
        assert len(binding.runs) == (2 if replay is not None else 1)
        expected = _host_orders(binding, layer, combine)
        path = Path(binding.capture_prefix + "-layer")
        original = _check_dispatch(binding, layer, path, expected)
        if replay is not None:
            later = _check_dispatch(binding, layer, replay, expected)
            if original is not None:
                _ordered(((path, original), (replay, later)))
    if combine:
        x, pre_mix = (binding.outputs[name] for name in ("x", "pre_mix"))
        assert len({ep.core for ep in x}) == len(x) == len(pre_mix) == 80
        assert [(ep.child, ep.core) for ep in x] == [(ep.child, ep.core) for ep in pre_mix]
    return sync
