/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "layout.h"

namespace dsv41::sparse_attn {
inline constexpr unsigned Kernel = 134;
inline constexpr unsigned PagedTensors = 20 * sparse_attn_layout::PAGED_FIELDS + 1;
// Expand the paged input fields to the same eleven typed views as every K134 launch.
// The metadata word is initialized and local, so it also supplies all unused read-only slots.
inline void bind_paged_fields(
    orchestration::NativeArguments &bound, const ChipTaskArgs &root, unsigned first_tensor, uint64_t roles
) {
    using namespace sparse_attn_layout;
    constexpr auto input = TensorArgType::INPUT;
    const bool reuse = roles & REUSE, dynamic = roles & DYNAMIC_COUNTS;
    if (roles >> 42 || (dynamic && !reuse)) throw std::invalid_argument("invalid paged attention roles");
    for (unsigned local = 0; local < 20; ++local) {
        const unsigned slot = local * FIELDS, work = first_tensor + local * PAGED_FIELDS;
        const unsigned lane = local % 5, half = (local / 5) % 2, token = local / 10;
        const unsigned output = (roles >> (20 + 3 * (local / 5))) & 7;
        const bool active = (roles >> local) & 1;
        if (output >= 5 || (active && !lane)) throw std::invalid_argument("invalid attention lane");
        const bool primary = active && ((roles >> (32 + 4 * token + lane - 1)) & 1) == half;
        const auto end = lane == output ? WORKSPACE_BYTES : GATHERED_O;
        const bool variable = active && dynamic;
        const auto extra = end + SINK_BYTES + (variable ? 0 : MASK_BYTES);
        const auto size = root.tensor(work).ref().nbytes();
        const auto base = extra + (lane ? (primary ? PAIR_BYTES : 0) : 512);
        if (reuse && active) {
            const auto prefix = base + (variable ? 4 : 0);
            if (size <= prefix || size > prefix + 128 * 320 || (size - prefix) % 320)
                throw std::invalid_argument("invalid selected record extent");
        } else if (size < base || size > base + (lane ? 0 : 512) || (size - base) % 4) {
            throw std::invalid_argument("paged attention workspace differs from its role");
        }
        const auto unique = lane ? 0u : static_cast<uint32_t>((size - base) / 4);
        bound.tensor_ref(slot, root, work, TensorArgType::INOUT);
        bound.tensor_ref(slot + 1, root, work + 1, input);
        bound.tensor(slot + 2, root, work, end, DataType::FLOAT32, {32}, {1}, input);
        bound.tensor(slot + 3, root, work, unique ? base : 0, DataType::INT32, {unique ? unique : 1u}, {1}, input);
        bound.tensor_ref(slot + 4, root, work + 2, input);
        bound.tensor_ref(slot + 5, root, first_tensor + PagedTensors - 1, input);
        bound.tensor(slot + 6, root, variable && !primary ? work + 2 : work, 0, DataType::INT32, {1}, {1}, input);
        bound.tensor(slot + 7, root, work, lane ? 0 : extra, DataType::INT32, {lane ? 1u : 128u}, {1}, input);
        bound.tensor(
            slot + 8, root, work, primary ? extra : 0, DataType::UINT8, {primary ? PAIR_BYTES : 1u}, {1}, input
        );
        const auto count = variable ? size - 4 : (reuse && lane ? 40 : 0);
        bound.tensor(slot + 9, root, work, count, DataType::UINT32, {1}, {1}, input);
        bound.tensor_ref(slot + 10, root, work + 3, input);
    }
}

inline orchestration::Tasks deploy_direct(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &parts,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned Blocks = 80, Fields = sparse_attn_layout::FIELDS;
    const auto device = rt_wse_device_id();
    const unsigned group = parts[0]->scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid Attention Group ID");

    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<std::array<Tensor, Fields>> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    std::array<std::vector<wse::GroupEndpoint>, 8> pairs;
    constexpr unsigned FirstPair = 16;
    for (unsigned shard = 0; shard < 4; ++shard) {
        const auto &part = *parts[shard];
        const bool paged = part.tensor_count() == PagedTensors;
        const unsigned placement_start = paged ? 2 : 1;
        if ((!paged && part.tensor_count() != 20 * Fields) ||
            (part.scalar_count() != placement_start && part.scalar_count() != placement_start + 3) ||
            part.scalar<unsigned>(0) != group)
            throw std::invalid_argument("invalid direct Attention segment");
        orchestration::NativeArguments expanded(paged ? 20 * Fields : 0);
        const auto roles = paged ? part.scalar<uint64_t>(1) : 0;
        if (paged) bind_paged_fields(expanded, part, 0, roles);
        const auto &fields = paged ? expanded.value : part;
        for (unsigned local = 0; local < 20; ++local) {
            const unsigned index = 20 * shard + local, lane = local % 5;
            const unsigned owner = 30 * shard + 3 * (local / 10) + (local / 5) % 2 + 6 * lane;
            const auto core = physical_core_id(part, placement_start, local, owner);
            const unsigned token = index / 10;
            const bool active = roles & (1ull << local);
            if (active && (!lane || !(roles & (1ull << (local % 10 < 5 ? local + 5 : local - 5)))))
                throw std::invalid_argument("incomplete paged Attention pair");
            for (unsigned pe = 0; pe < 4; ++pe) {
                members.push_back({device, core, pe});
                if (active) pairs[token].push_back(members.back());
            }
            for (unsigned field = 0; field < Fields; ++field) {
                views[index][field] = fields.tensor(local * Fields + field).ref();
                views[index][field].manual_dep = true;
            }
            auto &block = blocks[index];
            block.add_inout(views[index][0]);
            for (unsigned field = 1; field < Fields; ++field)
                block.add_input(views[index][field]);
            block.add_scalar(lane, group | ((FirstPair + token) << 8));
            for (unsigned i = 0; i < 5; ++i) {
                const auto &peer = fields.tensor((5 * (local / 5) + i) * Fields).ref();
                block.add_scalar(peer.buffer.addr + peer.start_offset);
            }
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&block);
        }
    }
    return graph.call(
        *parts[0],
        [&](const ChipTaskArgs &) {
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(Blocks);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::define_group(group, members, true);
            for (unsigned token = 0; token < pairs.size(); ++token) {
                if (pairs[token].empty()) continue;
                orchestration::define_group(FirstPair + token, pairs[token], true);
                launch.group_ids.push_back(FirstPair + token);
            }
            orchestration::submit(sparse_attn::Kernel, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::sparse_attn
