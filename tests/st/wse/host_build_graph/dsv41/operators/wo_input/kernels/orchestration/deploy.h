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
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <array>
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::wo_input {
#include "layout.h"
template <class Physical>
inline void append(
    const ChipTaskArgs &args, unsigned segment, unsigned collect, unsigned attention_count, unsigned remote_rotation,
    unsigned first, unsigned tensor_base, unsigned attention_base, Physical physical, CoreTaskArgs *blocks,
    std::array<Tensor, 18> *views, WseLaunchSpec &launch
) {
    constexpr unsigned count = 16;
    for (unsigned block = 0; block < count; ++block) {
        const unsigned rank = (block / 8) * 32 + segment * 8 + block % 8;
        const unsigned index = first + block;
        auto &v = views[index];
        v[0] = args.tensor(tensor_base + block).ref();
        v[1] = args.tensor(tensor_base + 16 + block).ref();
        for (unsigned source = 0; source < 8; ++source) {
            const unsigned root = 2 * source + rank / 32;
            if (attention_count) {
                auto root_view = args.tensor(attention_base + (attention_count == 1 ? 0 : root)).ref();
                if (attention_count == 1) {
                    const uint32_t shape[] = {32, 512};
                    root_view = root_view.slice(0, root, root + 1).reshape(shape, 2, true);
                }
                v[2 + source] = root_view.slice(0, rank % 32, rank % 32 + 1, 1, true);
            } else {
                const uint32_t shape[] = {1, 512};
                const auto row = v[0].buffer.addr + v[0].start_offset + layout::HEADS + 1024 * source;
                v[2 + source] = simpler::hbg::make_tensor_external(
                    reinterpret_cast<void *>(row), shape, 2, DataType::BFLOAT16, true, v[0].version, v[0].address_space
                );
                v[2 + source].owner_task_id = v[0].owner_task_id;
            }
            const unsigned peer = (block / 8) * 8 + source;
            v[10 + source] = args.tensor(tensor_base + peer).ref().slice(0, layout::PACKET, layout::CODES, 1, true);
        }
        for (auto &view : v)
            view.manual_dep = true;
        blocks[index].add_inout(v[0]);
        for (unsigned field = 1; field < v.size(); ++field)
            blocks[index].add_input(v[field]);
        blocks[index].add_scalar(collect);
        blocks[index].add_scalar(((remote_rotation >> block) & 1) | (attention_count ? 2 : 0));
        launch.placement.emplace_back(physical(block));
        launch.block_args.push_back(&blocks[index]);
    }
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root,
    const orchestration::Tasks &incoming = {}
) {
    const auto device = rt_wse_device_id();
    if (root.tensor_count() < 128 || (root.scalar_count() != 6 && root.scalar_count() != 14))
        throw std::invalid_argument("invalid WO input root arguments");
    const unsigned attention = root.scalar<unsigned>(1);
    if (root.tensor_count() != 128 + attention || (attention != 0 && attention != 1 && attention != 16))
        throw std::invalid_argument("invalid WO input attention arguments");
    const unsigned group = root.scalar<unsigned>(0);
    constexpr unsigned LocalPackets = 1u << 16;
    const bool explicit_placement = root.scalar_count() == 14;
    const bool local_packets = root.scalar<unsigned>(2) & LocalPackets;
    std::array<std::vector<wse::GroupEndpoint>, 4> members;
    std::vector<CoreTaskArgs> blocks(64);
    std::vector<std::array<Tensor, 18>> views(64);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (group + (local_packets ? 3 : 0) >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid WO packet Group IDs");
    for (unsigned i = 0; i < (local_packets ? 4u : 1u); ++i)
        launch.group_ids.push_back(group + i);
    for (unsigned shard = 0; shard < 4; ++shard) {
        const unsigned scalar_base = 2 + shard;
        const unsigned transfers = root.scalar<unsigned>(scalar_base);
        const unsigned remote = transfers & 0xffff;
        if (group >= WSE_GROUP_COUNT || transfers >> 17 || bool(transfers & LocalPackets) != local_packets ||
            (local_packets && (attention != 16 || remote)))
            throw std::invalid_argument("invalid direct WO input arguments");
        auto physical = [&](unsigned block) {
            return physical_core_id(root, explicit_placement ? 6 + shard * 2 : root.scalar_count(), block,
                                    30 * shard + block);
        };
        const unsigned cohort = local_packets ? shard : 0;
        for (unsigned block = 0; block < 16; ++block)
            for (unsigned pe = 0; pe < 4; ++pe)
                members[cohort].push_back({device, physical(block), pe});
        wo_input::append(
            root, shard, group + cohort, attention, remote, shard * 16, shard * 32, 128, physical, blocks.data(),
            views.data(), launch
        );
    }
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            for (unsigned i = 0; i < launch.group_ids.size(); ++i)
                orchestration::define_group(launch.group_ids[i], members[i], true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(64);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(26, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::wo_input
