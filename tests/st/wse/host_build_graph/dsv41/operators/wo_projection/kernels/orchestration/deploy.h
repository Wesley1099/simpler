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
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include <array>

namespace dsv41::wo_projection {
#include "layout.h"
inline constexpr unsigned Tensors = 40 + 16 * 6;
template <class Physical, class Assignment>
inline void append(
    const ChipTaskArgs &args, unsigned child, unsigned id, uint64_t roles, unsigned first, Physical physical,
    Assignment assignment, CoreTaskArgs *blocks, std::array<Tensor, 7> *inputs, Tensor *arenas, WseLaunchSpec &launch
) {
    const unsigned mask = roles >> 1;
    unsigned selected = 0;
    uint64_t shards = 0;
    for (unsigned block = 0; block < 20; ++block) {
        const unsigned i = first + block;
        arenas[i] = args.tensor(block).ref();
        arenas[i].manual_dep = true;
        const unsigned rank = 4 * block + child;
        auto &view = inputs[i];
        view[0] = args.tensor(20 + block).ref();
        unsigned projection = 64;
        if (mask & (1u << block)) {
            projection = assignment(selected);
            if (shards & (1ull << projection)) throw std::invalid_argument("duplicate WO projection shard");
            shards |= 1ull << projection;
            for (unsigned field = 0; field < 6; ++field)
                view[field + 1] = args.tensor(40 + selected * 6 + field).ref();
            ++selected;
        }
        const auto size = arenas[i].nbytes();
        if (projection == 64 ?
                size != layout::PARTIAL :
                size != layout::SCRATCH && (!(roles & 1) || size != layout::SCRATCH + layout::ACTIVATION))
            throw std::invalid_argument("WO frame differs from projection role");
        blocks[i].add_inout(arenas[i]);
        for (unsigned field = 0; field < view.size(); ++field) {
            auto &source = view[projection < 64 ? field : 0];
            source.manual_dep = true;
            blocks[i].add_input(source);
        }
        blocks[i].add_scalar(rank, projection, id, static_cast<unsigned>(roles & 1));
        launch.placement.emplace_back(physical(child, block));
        launch.block_args.push_back(&blocks[i]);
    }
}

inline orchestration::Tasks deploy_direct(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &panels,
    const orchestration::Tasks &incoming = {}
) {
    const auto device = rt_wse_device_id();
    const unsigned group = panels[0]->scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid WO Group ID");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(80);
    std::vector<std::array<Tensor, 7>> views(80);
    std::vector<Tensor> arenas(80);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned shard = 0; shard < panels.size(); ++shard) {
        const auto &args = *panels[shard];
        const auto roles = args.scalar<uint64_t>(1);
        const unsigned selected = __builtin_popcount(static_cast<unsigned>(roles >> 1));
        const unsigned words = 2 + (selected + 7) / 8;
        if (args.scalar<unsigned>(0) != group || roles >> 21 || args.tensor_count() != 40 + 6 * selected ||
            (args.scalar_count() != words && args.scalar_count() != words + 3))
            throw std::invalid_argument("invalid direct WO projection arguments");
        auto physical = [&](unsigned, unsigned block) {
            return physical_core_id(args, words, block, 30 * shard + block);
        };
        for (unsigned block = 0; block < 20; ++block)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, physical(shard, block), pe});
        auto assignment = [&](unsigned i) {
            return physical_core_id(args, 2, i, 0);
        };
        wo_projection::append(
            args, shard, group, roles, shard * 20, physical, assignment, blocks.data(), views.data(), arenas.data(),
            launch
        );
    }
    return graph.call(
        *panels[0],
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(80);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(101, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::wo_projection
