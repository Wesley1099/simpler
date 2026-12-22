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
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include <array>
#include <vector>

namespace dsv41::engram {
inline constexpr unsigned Tensors = 80;

inline orchestration::Tasks deploy_direct(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &panels,
    const orchestration::Tasks &incoming = {}
) {
    const auto device = rt_wse_device_id();
    const auto group = panels[0]->scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid direct Engram Group");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(80);
    std::vector<std::array<Tensor, 4>> views(80);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned segment = 0; segment < panels.size(); ++segment) {
        const auto &args = *panels[segment];
        const auto observe = args.scalar<unsigned>(1), first = args.scalar<unsigned>(2);
        if (args.tensor_count() != Tensors || (args.scalar_count() != 3 && args.scalar_count() != 6) ||
            args.scalar<unsigned>(0) != group || observe > 1 || first != segment * 20)
            throw std::invalid_argument("invalid direct Engram argument segment");
        for (unsigned i = 0; i < 20; ++i) {
            const auto rank = first + i, core = physical_core_id(args, 3, i, 30 * (rank % 4) + rank / 4);
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            auto &v = views[rank];
            for (unsigned j = 0; j < 4; ++j) {
                v[j] = args.tensor(i * 4 + j).ref();
                v[j].manual_dep = true;
            }
            auto &block = blocks[rank];
            block.add_inout(v[0]);
            block.add_input(v[1], v[2]);
            block.add_inout(v[3]);
            block.add_scalar(group, rank, device, observe);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&block);
        }
    }
    return graph.call(
        *panels[0],
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(104, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::engram
