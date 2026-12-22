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
#include <vector>
#include "layout.h"
#include "../../../../common/orchestration/composition.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
namespace dsv41::gate {

inline orchestration::Tasks deploy_direct(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &panels,
    const orchestration::Tasks &incoming = {}
) {
    const auto device = rt_wse_device_id(), groups = panels[0]->scalar<unsigned>(0);
    const unsigned capacity = panels[0]->scalar<unsigned>(1), extra = panels[0]->scalar<unsigned>(2);
    const unsigned score_group = groups & 255, dispatch_group = groups >> 8;
    if (!capacity || capacity % 8 || score_group >= WSE_GROUP_COUNT || dispatch_group >= WSE_GROUP_COUNT ||
        score_group == dispatch_group)
        throw std::invalid_argument("invalid direct gate Group or capacity");

    std::vector<CoreTaskArgs> blocks(120);
    std::vector<Tensor> views(120);
    std::vector<wse::GroupEndpoint> members, scoring;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {score_group, dispatch_group};
    for (unsigned shard = 0; shard < panels.size(); ++shard) {
        const auto &args = *panels[shard];
        if (args.tensor_count() != 30 || args.scalar_count() != 33 || args.scalar<unsigned>(0) != groups ||
            args.scalar<unsigned>(1) != capacity || args.scalar<unsigned>(2) != extra)
            throw std::invalid_argument("invalid direct gate frames");
        for (unsigned local = 0; local < 30; ++local) {
            const auto word = args.scalar<uint64_t>(3 + local);
            const unsigned core = word & 255, rank = 30 * shard + local;
            if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid gate owner");
            seen[core] = true;
            for (unsigned pe = 0; pe < 4; ++pe) {
                members.push_back({device, core, pe});
                if (((word >> 8) & 127) < 80) scoring.push_back(members.back());
            }
            auto &v = views[rank];
            v = args.tensor(local).ref();
            v.manual_dep = true;
            if (!v.is_contiguous || v.dtype != DataType::UINT8 || v.nbytes() < sizeof(Layout))
                throw std::invalid_argument("invalid gate frame");
            auto &block = blocks[rank];
            block.add_inout(v);
            block.add_scalar(capacity, extra, device, word, groups);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&block);
        }
    }
    return graph.call(
        *panels[0],
        [&](const ChipTaskArgs &) {
            orchestration::define_group(score_group, scoring, true);
            orchestration::define_group(dispatch_group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(238, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::gate
