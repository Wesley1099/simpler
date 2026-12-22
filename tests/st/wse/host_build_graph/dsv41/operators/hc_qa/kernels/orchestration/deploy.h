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

namespace dsv41::hc_qa {
inline constexpr unsigned Tensors = 80, Projection = 1, Norm = 201;

using DirectParts = std::array<const ChipTaskArgs *, 4>;

inline orchestration::Tasks direct_phase(
    orchestration::Composition &graph, const DirectParts &parts, bool normalizing,
    const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        *parts[0],
        [&](const ChipTaskArgs &) {
            const auto device = rt_wse_device_id();
            const auto group = parts[0]->scalar<unsigned>(0);
            if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid direct HC QA Group");
            std::vector<CoreTaskArgs> norms(80), projections(80);
            std::vector<std::array<Tensor, 4>> views(80);
            std::vector<wse::GroupEndpoint> members;
            WseLaunchSpec norm, projection;
            norm.thread_num = projection.thread_num = 4;
            norm.group_ids = projection.group_ids = {group};
            for (unsigned shard = 0; shard < parts.size(); ++shard) {
                const auto &args = *parts[shard];
                const auto mask = args.scalar<unsigned>(2);
                if (args.tensor_count() != hc_qa::Tensors || (args.scalar_count() != 3 && args.scalar_count() != 6) ||
                    args.scalar<unsigned>(0) != group || mask & ~3u)
                    throw std::invalid_argument("invalid direct HC QA segment");
                for (unsigned local = 0; local < 20; ++local) {
                    const unsigned rank = 4 * local + shard,
                                   core = physical_core_id(args, 3, local, 30 * shard + local);
                    for (unsigned pe = 0; pe < 4; ++pe)
                        members.push_back({device, core, pe});
                    auto &v = views[rank];
                    for (unsigned f = 0; f < 4; ++f) {
                        v[f] = args.tensor(f < 2 ? 20 * f + local : 40 + 2 * local + f - 2).ref();
                        v[f].manual_dep = true;
                    }
                    norms[rank].add_inout(v[0]);
                    projections[rank].add_inout(v[0]);
                    projections[rank].add_input(v[1]);
                    norms[rank].add_input(v[1], v[2], v[3]);
                    projections[rank].add_scalar(rank, device, group);
                    norms[rank].add_scalar(rank, device, group, args.scalar<uint32_t>(1), mask);
                    norm.placement.emplace_back(core);
                    norm.block_args.push_back(&norms[rank]);
                    projection.placement.emplace_back(core);
                    projection.block_args.push_back(&projections[rank]);
                }
            }
            orchestration::define_group(group, members, true);
            CoreTaskArgs normalize_args, project_args;
            normalize_args.launch_spec.set_block_num(80);
            project_args.launch_spec.set_block_num(80);
            normalize_args.launch_spec.set_require_sync_start(true);
            project_args.launch_spec.set_require_sync_start(true);
            if (normalizing) orchestration::submit(Norm, normalize_args, norm);
            else orchestration::submit(Projection, project_args, projection);
        },
        incoming
    );
}
}  // namespace dsv41::hc_qa
